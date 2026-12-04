"""Inbuilt run log & bug log manager for ork2cfd debugging and diagnostics."""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import threading
import traceback
import zipfile
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_LOG_DIR_NAME = ".ork2cfd"
DEFAULT_SUBDIR = "logs"
BUG_LOG_FILENAME = "ork2cfd_bug_log.jsonl"
RUN_LOG_FILENAME = "ork2cfd_run.log"
MAX_MEMORY_ENTRIES = 2500
MAX_SESSION_LOG_FILES = 30

LogListener = Callable[["LogEntry"], None]


@dataclass(frozen=True)
class LogEntry:
    """Single structured run/bug log record captured by ork2cfd."""

    timestamp: str
    level: str  # "DEBUG" | "INFO" | "WARNING" | "ERROR" | "CRITICAL"
    source: str
    message: str
    traceback_text: str | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def format_line(self, include_traceback: bool = True) -> str:
        """Render a human-readable log line (with optional trailing traceback)."""
        line = f"[{self.timestamp}] [{self.level:<8}] [{self.source}] {self.message}"
        if include_traceback and self.traceback_text:
            return f"{line}\n{self.traceback_text.rstrip()}"
        return line

    def to_json_line(self) -> str:
        """Serialize entry as a single compact JSON line for JSONL bug logs."""
        return json.dumps(asdict(self), ensure_ascii=False, default=str)


def collect_system_info() -> dict[str, str]:
    """Gather lightweight OS, Python, and ork2cfd runtime metadata for bug reports."""
    from . import __version__

    try:
        plat = platform.platform()
        os_str = f"{platform.system()} {platform.release()}"
        mach = platform.machine()
    except Exception:
        plat = sys.platform
        os_str = sys.platform
        mach = "unknown"

    return {
        "ork2cfd_version": __version__,
        "python_version": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": plat,
        "os": os_str,
        "machine": mach,
        "pid": str(os.getpid()),
        "cwd": str(Path.cwd()),
    }


def default_log_dir() -> Path:
    """Return the default persistent log directory (respecting ORK2CFD_LOG_DIR)."""
    env_dir = os.environ.get("ORK2CFD_LOG_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / DEFAULT_LOG_DIR_NAME / DEFAULT_SUBDIR


def _infer_level_from_gui_message(message: str) -> str:
    """Map GUI Activity Log prefixes like [ERROR]/[WARN]/[DEBUG] to log levels."""
    stripped = message.lstrip()
    if stripped.startswith("[ERROR]") or stripped.startswith("[FATAL]"):
        return "ERROR"
    if stripped.startswith("[WARN]") or stripped.startswith("[WARNING]"):
        return "WARNING"
    if stripped.startswith("[DEBUG]"):
        return "DEBUG"
    return "INFO"


class _RunLogHandler(logging.Handler):
    """Bridge Python's standard logging module into RunLogManager."""

    def __init__(self, manager: RunLogManager) -> None:
        super().__init__()
        self._manager = manager

    def emit(self, record: logging.LogRecord) -> None:
        try:
            tb_text: str | None = None
            if record.exc_info and record.exc_info[0] is not None:
                tb_text = "".join(traceback.format_exception(*record.exc_info))
            self._manager._record_internal(
                level=record.levelname,
                source=record.name or "ork2cfd",
                message=record.getMessage(),
                traceback_text=tb_text,
                context=None,
                mirror_std_logging=False,
            )
        except Exception:
            # Never let logging itself crash the application.
            pass


class RunLogManager:
    """Thread-safe inbuilt run log & persistent bug log manager.

    Writes:
    - A per-session human-readable run log (`ork2cfd_run_YYYYMMDD_HHMMSS_<pid>.log`)
    - An append-only structured bug log (`ork2cfd_bug_log.jsonl`) for ERROR/CRITICAL entries
    - Optional per-output-directory run logs (`<output_dir>/ork2cfd_run.log`) during pipeline runs
    """

    def __init__(self, log_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._log_dir = Path(log_dir) if log_dir is not None else default_log_dir()
        self._log_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._session_log_path = self._log_dir / f"ork2cfd_run_{stamp}_{os.getpid()}.log"
        self._bug_log_path = self._log_dir / BUG_LOG_FILENAME

        self._entries: deque[LogEntry] = deque(maxlen=MAX_MEMORY_ENTRIES)
        self._listeners: list[LogListener] = []
        self._extra_run_files: list[Path] = []
        self._context: dict[str, Any] = {}
        self._hooks_installed = False
        self._orig_sys_excepthook = sys.excepthook
        self._orig_threading_excepthook = getattr(threading, "excepthook", None)
        self._std_handler: _RunLogHandler | None = None

        self._prune_old_session_logs()
        self._write_session_header()

    @property
    def log_dir(self) -> Path:
        return self._log_dir

    @property
    def session_log_path(self) -> Path:
        return self._session_log_path

    @property
    def bug_log_path(self) -> Path:
        return self._bug_log_path

    def _prune_old_session_logs(self) -> None:
        try:
            files = sorted(
                self._log_dir.glob("ork2cfd_run_*.log"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in files[MAX_SESSION_LOG_FILES:]:
                old.unlink(missing_ok=True)
        except OSError:
            pass

    def _write_session_header(self) -> None:
        info = collect_system_info()
        header_lines = [
            "=" * 78,
            f"ork2cfd Run Log started at {datetime.now(timezone.utc).isoformat()}",
            f"Version: {info['ork2cfd_version']} | Python: {info['python_version']} "
            f"| OS: {info['os']} ({info['machine']})",
            f"PID: {info['pid']} | CWD: {info['cwd']}",
            "=" * 78,
            "",
        ]
        with suppress(OSError):
            self._session_log_path.write_text("\n".join(header_lines), encoding="utf-8")

    def set_context(self, **kwargs: Any) -> None:
        """Update persistent runtime context attached to bug log entries (e.g. ork_file)."""
        with self._lock:
            for k, v in kwargs.items():
                if v is None:
                    self._context.pop(k, None)
                else:
                    self._context[k] = str(v) if isinstance(v, Path) else v

    def get_context(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._context)

    def add_listener(self, listener: LogListener) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: LogListener) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def install_std_logging(self, level: int = logging.DEBUG) -> None:
        """Attach a handler to the `ork2cfd` logger so standard logging flows into RunLogManager."""
        with self._lock:
            if self._std_handler is not None:
                return
            logger = logging.getLogger("ork2cfd")
            logger.setLevel(level)
            handler = _RunLogHandler(self)
            handler.setLevel(level)
            logger.addHandler(handler)
            self._std_handler = handler

    def install_exception_hooks(self) -> None:
        """Capture uncaught main-thread and worker-thread exceptions into the bug log."""
        with self._lock:
            if self._hooks_installed:
                return
            self._orig_sys_excepthook = sys.excepthook
            self._orig_threading_excepthook = getattr(threading, "excepthook", None)

            def _sys_hook(exc_type, exc_value, exc_tb) -> None:
                if not issubclass(exc_type, KeyboardInterrupt):
                    tb = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
                    self.record(
                        level="CRITICAL",
                        source="uncaught",
                        message=f"Uncaught {exc_type.__name__}: {exc_value}",
                        traceback_text=tb,
                    )
                if self._orig_sys_excepthook is not None:
                    self._orig_sys_excepthook(exc_type, exc_value, exc_tb)

            def _thread_hook(args: threading.ExceptHookArgs) -> None:
                if args.exc_type is not None and not issubclass(args.exc_type, KeyboardInterrupt):
                    tb = "".join(
                        traceback.format_exception(
                            args.exc_type, args.exc_value, args.exc_traceback
                        )
                    )
                    tname = args.thread.name if args.thread is not None else "unknown"
                    self.record(
                        level="CRITICAL",
                        source=f"thread:{tname}",
                        message=f"Uncaught thread {args.exc_type.__name__}: {args.exc_value}",
                        traceback_text=tb,
                    )
                if self._orig_threading_excepthook is not None:
                    self._orig_threading_excepthook(args)

            sys.excepthook = _sys_hook
            if hasattr(threading, "excepthook"):
                threading.excepthook = _thread_hook
            self._hooks_installed = True

    @contextmanager
    def attach_run_file(self, output_dir: Path, filename: str = RUN_LOG_FILENAME):
        """Mirror all log entries into `<output_dir>/<filename>` for the duration of a run."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_file = out_dir / filename
        banner = (
            f"\n--- ork2cfd run started {datetime.now(timezone.utc).isoformat()} "
            f"(pid={os.getpid()}) ---\n"
        )
        try:
            with run_file.open("a", encoding="utf-8") as fh:
                fh.write(banner)
        except OSError:
            pass

        with self._lock:
            self._extra_run_files.append(run_file)
        try:
            yield run_file
        finally:
            with self._lock:
                if run_file in self._extra_run_files:
                    self._extra_run_files.remove(run_file)

    def record(
        self,
        level: str,
        source: str,
        message: str,
        *,
        traceback_text: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> LogEntry:
        """Record a structured log entry to memory, session log, run files, and bug log."""
        return self._record_internal(
            level=level,
            source=source,
            message=message,
            traceback_text=traceback_text,
            context=context,
            mirror_std_logging=False,
        )

    def _record_internal(
        self,
        level: str,
        source: str,
        message: str,
        traceback_text: str | None,
        context: dict[str, Any] | None,
        mirror_std_logging: bool,
    ) -> LogEntry:
        del mirror_std_logging
        lvl = level.upper().strip() or "INFO"
        if lvl == "WARN":
            lvl = "WARNING"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        with self._lock:
            merged_ctx = dict(self._context)
            if context:
                for k, v in context.items():
                    merged_ctx[k] = str(v) if isinstance(v, Path) else v

            entry = LogEntry(
                timestamp=ts,
                level=lvl,
                source=source,
                message=str(message),
                traceback_text=traceback_text,
                context=merged_ctx,
            )
            self._entries.append(entry)

            formatted = entry.format_line(include_traceback=True) + "\n"
            for path in (self._session_log_path, *self._extra_run_files):
                try:
                    with path.open("a", encoding="utf-8") as fh:
                        fh.write(formatted)
                except OSError:
                    pass

            if lvl in {"ERROR", "CRITICAL"}:
                try:
                    with self._bug_log_path.open("a", encoding="utf-8") as fh:
                        fh.write(entry.to_json_line() + "\n")
                except OSError:
                    pass

            listeners = list(self._listeners)

        for listener in listeners:
            with suppress(Exception):
                listener(entry)
        return entry

    def debug(self, source: str, message: str, **context: Any) -> LogEntry:
        return self.record("DEBUG", source, message, context=context or None)

    def info(self, source: str, message: str, **context: Any) -> LogEntry:
        return self.record("INFO", source, message, context=context or None)

    def warning(self, source: str, message: str, **context: Any) -> LogEntry:
        return self.record("WARNING", source, message, context=context or None)

    def error(self, source: str, message: str, **context: Any) -> LogEntry:
        return self.record("ERROR", source, message, context=context or None)

    def log_gui_message(self, message: str, source: str = "gui") -> LogEntry:
        """Record a GUI activity log line with automatic level inference."""
        lvl = _infer_level_from_gui_message(message)
        return self.record(lvl, source, message)

    def log_exception(
        self,
        source: str,
        message: str,
        exc: BaseException | None = None,
        *,
        level: str = "ERROR",
        context: dict[str, Any] | None = None,
    ) -> LogEntry:
        """Record an exception with its full formatted Python traceback into the bug log."""
        if exc is not None:
            tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            exc_info = f"{type(exc).__name__}: {exc}"
            full_msg = f"{message}: {exc_info}" if message else exc_info
        else:
            tb_text = traceback.format_exc()
            if tb_text.strip() == "NoneType: None":
                tb_text = None
            full_msg = message
        return self.record(
            level,
            source,
            full_msg,
            traceback_text=tb_text,
            context=context,
        )

    def get_entries(
        self,
        *,
        level: str | None = None,
        search: str | None = None,
        limit: int | None = None,
    ) -> list[LogEntry]:
        """Return filtered in-memory session log entries."""
        with self._lock:
            items = list(self._entries)
        if level and level.upper() != "ALL":
            lvl = level.upper()
            if lvl == "BUGS":
                items = [e for e in items if e.level in {"ERROR", "CRITICAL"}]
            else:
                items = [e for e in items if e.level == lvl]
        if search:
            needle = search.lower()
            items = [
                e
                for e in items
                if needle in e.message.lower()
                or needle in e.source.lower()
                or (e.traceback_text and needle in e.traceback_text.lower())
            ]
        if limit is not None and limit > 0:
            items = items[-limit:]
        return items

    def read_bug_log(self, limit: int = 100) -> list[LogEntry]:
        """Read recent persistent bug log entries from disk (across sessions)."""
        if not self._bug_log_path.exists():
            return []
        entries: list[LogEntry] = []
        try:
            lines = self._bug_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        for raw in lines[-max(1, limit) :]:
            raw = raw.strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
                entries.append(
                    LogEntry(
                        timestamp=str(data.get("timestamp", "")),
                        level=str(data.get("level", "ERROR")),
                        source=str(data.get("source", "unknown")),
                        message=str(data.get("message", "")),
                        traceback_text=data.get("traceback_text"),
                        context=dict(data.get("context") or {}),
                    )
                )
            except (json.JSONDecodeError, TypeError):
                entries.append(
                    LogEntry(
                        timestamp="",
                        level="ERROR",
                        source="bug_log",
                        message=raw,
                    )
                )
        return entries

    def clear_memory(self) -> None:
        """Clear only the in-memory ring buffer (disk logs remain intact)."""
        with self._lock:
            self._entries.clear()

    def export_debug_bundle(
        self,
        target_path: Path,
        *,
        extra_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Export a self-contained `.zip` debug bundle with system info, run log, and bug log."""
        dest = Path(target_path)
        if dest.suffix.lower() != ".zip":
            dest = dest.with_suffix(".zip")
        dest.parent.mkdir(parents=True, exist_ok=True)

        info_payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "system": collect_system_info(),
            "context": self.get_context(),
            "extra": extra_metadata or {},
            "session_log_path": str(self._session_log_path),
            "bug_log_path": str(self._bug_log_path),
        }

        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("debug_info.json", json.dumps(info_payload, indent=2, default=str))
            if self._session_log_path.exists():
                zf.write(self._session_log_path, arcname=self._session_log_path.name)
            else:
                lines = [e.format_line() for e in self.get_entries()]
                zf.writestr("session_run.log", "\n".join(lines))
            if self._bug_log_path.exists():
                zf.write(self._bug_log_path, arcname=BUG_LOG_FILENAME)
        return dest


_GLOBAL_MANAGER: RunLogManager | None = None
_GLOBAL_LOCK = threading.Lock()


def get_run_log(log_dir: Path | None = None) -> RunLogManager:
    """Return the process-wide RunLogManager singleton (creating it on first access)."""
    global _GLOBAL_MANAGER
    with _GLOBAL_LOCK:
        if _GLOBAL_MANAGER is None:
            _GLOBAL_MANAGER = RunLogManager(log_dir=log_dir)
            _GLOBAL_MANAGER.install_std_logging()
        return _GLOBAL_MANAGER


def reset_run_log_for_tests(log_dir: Path | None = None) -> RunLogManager:
    """Reset the global RunLogManager to a fresh instance (intended for unit tests)."""
    global _GLOBAL_MANAGER
    with _GLOBAL_LOCK:
        if _GLOBAL_MANAGER is not None and _GLOBAL_MANAGER._std_handler is not None:
            logging.getLogger("ork2cfd").removeHandler(_GLOBAL_MANAGER._std_handler)
        _GLOBAL_MANAGER = RunLogManager(log_dir=log_dir)
        _GLOBAL_MANAGER.install_std_logging()
        return _GLOBAL_MANAGER
