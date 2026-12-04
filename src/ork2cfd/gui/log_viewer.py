"""Inbuilt Bug Log & Run Log viewer dialog for ork2cfd debugging."""

from __future__ import annotations

import contextlib
import os
import sys
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog
from typing import Any

import customtkinter as ctk

from ..run_log import LogEntry, RunLogManager


class BugLogViewerWindow(ctk.CTkToplevel):
    """Interactive in-app viewer for session run logs and persistent bug logs."""

    def __init__(
        self,
        master: ctk.CTk,
        run_log: RunLogManager,
        *,
        dark: bool = True,
        extra_metadata_provider=None,
    ) -> None:
        super().__init__(master)
        self._run_log = run_log
        self._dark = dark
        self._extra_metadata_provider = extra_metadata_provider

        self.title("ork2cfd — Inbuilt Bug Log & Run Log")
        self.geometry("960x620")
        self.minsize(720, 440)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        self.var_source_mode = ctk.StringVar(value="Session Run Log")
        self.var_level = ctk.StringVar(value="ALL")
        self.var_search = ctk.StringVar(value="")

        self._build_ui()
        self._configure_tags()
        self.refresh_view()

        self._listener = self._on_new_entry
        self._run_log.add_listener(self._listener)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        # Row 0: Filter & action toolbar
        bar = ctk.CTkFrame(self, corner_radius=8)
        bar.grid(row=0, column=0, padx=10, pady=(10, 6), sticky="ew")
        bar.grid_columnconfigure(3, weight=1)

        ctk.CTkSegmentedButton(
            bar,
            values=["Session Run Log", "Persistent Bug Log"],
            variable=self.var_source_mode,
            command=lambda _v: self.refresh_view(),
        ).grid(row=0, column=0, padx=(8, 6), pady=8, sticky="w")

        self.cmb_level = ctk.CTkComboBox(
            bar,
            values=["ALL", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
            variable=self.var_level,
            width=112,
            state="readonly",
            command=lambda _v: self.refresh_view(),
        )
        self.cmb_level.grid(row=0, column=1, padx=4, pady=8, sticky="w")

        ent_search = ctk.CTkEntry(
            bar,
            textvariable=self.var_search,
            placeholder_text="Filter by text, source, or exception...",
            width=220,
        )
        ent_search.grid(row=0, column=2, columnspan=2, padx=4, pady=8, sticky="ew")
        ent_search.bind("<KeyRelease>", lambda _e: self.refresh_view())

        ctk.CTkButton(
            bar,
            text="Refresh",
            width=72,
            height=28,
            fg_color="#334155",
            command=self.refresh_view,
        ).grid(row=0, column=4, padx=3, pady=8)

        ctk.CTkButton(
            bar,
            text="Copy",
            width=60,
            height=28,
            fg_color="#334155",
            command=self._copy_visible,
        ).grid(row=0, column=5, padx=3, pady=8)

        ctk.CTkButton(
            bar,
            text="Log Folder",
            width=86,
            height=28,
            fg_color="#0369a1",
            command=self._open_log_folder,
        ).grid(row=0, column=6, padx=3, pady=8)

        ctk.CTkButton(
            bar,
            text="Export Debug .zip",
            width=126,
            height=28,
            fg_color="#7c3aed",
            command=self._export_bundle,
        ).grid(row=0, column=7, padx=(3, 8), pady=8)

        # Row 1: File paths & count status
        self.lbl_meta = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color="#94a3b8",
            anchor="w",
        )
        self.lbl_meta.grid(row=1, column=0, padx=14, pady=(0, 4), sticky="ew")

        # Row 2: Main log textbox
        self.txt_logs = ctk.CTkTextbox(
            self,
            font=ctk.CTkFont(family="Consolas", size=11),
            wrap="none",
        )
        self.txt_logs.grid(row=2, column=0, padx=10, pady=(0, 10), sticky="nsew")
        self.txt_logs.configure(state="disabled")

    def _configure_tags(self) -> None:
        palette = {
            "DEBUG": "#94a3b8" if self._dark else "#475569",
            "INFO": "#7dd3fc" if self._dark else "#0369a1",
            "WARNING": "#fbbf24" if self._dark else "#b45309",
            "ERROR": "#f87171" if self._dark else "#b91c1c",
            "CRITICAL": "#fb7185" if self._dark else "#991b1b",
        }
        with contextlib.suppress(Exception):
            tb = self.txt_logs._textbox
            for tag_name, col in palette.items():
                tb.tag_config(tag_name, foreground=col)

    def _on_new_entry(self, _entry: LogEntry) -> None:
        if self.var_source_mode.get() != "Session Run Log":
            return
        with contextlib.suppress(RuntimeError, tk.TclError):
            if self.winfo_exists():
                self.after(0, self.refresh_view)

    def _filtered_entries(self) -> list[LogEntry]:
        mode = self.var_source_mode.get()
        lvl = self.var_level.get()
        search = self.var_search.get().strip()

        if mode == "Persistent Bug Log":
            items = self._run_log.read_bug_log(limit=500)
            if lvl and lvl != "ALL":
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
            return items

        return self._run_log.get_entries(level=lvl, search=search or None)

    def refresh_view(self) -> None:
        if not self.winfo_exists():
            return
        entries = self._filtered_entries()
        mode = self.var_source_mode.get()
        active_file = (
            self._run_log.bug_log_path
            if mode == "Persistent Bug Log"
            else self._run_log.session_log_path
        )
        self.lbl_meta.configure(
            text=f"Showing {len(entries)} entries | Active file: {active_file}"
        )

        self.txt_logs.configure(state="normal")
        self.txt_logs.delete("1.0", "end")
        if not entries:
            placeholder = (
                "No errors or bugs recorded yet."
                if mode == "Persistent Bug Log"
                else "No matching run log entries."
            )
            self.txt_logs.insert("end", placeholder + "\n")
        else:
            for e in entries:
                block = e.format_line(include_traceback=True) + "\n"
                try:
                    self.txt_logs._textbox.insert("end", block, (e.level,))
                except Exception:
                    self.txt_logs.insert("end", block)
        self.txt_logs.see("end")
        self.txt_logs.configure(state="disabled")

    def _copy_visible(self) -> None:
        text = self.txt_logs.get("1.0", "end").strip()
        if not text:
            return
        with contextlib.suppress(Exception):
            self.clipboard_clear()
            self.clipboard_append(text)
            self.lbl_meta.configure(text="Copied visible log entries to clipboard.")

    def _open_log_folder(self) -> None:
        folder = self._run_log.log_dir
        folder.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(folder))
        else:
            import webbrowser

            webbrowser.open(folder.as_uri())

    def _export_bundle(self) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Export ork2cfd Debug Bundle",
            initialfile=f"ork2cfd_debug_{stamp}.zip",
            defaultextension=".zip",
            filetypes=[("ZIP archive", "*.zip"), ("All files", "*.*")],
        )
        if not path:
            return
        extra: dict[str, Any] = {}
        if callable(self._extra_metadata_provider):
            with contextlib.suppress(Exception):
                extra = dict(self._extra_metadata_provider() or {})
        out_zip = self._run_log.export_debug_bundle(Path(path), extra_metadata=extra)
        self.lbl_meta.configure(text=f"Exported debug bundle: {out_zip}")

    def _on_close(self) -> None:
        self._run_log.remove_listener(self._listener)
        self.destroy()
