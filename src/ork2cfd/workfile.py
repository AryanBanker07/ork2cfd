"""Custom `.work` project file format for saving and loading complete ork2cfd state."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .exceptions import WorkFileError
from .models.cfd import (
    DEFAULT_MESH_CONV_FACTOR,
    DEFAULT_MESH_CONV_MAX_LEVELS,
    DEFAULT_MESH_CONV_TOL,
    DEFAULT_SOLVER_ITERATIONS,
    BoiConfig,
    CadConfig,
    DeliverableConfig,
    DomainConfig,
    DomainMode,
    EnclosureShape,
    FlightCondition,
    FlowRegime,
    MeshConvergenceConfig,
    MeshPreset,
    PipelineConfig,
    default_fluent_cores,
)

WORK_FILE_EXTENSION = ".work"
WORK_FORMAT_ID = "ork2cfd-work"
WORK_SCHEMA_VERSION = 1
WORK_PROG_ID = "ork2cfd.WorkFile"


@dataclass(frozen=True)
class UiProjectSettings:
    """GUI presentation & preset preferences stored in a `.work` file."""

    export_preset: str = "Full CFD Package"
    dark_mode: bool = True


@dataclass(frozen=True)
class FinOptProjectSettings:
    """Fin optimization configuration & bounds stored in a `.work` file."""

    target_stage_key: str = "booster"
    max_sims: int = 10
    min_static_margin_cal: float = 2.0
    min_flutter_fos: float = 2.0
    shear_modulus_gpa: float = 15.0
    flutter_epsilon_mode: str = "swept_centroid"
    max_taper_ratio: float = 1.0
    max_aft_overhang_mm: float | None = None
    verify_final: bool = True
    dry_run: bool = False
    analytic_preopt: bool = True
    analytic_only_then_cfd: bool = False
    param_root_chord: bool = True
    param_tip_chord: bool = True
    param_span: bool = True
    param_sweep_angle_deg: bool = True
    param_thickness: bool = True
    param_cross_section: bool = False
    bounds: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class LastRunSummary:
    """Optional snapshot of the most recent pipeline/CFD run associated with this `.work` file."""

    timestamp: str | None = None
    run_log_path: str | None = None
    last_cd: float | None = None
    last_mach: float | None = None
    notes: str = ""


@dataclass(frozen=True)
class WorkProject:
    """Complete serializable ork2cfd project state persisted in a `.work` file."""

    project_name: str = "Untitled Rocket"
    ork_file: Path | None = None
    output_dir: Path | None = None
    pipeline_config: PipelineConfig = field(default_factory=PipelineConfig)
    ui: UiProjectSettings = field(default_factory=UiProjectSettings)
    fin_optimization: FinOptProjectSettings = field(default_factory=FinOptProjectSettings)
    last_run: LastRunSummary | None = None
    saved_at: str = ""
    app_version: str = ""
    schema_version: int = WORK_SCHEMA_VERSION
    source_path: Path | None = None


def ensure_work_extension(path: Path) -> Path:
    """Ensure `path` ends with the `.work` extension."""
    p = Path(path)
    if p.suffix.lower() != WORK_FILE_EXTENSION:
        return p.with_suffix(WORK_FILE_EXTENSION)
    return p


def is_work_file(path: Path | str | None) -> bool:
    """Return True if `path` has the `.work` file extension."""
    if path is None:
        return False
    return Path(path).suffix.lower() == WORK_FILE_EXTENSION


def _relativize(target: Path | None, base_dir: Path) -> tuple[str | None, str | None]:
    """Return (preferred_rel_or_abs, absolute_str) for portable path storage."""
    if target is None:
        return None, None
    resolved = Path(target).resolve()
    abs_str = str(resolved)
    try:
        rel_str = os.path.relpath(resolved, base_dir.resolve())
        return rel_str, abs_str
    except ValueError:
        # Different Windows drive letters (e.g., C:\ vs D:\)
        return abs_str, abs_str


def _resolve_stored_path(
    primary: Any,
    fallback_abs: Any,
    base_dir: Path,
) -> Path | None:
    """Resolve a stored path relative to `base_dir`, falling back to absolute path."""
    cand_primary: Path | None = None
    if isinstance(primary, str) and primary.strip():
        raw_p = Path(primary.strip())
        cand_primary = raw_p if raw_p.is_absolute() else (base_dir / raw_p).resolve()

    cand_abs: Path | None = None
    if isinstance(fallback_abs, str) and fallback_abs.strip():
        cand_abs = Path(fallback_abs.strip())

    if cand_primary is not None and cand_primary.exists():
        return cand_primary
    if cand_abs is not None and cand_abs.exists():
        return cand_abs
    return cand_primary or cand_abs


def _parse_enum(enum_cls, value: Any, default):
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError:
            return default
    return default


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def pipeline_config_to_dict(cfg: PipelineConfig) -> dict[str, Any]:
    """Serialize a `PipelineConfig` into a JSON-safe dictionary."""
    return {
        "stage_selection": cfg.stage_selection,
        "cad": {
            "tip_blunt_radius_m": cfg.cad.tip_blunt_radius_m,
            "fin_root_embed_m": cfg.cad.fin_root_embed_m,
            "fin_te_thickness_m": cfg.cad.fin_te_thickness_m,
            "apply_fin_fillets": cfg.cad.apply_fin_fillets,
            "fillet_radius_override_m": cfg.cad.fillet_radius_override_m,
            "include_rail_buttons": cfg.cad.include_rail_buttons,
            "include_launch_lugs": cfg.cad.include_launch_lugs,
            "step_schema": cfg.cad.step_schema,
            "curve_samples": cfg.cad.curve_samples,
            "stl_linear_deflection_m": cfg.cad.stl_linear_deflection_m,
            "stl_angular_deflection_deg": cfg.cad.stl_angular_deflection_deg,
        },
        "domain": {
            "mode": cfg.domain.mode.value,
            "shape": cfg.domain.shape.value,
            "upstream_L": cfg.domain.upstream_L,
            "downstream_L": cfg.domain.downstream_L,
            "radial_L": cfg.domain.radial_L,
            "boi": {
                "enabled": cfg.domain.boi.enabled,
                "nearfield_upstream_L": cfg.domain.boi.nearfield_upstream_L,
                "nearfield_downstream_L": cfg.domain.boi.nearfield_downstream_L,
                "nearfield_radius_factor": cfg.domain.boi.nearfield_radius_factor,
                "wake_length_L": cfg.domain.boi.wake_length_L,
                "wake_end_radius_factor": cfg.domain.boi.wake_end_radius_factor,
            },
        },
        "flight": {
            "mach": cfg.flight.mach,
            "altitude_m": cfg.flight.altitude_m,
            "aoa_deg": cfg.flight.aoa_deg,
            "target_yplus": cfg.flight.target_yplus,
            "regime_override": cfg.flight.regime_override.value,
            "mesh_preset": cfg.flight.mesh_preset.value,
            "cores": cfg.flight.cores,
            "iterations": cfg.flight.iterations,
            "ram_limit_gb": cfg.flight.ram_limit_gb,
        },
        "deliverables": {
            "export_step": cfg.deliverables.export_step,
            "export_rocket_step": cfg.deliverables.export_rocket_step,
            "export_stl": cfg.deliverables.export_stl,
            "export_verification": cfg.deliverables.export_verification,
            "generate_scripts": cfg.deliverables.generate_scripts,
            "build_wbpj": cfg.deliverables.build_wbpj,
            "archive_wbpz": cfg.deliverables.archive_wbpz,
            "auto_run_cfd": cfg.deliverables.auto_run_cfd,
            "generate_sweep_videos": cfg.deliverables.generate_sweep_videos,
            "ansys_version": cfg.deliverables.ansys_version,
        },
        "mesh_convergence": {
            "enabled": cfg.mesh_convergence.enabled,
            "cd_rel_tol": cfg.mesh_convergence.cd_rel_tol,
            "max_levels": cfg.mesh_convergence.max_levels,
            "refinement_factor": cfg.mesh_convergence.refinement_factor,
            "max_cells": cfg.mesh_convergence.max_cells,
        },
    }


def pipeline_config_from_dict(data: dict[str, Any] | None) -> PipelineConfig:
    """Deserialize a `PipelineConfig` from a dictionary with safe defaults."""
    if not isinstance(data, dict):
        return PipelineConfig()

    cad_d = data.get("cad") if isinstance(data.get("cad"), dict) else {}
    dom_d = data.get("domain") if isinstance(data.get("domain"), dict) else {}
    boi_d = dom_d.get("boi") if isinstance(dom_d.get("boi"), dict) else {}
    flt_d = data.get("flight") if isinstance(data.get("flight"), dict) else {}
    del_d = data.get("deliverables") if isinstance(data.get("deliverables"), dict) else {}
    mc_d = data.get("mesh_convergence") if isinstance(data.get("mesh_convergence"), dict) else {}

    cad = CadConfig(
        tip_blunt_radius_m=float(cad_d.get("tip_blunt_radius_m", 0.001)),
        fin_root_embed_m=float(cad_d.get("fin_root_embed_m", 0.0015)),
        fin_te_thickness_m=float(cad_d.get("fin_te_thickness_m", 0.0005)),
        apply_fin_fillets=bool(cad_d.get("apply_fin_fillets", False)),
        fillet_radius_override_m=_opt_float(cad_d.get("fillet_radius_override_m")),
        include_rail_buttons=bool(cad_d.get("include_rail_buttons", False)),
        include_launch_lugs=bool(cad_d.get("include_launch_lugs", False)),
        step_schema=str(cad_d.get("step_schema", "AP214")),
        curve_samples=int(cad_d.get("curve_samples", 80)),
        stl_linear_deflection_m=float(cad_d.get("stl_linear_deflection_m", 0.0005)),
        stl_angular_deflection_deg=float(cad_d.get("stl_angular_deflection_deg", 12.0)),
    )
    boi = BoiConfig(
        enabled=bool(boi_d.get("enabled", True)),
        nearfield_upstream_L=float(boi_d.get("nearfield_upstream_L", 0.35)),
        nearfield_downstream_L=float(boi_d.get("nearfield_downstream_L", 0.80)),
        nearfield_radius_factor=float(boi_d.get("nearfield_radius_factor", 1.60)),
        wake_length_L=float(boi_d.get("wake_length_L", 5.0)),
        wake_end_radius_factor=float(boi_d.get("wake_end_radius_factor", 3.0)),
    )
    domain = DomainConfig(
        mode=_parse_enum(DomainMode, dom_d.get("mode"), DomainMode.FLUID_DOMAIN),
        shape=_parse_enum(EnclosureShape, dom_d.get("shape"), EnclosureShape.BULLET),
        upstream_L=_opt_float(dom_d.get("upstream_L")),
        downstream_L=_opt_float(dom_d.get("downstream_L")),
        radial_L=_opt_float(dom_d.get("radial_L")),
        boi=boi,
    )
    flight = FlightCondition(
        mach=float(flt_d.get("mach", 0.8)),
        altitude_m=float(flt_d.get("altitude_m", 500.0)),
        aoa_deg=float(flt_d.get("aoa_deg", 0.0)),
        target_yplus=float(flt_d.get("target_yplus", 1.0)),
        regime_override=_parse_enum(FlowRegime, flt_d.get("regime_override"), FlowRegime.AUTO),
        mesh_preset=_parse_enum(MeshPreset, flt_d.get("mesh_preset"), MeshPreset.STANDARD),
        cores=int(flt_d.get("cores", default_fluent_cores())),
        iterations=int(flt_d.get("iterations", DEFAULT_SOLVER_ITERATIONS)),
        ram_limit_gb=_opt_float(flt_d.get("ram_limit_gb")),
    )
    deliverables = DeliverableConfig(
        export_step=bool(del_d.get("export_step", True)),
        export_rocket_step=bool(del_d.get("export_rocket_step", True)),
        export_stl=bool(del_d.get("export_stl", False)),
        export_verification=bool(del_d.get("export_verification", True)),
        generate_scripts=bool(del_d.get("generate_scripts", True)),
        build_wbpj=bool(del_d.get("build_wbpj", True)),
        archive_wbpz=bool(del_d.get("archive_wbpz", False)),
        auto_run_cfd=bool(del_d.get("auto_run_cfd", False)),
        generate_sweep_videos=bool(del_d.get("generate_sweep_videos", False)),
        ansys_version=(
            str(del_d["ansys_version"]) if del_d.get("ansys_version") is not None else None
        ),
    )
    mesh_conv = MeshConvergenceConfig(
        enabled=bool(mc_d.get("enabled", False)),
        cd_rel_tol=float(mc_d.get("cd_rel_tol", DEFAULT_MESH_CONV_TOL)),
        max_levels=int(mc_d.get("max_levels", DEFAULT_MESH_CONV_MAX_LEVELS)),
        refinement_factor=float(mc_d.get("refinement_factor", DEFAULT_MESH_CONV_FACTOR)),
        max_cells=_opt_int(mc_d.get("max_cells")),
    )
    stage_sel = str(data.get("stage_selection", "all") or "all")
    return PipelineConfig(
        cad=cad,
        domain=domain,
        flight=flight,
        deliverables=deliverables,
        mesh_convergence=mesh_conv,
        stage_selection=stage_sel,
    )


def save_work_file(project: WorkProject, path: Path) -> Path:
    """Serialize `project` to a `.work` file and return the written path."""
    from . import __version__

    target = ensure_work_extension(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    base_dir = target.parent

    ork_rel, ork_abs = _relativize(project.ork_file, base_dir)
    out_rel, out_abs = _relativize(project.output_dir, base_dir)

    fo = project.fin_optimization
    bounds_dict = {k: [str(v[0]), str(v[1])] for k, v in fo.bounds.items()}

    payload: dict[str, Any] = {
        "format": WORK_FORMAT_ID,
        "schema_version": WORK_SCHEMA_VERSION,
        "app_version": project.app_version or __version__,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "project_name": project.project_name or target.stem,
        "ork_file": ork_rel,
        "ork_file_abs": ork_abs,
        "output_dir": out_rel,
        "output_dir_abs": out_abs,
        "pipeline_config": pipeline_config_to_dict(project.pipeline_config),
        "ui": {
            "export_preset": project.ui.export_preset,
            "dark_mode": project.ui.dark_mode,
        },
        "fin_optimization": {
            "target_stage_key": fo.target_stage_key,
            "max_sims": fo.max_sims,
            "min_static_margin_cal": fo.min_static_margin_cal,
            "min_flutter_fos": fo.min_flutter_fos,
            "shear_modulus_gpa": fo.shear_modulus_gpa,
            "flutter_epsilon_mode": fo.flutter_epsilon_mode,
            "max_taper_ratio": fo.max_taper_ratio,
            "max_aft_overhang_mm": fo.max_aft_overhang_mm,
            "verify_final": fo.verify_final,
            "dry_run": fo.dry_run,
            "analytic_preopt": fo.analytic_preopt,
            "analytic_only_then_cfd": fo.analytic_only_then_cfd,
            "active_params": {
                "root_chord": fo.param_root_chord,
                "tip_chord": fo.param_tip_chord,
                "span": fo.param_span,
                "sweep_angle_deg": fo.param_sweep_angle_deg,
                "thickness": fo.param_thickness,
                "cross_section": fo.param_cross_section,
            },
            "bounds": bounds_dict,
        },
        "last_run": (
            {
                "timestamp": project.last_run.timestamp,
                "run_log_path": project.last_run.run_log_path,
                "last_cd": project.last_run.last_cd,
                "last_mach": project.last_run.last_mach,
                "notes": project.last_run.notes,
            }
            if project.last_run is not None
            else None
        ),
    }

    try:
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        raise WorkFileError(f"Failed to write .work file '{target}': {exc}") from exc
    return target


def load_work_file(path: Path) -> WorkProject:
    """Load and validate an ork2cfd `.work` project file."""
    src = Path(path)
    if not src.exists():
        raise WorkFileError(f"Work file not found: {src}")
    if src.is_dir():
        raise WorkFileError(f"Expected a .work file, got directory: {src}")

    try:
        raw_text = src.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise WorkFileError(f"Could not read or parse .work file '{src.name}': {exc}") from exc

    if not isinstance(data, dict):
        raise WorkFileError(f"Invalid .work file '{src.name}': root JSON must be an object.")

    fmt = data.get("format")
    if fmt != WORK_FORMAT_ID:
        raise WorkFileError(
            f"Unsupported .work file format in '{src.name}': "
            f"expected '{WORK_FORMAT_ID}', got {fmt!r}."
        )

    schema_ver = int(data.get("schema_version", 1))
    if schema_ver > WORK_SCHEMA_VERSION:
        raise WorkFileError(
            f"Work file '{src.name}' uses newer schema version {schema_ver} "
            f"(this ork2cfd supports up to version {WORK_SCHEMA_VERSION})."
        )

    base_dir = src.resolve().parent
    ork_path = _resolve_stored_path(data.get("ork_file"), data.get("ork_file_abs"), base_dir)
    out_dir = _resolve_stored_path(data.get("output_dir"), data.get("output_dir_abs"), base_dir)

    try:
        pipe_cfg = pipeline_config_from_dict(data.get("pipeline_config"))
    except (TypeError, ValueError) as exc:
        raise WorkFileError(
            f"Invalid pipeline_config in .work file '{src.name}': {exc}"
        ) from exc

    ui_d = data.get("ui") if isinstance(data.get("ui"), dict) else {}
    ui = UiProjectSettings(
        export_preset=str(ui_d.get("export_preset", "Full CFD Package")),
        dark_mode=bool(ui_d.get("dark_mode", True)),
    )

    fo_d = data.get("fin_optimization") if isinstance(data.get("fin_optimization"), dict) else {}
    ap_d = fo_d.get("active_params") if isinstance(fo_d.get("active_params"), dict) else {}
    raw_bounds = fo_d.get("bounds") if isinstance(fo_d.get("bounds"), dict) else {}
    parsed_bounds: dict[str, tuple[str, str]] = {}
    for k, v in raw_bounds.items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            parsed_bounds[str(k)] = (str(v[0]), str(v[1]))

    fin_opt = FinOptProjectSettings(
        target_stage_key=str(fo_d.get("target_stage_key", "booster")),
        max_sims=int(fo_d.get("max_sims", 10)),
        min_static_margin_cal=float(fo_d.get("min_static_margin_cal", 2.0)),
        min_flutter_fos=float(fo_d.get("min_flutter_fos", 2.0)),
        shear_modulus_gpa=float(fo_d.get("shear_modulus_gpa", 15.0)),
        flutter_epsilon_mode=str(fo_d.get("flutter_epsilon_mode", "swept_centroid")),
        max_taper_ratio=float(fo_d.get("max_taper_ratio", 1.0)),
        max_aft_overhang_mm=_opt_float(fo_d.get("max_aft_overhang_mm")),
        verify_final=bool(fo_d.get("verify_final", True)),
        dry_run=bool(fo_d.get("dry_run", False)),
        analytic_preopt=bool(fo_d.get("analytic_preopt", True)),
        analytic_only_then_cfd=bool(fo_d.get("analytic_only_then_cfd", False)),
        param_root_chord=bool(ap_d.get("root_chord", True)),
        param_tip_chord=bool(ap_d.get("tip_chord", True)),
        param_span=bool(ap_d.get("span", True)),
        param_sweep_angle_deg=bool(ap_d.get("sweep_angle_deg", True)),
        param_thickness=bool(ap_d.get("thickness", True)),
        param_cross_section=bool(ap_d.get("cross_section", False)),
        bounds=parsed_bounds,
    )

    lr_d = data.get("last_run")
    last_run: LastRunSummary | None = None
    if isinstance(lr_d, dict):
        last_run = LastRunSummary(
            timestamp=lr_d.get("timestamp"),
            run_log_path=lr_d.get("run_log_path"),
            last_cd=_opt_float(lr_d.get("last_cd")),
            last_mach=_opt_float(lr_d.get("last_mach")),
            notes=str(lr_d.get("notes", "")),
        )

    return WorkProject(
        project_name=str(data.get("project_name") or src.stem),
        ork_file=ork_path,
        output_dir=out_dir,
        pipeline_config=pipe_cfg,
        ui=ui,
        fin_optimization=fin_opt,
        last_run=last_run,
        saved_at=str(data.get("saved_at", "")),
        app_version=str(data.get("app_version", "")),
        schema_version=schema_ver,
        source_path=src.resolve(),
    )


def register_work_extension_windows(python_exe: Path | None = None) -> tuple[bool, str]:
    """Register `.work` in Windows HKCU (current user, no admin required) to open in ork2cfd."""
    if sys.platform != "win32":
        return False, "Windows file association registration is only supported on Windows."

    import winreg

    exe = Path(python_exe) if python_exe is not None else Path(sys.executable)
    # Prefer pythonw.exe if available next to python.exe so double-clicking has no extra console.
    pythonw = exe.with_name("pythonw.exe")
    launcher = pythonw if pythonw.exists() else exe
    open_cmd = f'"{launcher}" -m ork2cfd "%1"'

    try:
        with winreg.CreateKey(
            winreg.HKEY_CURRENT_USER, rf"Software\Classes\{WORK_FILE_EXTENSION}"
        ) as k_ext:
            winreg.SetValueEx(k_ext, "", 0, winreg.REG_SZ, WORK_PROG_ID)
            winreg.SetValueEx(
                k_ext,
                "Content Type",
                0,
                winreg.REG_SZ,
                "application/vnd.ork2cfd.work+json",
            )

        with winreg.CreateKey(
            winreg.HKEY_CURRENT_USER, rf"Software\Classes\{WORK_PROG_ID}"
        ) as k_prog:
            winreg.SetValueEx(k_prog, "", 0, winreg.REG_SZ, "ork2cfd Rocket CFD Project (.work)")

        with winreg.CreateKey(
            winreg.HKEY_CURRENT_USER, rf"Software\Classes\{WORK_PROG_ID}\shell\open\command"
        ) as k_cmd:
            winreg.SetValueEx(k_cmd, "", 0, winreg.REG_SZ, open_cmd)
    except OSError as exc:
        return False, f"Failed to register .work extension in Windows registry: {exc}"

    return True, f"Registered .work -> {open_cmd}"


def unregister_work_extension_windows() -> tuple[bool, str]:
    """Remove `.work` user-level Windows file association from HKCU."""
    if sys.platform != "win32":
        return False, "Windows file association unregistration is only supported on Windows."

    import winreg

    subkeys = (
        rf"Software\Classes\{WORK_PROG_ID}\shell\open\command",
        rf"Software\Classes\{WORK_PROG_ID}\shell\open",
        rf"Software\Classes\{WORK_PROG_ID}\shell",
        rf"Software\Classes\{WORK_PROG_ID}",
        rf"Software\Classes\{WORK_FILE_EXTENSION}",
    )
    removed = 0
    for sk in subkeys:
        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, sk)
            removed += 1
        except FileNotFoundError:
            continue
        except OSError as exc:
            return False, f"Failed to remove registry key {sk}: {exc}"
    if removed == 0:
        return True, ".work extension was not registered."
    return True, "Unregistered .work file extension from current user profile."
