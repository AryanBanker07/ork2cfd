"""Crash-safe 10-simulation constrained fin optimization orchestrator."""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

from ..ansys.detector import select_best_installation
from ..ansys.fluent_launcher import (
    _is_mpi_error,
    find_solved_files,
    parse_cfd_results,
    run_fluent_solve_blocking,
)
from ..ansys.mesh_convergence import is_valid_aerodynamic_cd, run_mesh_convergence_blocking
from ..exceptions import AnsysError, Ork2CfdError
from ..models.cfd import (
    BoiConfig,
    CadConfig,
    DeliverableConfig,
    DomainConfig,
    DomainMode,
    FlightCondition,
    MeshConvergenceConfig,
    MeshPreset,
    PipelineConfig,
)
from ..models.rocket import FinCrossSection, RocketModel
from ..parser.ork_parser import parse_ork_file
from ..physics.atmosphere import compute_atmosphere
from ..physics.regime import recommend_solver
from ..physics.resources import recommend_resources
from ..pipeline import run_pipeline, sanitize_stem
from .constraints import (
    FLUTTER_FORMULA_DISPLAY,
    compute_barrowman_cp,
    compute_flutter_thickness_sensitivity,
    compute_mach_cone_diagnostics,
    estimate_cg_from_ork,
    evaluate_constraints,
    normalize_flutter_epsilon_mode,
)
from .models import (
    ACTIVE_CONTINUOUS_PARAMS,
    AnalyticPreoptSummary,
    FinCandidate,
    FinDesignBounds,
    FinOptimizationConfig,
    FinOptimizationResult,
    LockedMeshCharacteristics,
    SimEvaluation,
)
from .openrocket_bridge import run_openrocket_preopt
from .parameterizer import (
    apply_candidate_to_rocket,
    candidate_from_fin,
    default_bounds_for_fin,
    resolve_target_fin,
    write_modified_ork,
)
from .plots import render_fluent_hdf5_contours, render_optimization_cd_plot
from .surrogate import (
    GaussianProcessSurrogate,
    estimate_analytic_drag,
    find_analytic_optimal_candidate,
    propose_next_bo_candidate,
    sample_feasible_lhs,
)

ProgressCallback = Callable[[str, float], None]
CandidateEvaluator = Callable[
    [int, str, RocketModel, FinCandidate, Path, FinOptimizationConfig, bool],
    tuple[float, float | None, float | None, float | None, int | None],
]

_RUN_FLUENT_PRESET_RE = re.compile(r'MESH_PRESET\s*=\s*"([^"]+)"')


def load_locked_mesh_from_convergence(
    source: Path,
    *,
    fallback_preset: MeshPreset,
    fallback_yplus: float,
) -> LockedMeshCharacteristics | None:
    """Load optimal mesh preset, scale, and y+ from an existing mesh_convergence.json study."""
    src = Path(source)
    json_path = (src / "mesh_convergence.json") if src.is_dir() else src
    if not json_path.exists():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    levels = data.get("levels")
    if not isinstance(levels, list) or not levels:
        return None

    opt_id = int(data.get("optimal_level", levels[-1].get("level", len(levels))))
    opt_lv = next((lv for lv in levels if int(lv.get("level", -1)) == opt_id), levels[-1])

    preset = fallback_preset
    if data.get("base_preset"):
        with contextlib.suppress(ValueError):
            preset = MeshPreset(str(data["base_preset"]))
    else:
        run_py = json_path.parent / "run_fluent.py"
        if run_py.exists():
            m = _RUN_FLUENT_PRESET_RE.search(run_py.read_text(encoding="utf-8", errors="replace"))
            if m:
                with contextlib.suppress(ValueError):
                    preset = MeshPreset(m.group(1))

    yplus_raw = data.get("target_yplus")
    yplus = float(yplus_raw) if yplus_raw is not None else float(fallback_yplus)
    surf_raw = opt_lv.get("surf_max_m")
    cells_raw = opt_lv.get("mesh_cells")
    gci_raw = data.get("gci_fine_pct")
    return LockedMeshCharacteristics(
        mesh_preset=preset,
        mesh_scale=float(opt_lv.get("mesh_scale", 1.0)),
        target_yplus=yplus,
        optimal_level=int(opt_lv.get("level", opt_id)),
        finest_level=int(data.get("finest_level", len(levels))),
        converged=bool(data.get("converged", False)),
        stop_reason=str(data.get("stop_reason", "unknown")),
        surf_max_m=float(surf_raw) if surf_raw is not None else None,
        mesh_cells=int(cells_raw) if cells_raw is not None else None,
        gci_fine_pct=float(gci_raw) if gci_raw is not None else None,
        source=str(json_path),
    )


def resolve_domain_mode(rocket: RocketModel, config: FinOptimizationConfig) -> DomainMode:
    """Resolve DomainMode automatically for fast axial fin optimization runs."""
    mode_str = config.domain_mode.strip().lower()
    if mode_str not in {"", "auto"}:
        return DomainMode(mode_str)
    if abs(config.aoa_deg) < 1e-6:
        # Prefer full fin-centered sector (90 deg on 4-fin) to avoid sharp beveled wedge slivers
        if rocket.rotational_symmetry_order >= 2:
            return DomainMode.SYMMETRY_SECTOR
        if rocket.has_sector_mirror_symmetry:
            return DomainMode.SYMMETRY_HALF_SECTOR
    elif rocket.has_sector_mirror_symmetry or rocket.rotational_symmetry_order % 2 == 0:
        return DomainMode.SYMMETRY_HALF
    return DomainMode.FLUID_DOMAIN


def _write_outputs(
    output_dir: Path,
    stem: str,
    target_stage_name: str,
    cg_x_m: float,
    cg_source: str,
    config: FinOptimizationConfig,
    bounds: FinDesignBounds,
    evals: list[SimEvaluation],
    optimized_ork_path: Path | None = None,
    best_step_path: Path | None = None,
    locked_mesh: LockedMeshCharacteristics | None = None,
    config_signature: dict[str, object] | None = None,
    analytic_preopt: AnalyticPreoptSummary | None = None,
    best_override: SimEvaluation | None = None,
    coupled_full_stack_sm_cal: float | None = None,
) -> tuple[Path, Path, Path, Path | None]:
    """Write checkpoint JSON, summary CSV, Cd vs fin shape plot, and Markdown report."""
    history_path = output_dir / "optimization_history.json"
    csv_path = output_dir / "optimization_summary.csv"
    report_path = output_dir / "optimization_report.md"
    cd_plot_path: Path | None = None

    baseline = evals[0] if evals else None
    valid_evals = [e for e in evals if not e.diverged]
    feasible_evals = [e for e in valid_evals if e.stability.feasible]
    best = (
        best_override
        if best_override is not None
        else (
            min(feasible_evals or valid_evals or evals, key=lambda e: e.cd_total)
            if evals
            else None
        )
    )

    active_params = list(dict.fromkeys(config.active_params))
    locked_params = [p for p in ACTIVE_CONTINUOUS_PARAMS if p not in active_params]
    screened_cs = [cs.value for cs in config.screen_cross_sections]
    verify_cs = [cs.value for cs in config.verify_cross_sections]

    history_payload = {
        "stem": stem,
        "target_stage_name": target_stage_name,
        "mach": config.mach,
        "altitude_m": config.altitude_m,
        "aoa_deg": config.aoa_deg,
        "min_static_margin_cal": config.min_static_margin_cal,
        "min_flutter_sf": config.min_flutter_sf,
        "fin_shear_modulus_pa": config.fin_shear_modulus_pa,
        "flutter_epsilon_mode": normalize_flutter_epsilon_mode(config.flutter_epsilon_mode),
        "flutter_formula": FLUTTER_FORMULA_DISPLAY,
        "max_taper_ratio": round(float(config.max_taper_ratio), 4),
        "max_aft_overhang_m": (
            round(float(config.max_aft_overhang_m), 5)
            if config.max_aft_overhang_m is not None
            else None
        ),
        "cg_x_m": round(cg_x_m, 5),
        "cg_source": cg_source,
        "coupled_full_stack_sm": (
            round(float(coupled_full_stack_sm_cal), 4)
            if coupled_full_stack_sm_cal is not None
            else None
        ),
        "active_params": active_params,
        "locked_params": locked_params,
        "screen_cross_sections": screened_cs,
        "verify_cross_sections": verify_cs,
        "config_signature": config_signature,
        "bounds": bounds.to_dict(),
        "locked_mesh": locked_mesh.to_dict() if locked_mesh is not None else None,
        "analytic_preopt": analytic_preopt.to_dict() if analytic_preopt is not None else None,
        "evaluations": [e.to_dict() for e in evals],
    }
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "sim_index",
            "phase",
            "cross_section",
            "root_chord_m",
            "tip_chord_m",
            "span_m",
            "sweep_angle_deg",
            "sweep_length_m",
            "thickness_m",
            "x_cp_m",
            "static_margin_cal",
            "v_flutter_m_s",
            "feasible",
            "cd_total",
            "cd_fins",
            "delta_cd_vs_base_pct",
            "wall_yplus_avg",
            "mesh_cells",
            "is_dry_run",
            "contour_png",
            "cd_airframe",
            "diverged",
            "flutter_fos",
            "flutter_epsilon",
        ])
        base_cd = baseline.cd_total if baseline and baseline.cd_total > 0 else None
        for ev in evals:
            delta_pct = (
                ((ev.cd_total - base_cd) / base_cd) * 100.0 if base_cd is not None else 0.0
            )
            c = ev.candidate
            s = ev.stability
            cd_air_val = (ev.cd_total - ev.cd_fins) if ev.cd_fins is not None else None
            writer.writerow([
                ev.sim_index,
                ev.phase,
                c.cross_section.value,
                f"{c.root_chord:.6f}",
                f"{c.tip_chord:.6f}",
                f"{c.span:.6f}",
                f"{c.sweep_angle_deg:.3f}",
                f"{c.sweep_length:.6f}",
                f"{c.thickness:.6f}",
                f"{s.x_cp_m:.5f}",
                f"{s.static_margin_cal:.3f}",
                f"{s.v_flutter_m_s:.1f}",
                s.feasible,
                f"{ev.cd_total:.6f}",
                f"{ev.cd_fins:.6f}" if ev.cd_fins is not None else "",
                f"{delta_pct:+.2f}",
                f"{ev.wall_yplus_avg:.2f}" if ev.wall_yplus_avg is not None else "",
                ev.mesh_cells if ev.mesh_cells is not None else "",
                ev.is_dry_run,
                ev.contour_png or "",
                f"{cd_air_val:.6f}" if cd_air_val is not None else "",
                ev.diverged,
                f"{s.flutter_fos:.2f}" if s.flutter_fos is not None else "",
                f"{s.flutter_epsilon:.4f}" if s.flutter_epsilon is not None else "",
            ])

    if evals:
        plot_candidate = output_dir / "optimization_cd_plot.png"
        with contextlib.suppress(Exception):
            cd_plot_path = render_optimization_cd_plot(
                evals,
                plot_candidate,
                rocket_name=stem,
                target_stage_name=target_stage_name,
                min_sm_cal=config.min_static_margin_cal,
                thickness_locked=("thickness" not in active_params),
            )

    if baseline is not None and best is not None:
        bc, oc = baseline.candidate, best.candidate
        bs, os_ = baseline.stability, best.stability
        delta_cd = best.cd_total - baseline.cd_total
        delta_pct = (delta_cd / max(baseline.cd_total, 1e-9)) * 100.0
        scope_lbl = (
            "Whole-Rocket Total $C_D$"
            if config.stage_selection == "all"
            else "Whole-Stage Total $C_D$"
        )
        base_air = (
            (baseline.cd_total - baseline.cd_fins) if baseline.cd_fins is not None else None
        )
        best_air = (best.cd_total - best.cd_fins) if best.cd_fins is not None else None
        extra_cd_rows: list[str] = []
        if base_air is not None and best_air is not None:
            extra_cd_rows.append(
                f"| Airframe (Nose+Body+Base) $C_D$ | `{base_air:.6f}` "
                f"| `{best_air:.6f}` | `{best_air - base_air:+.6f}` |"
            )
        if baseline.cd_fins is not None and best.cd_fins is not None:
            extra_cd_rows.append(
                f"| Fins $C_D$ | `{baseline.cd_fins:.6f}` "
                f"| `{best.cd_fins:.6f}` | `{best.cd_fins - baseline.cd_fins:+.6f}` |"
            )
        opt_labels = list(active_params) + (["cross_section"] if screened_cs else [])
        locked_labels = list(locked_params) + ([] if screened_cs else ["cross_section"])
        cs_change = "varied" if screened_cs else "0 (locked)"
        root_change = (
            f"{(oc.root_chord - bc.root_chord) * 1000:+.2f}"
            if "root_chord" in active_params
            else "0.00 (locked)"
        )
        tip_change = (
            f"{(oc.tip_chord - bc.tip_chord) * 1000:+.2f}"
            if "tip_chord" in active_params
            else "0.00 (locked)"
        )
        span_change = (
            f"{(oc.span - bc.span) * 1000:+.2f}"
            if "span" in active_params
            else "0.00 (locked)"
        )
        sweep_change = (
            f"{oc.sweep_angle_deg - bc.sweep_angle_deg:+.2f}"
            if "sweep_angle_deg" in active_params
            else "0.00 (locked)"
        )
        thick_change = (
            f"{(oc.thickness - bc.thickness) * 1000:+.2f}"
            if "thickness" in active_params
            else "0.00 (locked)"
        )
        bound_bits = []
        if "root_chord" in active_params:
            bound_bits.append(
                f"root=[{bounds.root_chord[0]*1000:.1f}, {bounds.root_chord[1]*1000:.1f}]mm"
            )
        if "tip_chord" in active_params:
            bound_bits.append(
                f"tip=[{bounds.tip_chord[0]*1000:.1f}, {bounds.tip_chord[1]*1000:.1f}]mm"
            )
        if "span" in active_params:
            bound_bits.append(
                f"span=[{bounds.span[0]*1000:.1f}, {bounds.span[1]*1000:.1f}]mm"
            )
        if "sweep_angle_deg" in active_params:
            bound_bits.append(
                f"sweep=[{bounds.sweep_angle_deg[0]:.1f}, {bounds.sweep_angle_deg[1]:.1f}]°"
            )
        if "thickness" in active_params:
            bound_bits.append(
                f"t=[{bounds.thickness[0]*1000:.2f}, {bounds.thickness[1]*1000:.2f}]mm"
            )
        thick_header = (
            f"- **Fin Thickness Bounds:** `[{bounds.thickness[0] * 1000:.2f}, "
            f"{bounds.thickness[1] * 1000:.2f}] mm`"
            if "thickness" in active_params
            else f"- **Fixed Fin Thickness:** `{oc.thickness * 1000:.2f} mm`"
        )
        bounds_line = (
            f"- **Search Bounds:** `{' | '.join(bound_bits)}`"
            if bound_bits
            else "- **Search Bounds:** `continuous parameters locked`"
        )
        eps_mode = normalize_flutter_epsilon_mode(config.flutter_epsilon_mode)
        eps_mode_desc = (
            "swept trapezoid centroid (ε = C_x/c_r - 0.25)"
            if eps_mode == "swept_centroid"
            else "fixed symmetric (ε = 0.25, Y = 270.92 kPa)"
        )
        flutter_note = (
            f"V_f >= {config.min_flutter_sf:.2f} × V_flight "
            f"(G_E = {config.fin_shear_modulus_pa / 1e9:.2f} GPa, mode = {eps_mode_desc})"
            if config.min_flutter_sf > 0.0
            else (
                f"disabled (FOS = 0, G_E = {config.fin_shear_modulus_pa / 1e9:.2f} GPa, "
                f"mode = {eps_mode_desc})"
            )
        )
        bs_fos = f"{bs.flutter_fos:.2f}" if bs.flutter_fos is not None else "N/A"
        os_fos = f"{os_.flutter_fos:.2f}" if os_.flutter_fos is not None else "N/A"
        fos_delta = (
            f"{os_.flutter_fos - bs.flutter_fos:+.2f}"
            if (bs.flutter_fos is not None and os_.flutter_fos is not None)
            else "N/A"
        )
        bs_eps = f"{bs.flutter_epsilon:.3f}" if bs.flutter_epsilon is not None else "N/A"
        os_eps = f"{os_.flutter_epsilon:.3f}" if os_.flutter_epsilon is not None else "N/A"
        eps_delta = (
            f"{os_.flutter_epsilon - bs.flutter_epsilon:+.3f}"
            if (bs.flutter_epsilon is not None and os_.flutter_epsilon is not None)
            else "N/A"
        )
        overhang_line = (
            "- **Max Aft Overhang Constraint:** "
            f"`m + c_t - c_r <= {config.max_aft_overhang_m * 1000:.1f} mm`"
            if config.max_aft_overhang_m is not None
            else "- **Max Aft Overhang Constraint:** `unconstrained`"
        )
        lines = [
            f"# Fin Shape Optimization Report - {stem}",
            "",
            f"- **Target Stage Optimized:** `{target_stage_name}` (all other stages kept fixed)",
            f"- **Optimized Parameters:** `{', '.join(opt_labels) if opt_labels else 'none'}`",
            (
                f"- **Locked Parameters:** "
                f"`{', '.join(locked_labels) if locked_labels else 'none'}`"
            ),
            thick_header,
            bounds_line,
            (
                f"- **Flight Point:** Mach `{config.mach:.2f}` @ "
                f"`{config.altitude_m:.1f} m`, AoA `{config.aoa_deg:.1f}°`"
            ),
            (
                f"- **Stability Constraint:** `SM >= {config.min_static_margin_cal:.2f} cal` "
                f"(`X_cg = {cg_x_m:.3f} m`, source: `{cg_source}`)"
            ),
            f"- **Flutter Constraint:** `{flutter_note}`",
            (
                f"- **Max Taper Ratio Constraint:** `c_t / c_r <= {config.max_taper_ratio:.3f}`"
                if config.max_taper_ratio < 1.0 - 1e-6
                else "- **Max Taper Ratio Constraint:** `c_t / c_r <= 1.000`"
            ),
            overhang_line,
            (
                "- **Flutter Formula (Updated NACA TN 4197 / Bennett PoF #615 & #617):** "
                f"`{FLUTTER_FORMULA_DISPLAY}`"
            ),
            (
                f"- **Evaluations Completed:** `{len(evals)} / {config.max_sims}` "
                f"(`dry_run={best.is_dry_run}`)"
            ),
            "",
            "## Baseline vs Optimized Target Fin",
            "",
            "| Metric | Baseline | Optimized | Change |",
            "| :--- | ---: | ---: | ---: |",
            (
                f"| Cross Section | `{bc.cross_section.value}` "
                f"| `{oc.cross_section.value}` | {cs_change} |"
            ),
            (
                f"| Root Chord (mm) | `{bc.root_chord*1000:.2f}` "
                f"| `{oc.root_chord*1000:.2f}` | `{root_change}` |"
            ),
            (
                f"| Tip Chord (mm) | `{bc.tip_chord*1000:.2f}` "
                f"| `{oc.tip_chord*1000:.2f}` | `{tip_change}` |"
            ),
            (
                f"| Span / Height (mm) | `{bc.span*1000:.2f}` "
                f"| `{oc.span*1000:.2f}` | `{span_change}` |"
            ),
            (
                f"| LE Sweep Angle (deg) | `{bc.sweep_angle_deg:.2f}` "
                f"| `{oc.sweep_angle_deg:.2f}` | `{sweep_change}` |"
            ),
            (
                f"| Thickness (mm) | `{bc.thickness*1000:.2f}` "
                f"| `{oc.thickness*1000:.2f}` | `{thick_change}` |"
            ),
            (
                f"| Barrowman $X_{{CP}}$ (m) | `{bs.x_cp_m:.4f}` "
                f"| `{os_.x_cp_m:.4f}` | `{os_.x_cp_m-bs.x_cp_m:+.4f}` |"
            ),
            (
                f"| Static Margin (cal) | `{bs.static_margin_cal:.2f}` "
                f"| `{os_.static_margin_cal:.2f}` "
                f"| `{os_.static_margin_cal-bs.static_margin_cal:+.2f}` |"
            ),
            (
                f"| Flutter Speed $V_f$ (m/s) | `{bs.v_flutter_m_s:.1f}` "
                f"| `{os_.v_flutter_m_s:.1f}` "
                f"| `{os_.v_flutter_m_s - bs.v_flutter_m_s:+.1f}` |"
            ),
            (
                f"| Flutter FOS ($V_f / V$) | `{bs_fos}` "
                f"| `{os_fos}` "
                f"| `{fos_delta}` |"
            ),
            (
                f"| Flutter Offset $\\varepsilon$ | `{bs_eps}` "
                f"| `{os_eps}` "
                f"| `{eps_delta}` |"
            ),
            (
                f"| **{scope_lbl}** | **`{baseline.cd_total:.6f}`** "
                f"| **`{best.cd_total:.6f}`** | **`{delta_cd:+.6f} ({delta_pct:+.2f}%)`** |"
            ),
            *extra_cd_rows,
            "",
        ]
        if cd_plot_path is not None:
            lines.append(f"- **Cd vs Fin Shape Plot:** `{cd_plot_path.name}`")
        cfd_imgs = [e.contour_png for e in evals if e.contour_png]
        if cfd_imgs:
            lines.append(
                f"- **Per-Simulation CFD Contours (`cfd_images/`):** `{len(cfd_imgs)}` PNG(s)"
            )
        if locked_mesh is not None:
            gci_s = f", GCI={locked_mesh.gci_fine_pct:.2f}%" if locked_mesh.gci_fine_pct else ""
            cells_s = f", cells={locked_mesh.mesh_cells:,}" if locked_mesh.mesh_cells else ""
            lines.append(
                f"- **Locked Converged Mesh:** `{locked_mesh.mesh_preset.value}` "
                f"(scale=`{locked_mesh.mesh_scale:.4f}`, y+=`{locked_mesh.target_yplus:.2f}`, "
                f"L{locked_mesh.optimal_level}/{locked_mesh.finest_level}{cells_s}{gci_s})"
            )
        if optimized_ork_path is not None:
            lines.append(f"- **Optimized `.ork`:** `{optimized_ork_path.name}`")
        if best_step_path is not None:
            lines.append(f"- **Optimized CAD STEP:** `{best_step_path}`")
        if analytic_preopt is not None:
            pc = analytic_preopt.best_candidate
            lines.extend([
                "",
                "## Pre-CFD Analytical / OpenRocket Search",
                "",
                f"- **Engine:** `{analytic_preopt.engine}`",
                (
                    f"- **Evaluations:** `{analytic_preopt.evaluations}` "
                    f"(`{analytic_preopt.feasible_count}` feasible) in "
                    f"`{analytic_preopt.elapsed_sec:.2f} s`"
                ),
                (
                    f"- **Pre-Search $C_D$ Reduction:** `{analytic_preopt.baseline_cd:.6f}` -> "
                    f"`{analytic_preopt.best_cd:.6f}`"
                ),
                (
                    f"- **Seeded Candidate (Sim 2):** `cs={pc.cross_section.value}`, "
                    f"`cr={pc.root_chord*1000:.2f} mm`, `ct={pc.tip_chord*1000:.2f} mm`, "
                    f"`span={pc.span*1000:.2f} mm`, `sweep={pc.sweep_angle_deg:.2f}°`, "
                    f"`t={pc.thickness*1000:.2f} mm`"
                ),
            ])
            if analytic_preopt.fallback_reason:
                lines.append(f"- **Fallback Reason:** `{analytic_preopt.fallback_reason}`")

        # Supersonic Mach-cone diagnostics
        if config.mach > 1.0:
            mc_diag = compute_mach_cone_diagnostics(config.mach, oc.sweep_angle_deg)
            le_state = (
                "Subsonic leading edge (weak compression wave)"
                if mc_diag.is_subsonic_leading_edge
                else "Supersonic leading edge (detached/oblique bow shock wave drag)"
            )
            lines.extend([
                "",
                "## Supersonic Leading-Edge Mach-Cone Diagnostic",
                "",
                (
                    f"- **Mach Cone Sweep Boundary ($\\Lambda_{{\\text{{Mach}}}}$):** "
                    f"`{mc_diag.mach_cone_sweep_deg:.2f}°` at Mach `{mc_diag.mach:.2f}`"
                ),
                (
                    f"- **Optimized LE Sweep ($\\Lambda_{{\\text{{LE}}}}$):** "
                    f"`{mc_diag.sweep_angle_deg:.2f}°` -> Normal Mach "
                    f"$M_n = M_\\infty \\cos\\Lambda_{{\\text{{LE}}}}$ = "
                    f"`{mc_diag.normal_mach:.3f}` (**{le_state}**)"
                ),
            ])

        # Composite Shear Modulus (G_E) Thickness Sensitivity
        target_fos_sens = config.min_flutter_sf if config.min_flutter_sf > 0.0 else 2.0
        ge_rows = compute_flutter_thickness_sensitivity(
            oc,
            mach=config.mach,
            altitude_m=config.altitude_m,
            target_fos=target_fos_sens,
            epsilon_mode=eps_mode,
        )
        lines.extend([
            "",
            (
                f"## Composite Shear Modulus ($G_E$) Thickness Sizing "
                f"(`FOS = {target_fos_sens:.2f}`)"
            ),
            "",
            "| Laminate Class | Effective $G_E$ (GPa) | Required Plate Thickness (mm) |",
            "| :--- | ---: | ---: |",
        ])
        for gr in ge_rows:
            lines.append(
                f"| {gr.label} | `{gr.shear_modulus_gpa:.1f}` | `{gr.required_thickness_mm:.2f}` |"
            )
        if config.mach >= 1.2 and (
            oc.thickness >= 0.004
            or oc.cross_section != FinCrossSection.SQUARE
            or any(e.phase == "verify_profile" for e in evals)
        ):
            lines.extend([
                "",
                (
                    "- **Bevel Stiffness Advisory:** Beveling thick supersonic fins (`t >= 4 mm`) "
                    "to `double_wedge` or `airfoil` cuts pressure wave drag strongly, "
                    "but reduces torsional rigidity ($J \\propto t^3$) relative to a flat "
                    "plate of identical max thickness. Retaining a `50% to 60%` central flat "
                    "plateau with `15° to 20°` chamfers preserves flat-plate flutter margin."
                ),
            ])

        if coupled_full_stack_sm_cal is not None:
            sm_status = (
                "PASS"
                if coupled_full_stack_sm_cal >= config.min_static_margin_cal
                else f"BELOW TARGET (< {config.min_static_margin_cal:.2f} cal)"
            )
            lines.extend([
                "",
                "## Coupled Full-Stack Static Margin Advisory",
                "",
                (
                    f"- **Full-Stack Barrowman SM (All Stages):** "
                    f"`{coupled_full_stack_sm_cal:.3f} cal` ({sm_status}). "
                    "When optimizing an isolated upper stage independently, always "
                    "re-verify full-stack pad stability with the lower booster fins attached."
                ),
            ])
        report_path.write_text("\n".join(lines), encoding="utf-8")

    return history_path, csv_path, report_path, cd_plot_path


def _default_fluent_evaluator(
    source_ork: Path,
    target_ids: tuple[int, int, int],
    domain_mode: DomainMode,
    fluent_line_callback: Callable[[str], None] | None = None,
    locked_mesh_box: list[LockedMeshCharacteristics | None] | None = None,
) -> CandidateEvaluator:
    """Create live Fluent evaluation closure with initial mesh-convergence locking & msmpi retry."""
    box = locked_mesh_box if locked_mesh_box is not None else [None]
    preferred_mpi: list[str | None] = [None]

    def _eval(
        sim_idx: int,
        phase: str,
        cand_rocket: RocketModel,
        candidate: FinCandidate,
        sim_dir: Path,
        config: FinOptimizationConfig,
        high_fidelity: bool,
    ) -> tuple[float, float | None, float | None, float | None, int | None]:
        sim_dir.mkdir(parents=True, exist_ok=True)
        cand_ork = sim_dir / f"candidate_{sim_idx:02d}.ork"
        write_modified_ork(source_ork, cand_ork, target_ids, candidate)

        solver_rec = recommend_solver(
            cand_rocket,
            FlightCondition(mach=config.mach, altitude_m=config.altitude_m, aoa_deg=config.aoa_deg),
        )
        res_rec = recommend_resources(
            rocket=cand_rocket,
            mach=config.mach,
            aoa_deg=config.aoa_deg,
            solver_type=solver_rec.solver_type,
            requested_cores=config.cores,
            ram_limit_gb=config.ram_limit_gb,
        )
        effective_max_cells = config.max_cells or res_rec.max_safe_cells

        locked = box[0]
        run_baseline_conv = (
            phase == "baseline" and locked is None and config.mesh_convergence_baseline
        )
        if run_baseline_conv:
            preset = config.mesh_preset
            yplus = config.target_yplus
            mesh_conv_cfg = MeshConvergenceConfig(
                enabled=True,
                cd_rel_tol=config.mesh_conv_tol,
                max_levels=config.mesh_conv_max_levels,
                refinement_factor=config.mesh_conv_factor,
                max_cells=effective_max_cells,
            )
            mesh_scale: float | None = None
        elif high_fidelity:
            mesh_conv_cfg = MeshConvergenceConfig(enabled=False)
            can_refine_verify = (
                locked is not None
                and locked.converged
                and (
                    locked.mesh_cells is None
                    or (locked.mesh_cells * 2.0 <= effective_max_cells)
                )
            )
            if locked is not None and can_refine_verify:
                preset = config.verify_preset
                yplus = config.verify_yplus
                if locked.mesh_preset == config.verify_preset:
                    mesh_scale = min(
                        1.0,
                        round(locked.mesh_scale / max(config.mesh_conv_factor, 1.05), 6),
                    )
                else:
                    mesh_scale = None
            elif locked is not None:
                preset = locked.mesh_preset
                yplus = locked.target_yplus
                mesh_scale = locked.mesh_scale
                if fluent_line_callback is not None:
                    with contextlib.suppress(Exception):
                        fluent_line_callback(
                            f"[ork2cfd] Verification Sim keeping locked RAM-safe mesh "
                            f"(scale={mesh_scale:.4f}, y+={yplus:.1f}, "
                            f"cells={locked.mesh_cells or 'auto'}) to prevent out-of-memory crash."
                        )
            else:
                preset = config.verify_preset
                yplus = config.verify_yplus
                mesh_scale = None
        else:
            preset = locked.mesh_preset if locked is not None else config.mesh_preset
            yplus = locked.target_yplus if locked is not None else config.target_yplus
            mesh_conv_cfg = MeshConvergenceConfig(enabled=False)
            mesh_scale = locked.mesh_scale if locked is not None else None

        cfg = PipelineConfig(
            cad=CadConfig(
                tip_blunt_radius_m=config.blunt_radius_m,
                apply_fin_fillets=False,
            ),
            domain=DomainConfig(
                mode=domain_mode,
                shape=config.enclosure_shape,
                boi=BoiConfig(enabled=True),
            ),
            flight=FlightCondition(
                mach=config.mach,
                altitude_m=config.altitude_m,
                aoa_deg=config.aoa_deg,
                target_yplus=yplus,
                mesh_preset=preset,
                cores=config.cores,
                iterations=config.iterations,
                ram_limit_gb=config.ram_limit_gb,
            ),
            deliverables=DeliverableConfig(
                export_step=True,
                export_rocket_step=False,
                export_stl=False,
                export_verification=False,
                generate_scripts=True,
                build_wbpj=False,
                archive_wbpz=False,
                auto_run_cfd=False,
            ),
            mesh_convergence=mesh_conv_cfg,
            stage_selection=config.stage_selection,
        )
        pkg_res = run_pipeline(
            ork_path=cand_ork,
            output_dir=sim_dir,
            config=cfg,
            rocket_override=cand_rocket,
        )
        ansys_install = select_best_installation(cfg.deliverables.ansys_version)

        if run_baseline_conv:
            conv_kw: dict[str, object] = {}
            if preferred_mpi[0] is not None:
                conv_kw["mpi"] = preferred_mpi[0]
            cfd_res = run_mesh_convergence_blocking(
                output_dir=sim_dir,
                ansys_install=ansys_install,
                conv_config=mesh_conv_cfg,
                base_preset=preset,
                cores=config.cores,
                surf_max_base_m=pkg_res.bl_report.surface_max_size_m,
                rocket_name=pkg_res.rocket.name,
                mach=config.mach,
                target_yplus=yplus,
                line_callback=fluent_line_callback,
                **conv_kw,
            )
            mc = cfd_res.mesh_convergence
            if mc is not None and mc.levels:
                opt_lv = next(
                    (lv for lv in mc.levels if lv.level == mc.optimal_level),
                    mc.levels[-1],
                )
                box[0] = LockedMeshCharacteristics(
                    mesh_preset=preset,
                    mesh_scale=opt_lv.mesh_scale,
                    target_yplus=yplus,
                    optimal_level=mc.optimal_level,
                    finest_level=mc.finest_level,
                    converged=mc.converged,
                    stop_reason=mc.stop_reason,
                    surf_max_m=opt_lv.surf_max_m,
                    mesh_cells=opt_lv.mesh_cells,
                    gci_fine_pct=mc.gci_fine_pct,
                    source=str(sim_dir / "mesh_convergence.json"),
                )
                opt_dir = sim_dir / "mesh_convergence" / f"level_{mc.optimal_level:02d}"
                opt_parsed = parse_cfd_results(opt_dir) if opt_dir.exists() else None
                if opt_parsed is not None and opt_parsed.runs:
                    cfd_res = opt_parsed
        else:
            solve_kw: dict[str, object] = {"mesh_scale": mesh_scale}
            if preferred_mpi[0] is not None:
                solve_kw["mpi"] = preferred_mpi[0]
            try:
                cfd_res = run_fluent_solve_blocking(
                    output_dir=sim_dir,
                    ansys_install=ansys_install,
                    cores=config.cores,
                    line_callback=fluent_line_callback,
                    **solve_kw,
                )
            except AnsysError as exc:
                if preferred_mpi[0] is not None or not _is_mpi_error(exc):
                    raise
                print(
                    f"[ork2cfd] Sim {sim_idx} default MPI failed ({exc}); "
                    "retrying once with -mpi=msmpi..."
                )
                cfd_res = run_fluent_solve_blocking(
                    output_dir=sim_dir,
                    ansys_install=ansys_install,
                    cores=config.cores,
                    line_callback=fluent_line_callback,
                    mpi="msmpi",
                    mesh_scale=mesh_scale,
                )
                preferred_mpi[0] = "msmpi"
        if not cfd_res.runs:
            raise Ork2CfdError(
                f"Simulation {sim_idx} ({phase}) completed without Cd results in '{sim_dir}'."
            )
        run = cfd_res.runs[0]
        fin_cd = next((z.cd for z in run.zones if "fins" in z.zone.lower()), None)
        return (
            float(run.total_cd),
            float(fin_cd) if fin_cd is not None else None,
            float(run.total_drag_n),
            run.wall_yplus_avg,
            cfd_res.mesh_cells,
        )

    return _eval


def run_fin_optimization(
    ork_path: Path,
    output_dir: Path,
    config: FinOptimizationConfig | None = None,
    bounds: FinDesignBounds | None = None,
    evaluator: CandidateEvaluator | None = None,
    progress_callback: ProgressCallback | None = None,
    eval_callback: Callable[[list[SimEvaluation]], None] | None = None,
    fluent_line_callback: Callable[[str], None] | None = None,
) -> FinOptimizationResult:
    """
    Execute a constrained <=10-sim aerodynamic fin optimization campaign for any .ork rocket.

    Phases (cross-section screening is skipped by default to keep the .ork cross-section fixed):
      1. Baseline evaluation (plus optional cross-section screen if `screen_cross_sections` set)
      2. Maximin feasible Latin Hypercube DoE on the active cross-section
      3. Sequential Bayesian Optimization (ARD Matérn-5/2 GP + Expected Improvement)
      4. Optional high-fidelity verification run (when max_sims >= 8 and not dry-run)
    """
    cfg = config or FinOptimizationConfig()
    if cfg.max_sims < 3:
        raise Ork2CfdError("`max_sims` must be at least 3 for baseline + screen + improvement.")
    dedup_params = tuple(dict.fromkeys(cfg.active_params))
    for pname in dedup_params:
        if pname not in ACTIVE_CONTINUOUS_PARAMS:
            raise Ork2CfdError(
                f"Unsupported fin parameter '{pname}'. Allowed: {ACTIVE_CONTINUOUS_PARAMS}."
            )
    if not dedup_params and not cfg.screen_cross_sections:
        raise Ork2CfdError(
            "Select at least one fin parameter to optimize "
            "(root_chord, tip_chord, span, sweep_angle_deg, thickness, or cross_section)."
        )
    if dedup_params != cfg.active_params:
        cfg = dataclasses.replace(cfg, active_params=dedup_params)

    src_ork = Path(ork_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_rocket = parse_ork_file(src_ork)
    selected_indices = full_rocket.resolve_stage_indices(cfg.stage_selection)
    sim_rocket = full_rocket.select_stages(cfg.stage_selection)
    stem = sanitize_stem(sim_rocket.name)

    try:
        target_ids, target_stage, parent_comp, target_fin = resolve_target_fin(
            sim_rocket, cfg.target_fin_stage
        )
        # Map target stage index directly to full_rocket so identical stage names never collide
        full_target_ids = (selected_indices[target_ids[0]], target_ids[1], target_ids[2])
    except Ork2CfdError:
        full_target_ids, _f_stage, _f_comp, _f_fin = resolve_target_fin(
            full_rocket, cfg.target_fin_stage
        )
        if full_target_ids[0] not in selected_indices:
            raise Ork2CfdError(
                f"Target fin stage '{cfg.target_fin_stage}' is not included in active "
                f"stage selection '{cfg.stage_selection}'."
            ) from None
        sim_s_idx = selected_indices.index(full_target_ids[0])
        target_ids = (sim_s_idx, full_target_ids[1], full_target_ids[2])
        target_stage = sim_rocket.stages[sim_s_idx]
        parent_comp = target_stage.components[target_ids[1]]
        target_fin = parent_comp.fins[target_ids[2]]

    stage_offset_m = (
        full_rocket.stages[selected_indices[0]].axial_start if selected_indices else 0.0
    )
    if cfg.cg_x_m is not None:
        raw_cg = float(cfg.cg_x_m)
        if stage_offset_m > 1e-6 and raw_cg >= stage_offset_m:
            cg_x_m = raw_cg - stage_offset_m
            cg_source = "user_specified_shifted"
        else:
            cg_x_m = raw_cg
            cg_source = "user_specified"
    else:
        cg_x_m, cg_source = estimate_cg_from_ork(src_ork, cfg.stage_selection)

    design_bounds = bounds or default_bounds_for_fin(target_fin, parent_comp, config=cfg)
    base_candidate = candidate_from_fin(target_fin)
    domain_mode = resolve_domain_mode(sim_rocket, cfg)
    config_signature: dict[str, object] = {
        "stem": stem,
        "stage_selection": cfg.stage_selection,
        "target_stage_index": int(full_target_ids[0]),
        "target_stage_name": target_stage.name,
        "mach": round(float(cfg.mach), 6),
        "altitude_m": round(float(cfg.altitude_m), 3),
        "aoa_deg": round(float(cfg.aoa_deg), 4),
        "min_static_margin_cal": round(float(cfg.min_static_margin_cal), 4),
        "min_flutter_sf": round(float(cfg.min_flutter_sf), 4),
        "fin_shear_modulus_pa": round(float(cfg.fin_shear_modulus_pa), 1),
        "flutter_epsilon_mode": normalize_flutter_epsilon_mode(cfg.flutter_epsilon_mode),
        "cg_x_m": round(float(cg_x_m), 5),
        "active_params": list(cfg.active_params),
        "screen_cross_sections": [cs.value for cs in cfg.screen_cross_sections],
        "dry_run": bool(cfg.dry_run),
    }
    if cfg.min_root_chord_m is not None:
        config_signature["min_root_chord_m"] = round(float(cfg.min_root_chord_m), 6)
    if cfg.max_root_chord_m is not None:
        config_signature["max_root_chord_m"] = round(float(cfg.max_root_chord_m), 6)
    if cfg.min_tip_chord_m is not None:
        config_signature["min_tip_chord_m"] = round(float(cfg.min_tip_chord_m), 6)
    if cfg.max_tip_chord_m is not None:
        config_signature["max_tip_chord_m"] = round(float(cfg.max_tip_chord_m), 6)
    if cfg.min_span_m is not None:
        config_signature["min_span_m"] = round(float(cfg.min_span_m), 6)
    if cfg.max_span_m is not None:
        config_signature["max_span_m"] = round(float(cfg.max_span_m), 6)
    if cfg.min_sweep_angle_deg is not None:
        config_signature["min_sweep_angle_deg"] = round(float(cfg.min_sweep_angle_deg), 4)
    if cfg.max_sweep_angle_deg is not None:
        config_signature["max_sweep_angle_deg"] = round(float(cfg.max_sweep_angle_deg), 4)
    if cfg.min_thickness_m is not None:
        config_signature["min_thickness_m"] = round(float(cfg.min_thickness_m), 6)
    if cfg.max_thickness_m is not None:
        config_signature["max_thickness_m"] = round(float(cfg.max_thickness_m), 6)
    if cfg.max_taper_ratio < 1.0 - 1e-6:
        config_signature["max_taper_ratio"] = round(float(cfg.max_taper_ratio), 4)
    if cfg.max_aft_overhang_m is not None:
        config_signature["max_aft_overhang_m"] = round(float(cfg.max_aft_overhang_m), 5)
    if cfg.verify_cross_sections:
        config_signature["verify_cross_sections"] = [cs.value for cs in cfg.verify_cross_sections]
    if not cfg.use_analytic_preopt:
        config_signature["use_analytic_preopt"] = False
    if cfg.analytic_only_then_cfd:
        config_signature["analytic_only_then_cfd"] = True

    def _check_feasibility(cand: FinCandidate) -> tuple[RocketModel, object]:
        mutated = apply_candidate_to_rocket(sim_rocket, target_ids, cand)
        stab = evaluate_constraints(
            mutated, target_fin, parent_comp, cand, cg_x_m, cg_source, cfg
        )
        return mutated, stab

    def _resume_matches(saved: dict[str, object]) -> bool:
        saved_sig = saved.get("config_signature")
        if isinstance(saved_sig, dict):
            return saved_sig == config_signature
        return (
            saved.get("stem") == stem
            and saved.get("target_stage_name") == target_stage.name
            and round(float(saved.get("mach", -1.0)), 6) == config_signature["mach"]
            and round(float(saved.get("altitude_m", -1e9)), 3) == config_signature["altitude_m"]
            and round(float(saved.get("aoa_deg", -1e9)), 4) == config_signature["aoa_deg"]
            and round(float(saved.get("min_static_margin_cal", -1.0)), 4)
            == config_signature["min_static_margin_cal"]
            and list(saved.get("active_params") or []) == config_signature["active_params"]
        )

    history_file = out_dir / "optimization_history.json"
    evals: list[SimEvaluation] = []
    initial_locked_mesh: LockedMeshCharacteristics | None = None
    initial_preopt: AnalyticPreoptSummary | None = None
    if cfg.resume and history_file.exists():
        try:
            saved = json.loads(history_file.read_text(encoding="utf-8"))
            if isinstance(saved, dict) and _resume_matches(saved):
                evals = [SimEvaluation.from_dict(item) for item in (saved.get("evaluations") or [])]
                if isinstance(saved.get("locked_mesh"), dict):
                    initial_locked_mesh = LockedMeshCharacteristics.from_dict(
                        saved["locked_mesh"]
                    )
                if isinstance(saved.get("analytic_preopt"), dict):
                    initial_preopt = AnalyticPreoptSummary.from_dict(saved["analytic_preopt"])
        except Exception:
            evals = []
            initial_locked_mesh = None
            initial_preopt = None
    analytic_preopt_box: list[AnalyticPreoptSummary | None] = [initial_preopt]
    if initial_locked_mesh is None and cfg.mesh_convergence_source is not None:
        initial_locked_mesh = load_locked_mesh_from_convergence(
            cfg.mesh_convergence_source,
            fallback_preset=cfg.mesh_preset,
            fallback_yplus=cfg.target_yplus,
        )
    if cfg.resume and initial_locked_mesh is None:
        baseline_conv = out_dir / "sim_01_baseline" / "mesh_convergence.json"
        if baseline_conv.exists():
            initial_locked_mesh = load_locked_mesh_from_convergence(
                baseline_conv,
                fallback_preset=cfg.mesh_preset,
                fallback_yplus=cfg.target_yplus,
            )
    locked_mesh_box: list[LockedMeshCharacteristics | None] = [initial_locked_mesh]
    if evals and eval_callback is not None:
        eval_callback(list(evals))

    live_eval_fn = (
        evaluator
        if evaluator is not None
        else _default_fluent_evaluator(
            src_ork,
            full_target_ids,
            domain_mode,
            fluent_line_callback=fluent_line_callback,
            locked_mesh_box=locked_mesh_box,
        )
    )

    def _run_one(phase: str, cand: FinCandidate, *, high_fidelity: bool = False) -> SimEvaluation:
        sim_idx = len(evals) + 1
        mutated, stab = _check_feasibility(cand)
        mutated_fin = mutated.stages[target_ids[0]].components[target_ids[1]].fins[target_ids[2]]
        sim_dir = out_dir / f"sim_{sim_idx:02d}_{phase}"
        if progress_callback is not None:
            progress_callback(
                f"Sim {sim_idx}/{cfg.max_sims} [{phase}]: {cand.cross_section.value} "
                f"cr={cand.root_chord*1000:.0f} ct={cand.tip_chord*1000:.0f} "
                f"span={cand.span*1000:.0f} sweep={cand.sweep_angle_deg:.1f}° "
                f"t={cand.thickness*1000:.2f} (SM={stab.static_margin_cal:.2f} cal)",
                min(0.92, sim_idx / max(cfg.max_sims, 1)),
            )

        if cfg.dry_run and evaluator is None:
            cd_tot, cd_fins = estimate_analytic_drag(mutated, mutated_fin, cfg)
            ev = SimEvaluation(
                sim_index=sim_idx,
                phase=phase,
                candidate=cand,
                stability=stab,
                cd_total=cd_tot,
                cd_fins=cd_fins,
                total_drag_n=None,
                wall_yplus_avg=None,
                mesh_cells=None,
                run_dir=str(sim_dir),
                is_dry_run=True,
            )
        else:
            cd_tot, cd_fins, drag_n, yp, cells = live_eval_fn(
                sim_idx, phase, mutated, cand, sim_dir, cfg, high_fidelity
            )
            contour_rel: str | None = None
            if evaluator is None:
                case_p, data_p, _pngs = find_solved_files(sim_dir)
                if case_p is not None and data_p is not None:
                    atmo = compute_atmosphere(cfg.altitude_m)
                    v_inf = max(0.01, cfg.mach) * atmo.speed_of_sound_m_s
                    local_png = sim_dir / f"sim_{sim_idx:02d}_cfd_contours.png"
                    rendered = render_fluent_hdf5_contours(
                        case_p,
                        data_p,
                        local_png,
                        title=(
                            f"Sim {sim_idx} [{phase}] | {cand.cross_section.value} "
                            f"cr={cand.root_chord*1000:.0f} ct={cand.tip_chord*1000:.0f} "
                            f"span={cand.span*1000:.0f} sweep={cand.sweep_angle_deg:.1f}° "
                            f"t={cand.thickness*1000:.2f} | Cd={cd_tot:.5f} "
                            f"| SM={stab.static_margin_cal:.2f} cal"
                        ),
                        rocket=mutated,
                        target_fin=mutated_fin,
                        mach_inf=cfg.mach,
                        p_inf_pa=atmo.pressure_pa,
                        rho_inf=atmo.density_kg_m3,
                        v_inf=v_inf,
                    )
                    if rendered is not None and rendered.exists():
                        images_dir = out_dir / "cfd_images"
                        images_dir.mkdir(parents=True, exist_ok=True)
                        dest_name = (
                            f"sim_{sim_idx:02d}_{phase}_{cand.cross_section.value}.png"
                        )
                        shutil.copy2(rendered, images_dir / dest_name)
                        contour_rel = f"cfd_images/{dest_name}"
            ev = SimEvaluation(
                sim_index=sim_idx,
                phase=phase,
                candidate=cand,
                stability=stab,
                cd_total=cd_tot,
                cd_fins=cd_fins,
                total_drag_n=drag_n,
                wall_yplus_avg=yp,
                mesh_cells=cells,
                run_dir=str(sim_dir),
                is_dry_run=False,
                contour_png=contour_rel,
            )
        ok_cd, bad_reason = is_valid_aerodynamic_cd(ev.cd_total, ev.wall_yplus_avg)
        if not ok_cd:
            if phase == "baseline" or sim_idx == 1:
                raise Ork2CfdError(
                    f"Baseline Simulation 1 diverged ({bad_reason}). Aborting optimization early "
                    "— check Mach number, Stage selection, or apply RAM-Safe Recommended Settings "
                    "(y+=30)."
                )
            ev = dataclasses.replace(ev, diverged=True)
            warn_msg = (
                f"[WARN] Sim {sim_idx} diverged ({bad_reason}); "
                "excluding from GP surrogate and best-fin selection."
            )
            if fluent_line_callback is not None:
                with contextlib.suppress(Exception):
                    fluent_line_callback(warn_msg)
        evals.append(ev)
        _write_outputs(
            out_dir,
            stem,
            target_stage.name,
            cg_x_m,
            cg_source,
            cfg,
            design_bounds,
            evals,
            locked_mesh=locked_mesh_box[0],
            config_signature=config_signature,
            analytic_preopt=analytic_preopt_box[0],
        )
        if eval_callback is not None:
            eval_callback(list(evals))
        return ev

    if cfg.analytic_only_then_cfd:
        # Fast Analytic-Proxy-Only workflow: find best feasible fin analytically / OpenRocket,
        # apply it to the rocket, and run one single CFD simulation on that optimized geometry.
        if not evals:
            base_mut, base_stab = _check_feasibility(base_candidate)
            base_fin_m = (
                base_mut.stages[target_ids[0]].components[target_ids[1]].fins[target_ids[2]]
            )
            base_cd_an, base_fins_an = estimate_analytic_drag(base_mut, base_fin_m, cfg)
            base_ev = SimEvaluation(
                sim_index=1,
                phase="analytic_baseline",
                candidate=base_candidate,
                stability=base_stab,
                cd_total=base_cd_an,
                cd_fins=base_fins_an,
                run_dir=str(out_dir / "sim_01_analytic_baseline"),
                is_dry_run=True,
            )
            evals.append(base_ev)
            if eval_callback is not None:
                eval_callback(list(evals))

        if progress_callback is not None:
            progress_callback(
                "Running analytic / OpenRocket proxy optimization (no multi-sim BO)...",
                0.15,
            )

        # Screen candidate cross-sections analytically if requested
        best_cs = base_candidate.cross_section
        if cfg.screen_cross_sections:
            cs_cands = [base_candidate.cross_section] + [
                cs for cs in cfg.screen_cross_sections if cs != base_candidate.cross_section
            ]
            best_cs_cd = float("inf")
            for cs in cs_cands:
                sc_cand = dataclasses.replace(base_candidate, cross_section=cs)
                sc_mut, sc_stab = _check_feasibility(sc_cand)
                sc_fin = sc_mut.stages[target_ids[0]].components[target_ids[1]].fins[target_ids[2]]
                sc_cd, _ = estimate_analytic_drag(sc_mut, sc_fin, cfg)
                if sc_stab.feasible and sc_cd < best_cs_cd:
                    best_cs_cd = sc_cd
                    best_cs = cs

        preopt_cfg = dataclasses.replace(cfg, screen_cross_sections=(best_cs,))
        if analytic_preopt_box[0] is not None:
            preopt_res = analytic_preopt_box[0]
        else:
            if cfg.use_openrocket_sim and not cfg.dry_run:
                preopt_res = run_openrocket_preopt(
                    src_ork,
                    sim_rocket,
                    target_fin,
                    parent_comp,
                    design_bounds,
                    lambda c: _check_feasibility(c)[1],
                    preopt_cfg,
                    cg_x_m,
                    cg_source,
                )
            else:
                preopt_res = find_analytic_optimal_candidate(
                    sim_rocket,
                    target_fin,
                    target_ids,
                    design_bounds,
                    lambda c: _check_feasibility(c)[1],
                    preopt_cfg,
                )
            analytic_preopt_box[0] = preopt_res

        proxy_cand = preopt_res.best_candidate
        if proxy_cand.cross_section != best_cs:
            proxy_cand = dataclasses.replace(proxy_cand, cross_section=best_cs)
        proxy_mut, proxy_stab = _check_feasibility(proxy_cand)
        proxy_fin_m = (
            proxy_mut.stages[target_ids[0]].components[target_ids[1]].fins[target_ids[2]]
        )
        proxy_cd_an, proxy_fins_an = estimate_analytic_drag(proxy_mut, proxy_fin_m, cfg)

        if not any(e.phase == "analytic_proxy" for e in evals):
            proxy_ev = SimEvaluation(
                sim_index=len(evals) + 1,
                phase="analytic_proxy",
                candidate=proxy_cand,
                stability=proxy_stab,
                cd_total=proxy_cd_an,
                cd_fins=proxy_fins_an,
                run_dir=str(out_dir / "sim_02_analytic_proxy"),
                is_dry_run=True,
            )
            evals.append(proxy_ev)
            if eval_callback is not None:
                eval_callback(list(evals))

        if fluent_line_callback is not None:
            with contextlib.suppress(Exception):
                fluent_line_callback(
                    f"[PRE-OPT] {preopt_res.engine}: Cd {preopt_res.baseline_cd:.5f} -> "
                    f"{preopt_res.best_cd:.5f} ({preopt_res.evaluations} evals, "
                    f"{preopt_res.elapsed_sec:.2f}s) | Applying "
                    f"cr={proxy_cand.root_chord*1000:.1f} "
                    f"ct={proxy_cand.tip_chord*1000:.1f} span={proxy_cand.span*1000:.1f}mm "
                    f"swp={proxy_cand.sweep_angle_deg:.1f}deg t={proxy_cand.thickness*1000:.2f}mm"
                )

        existing_cfd = next((e for e in evals if e.phase == "analytic_cfd"), None)
        if not cfg.dry_run or evaluator is not None:
            if existing_cfd is None:
                cfd_ev = _run_one(
                    "analytic_cfd",
                    proxy_cand,
                    high_fidelity=False,
                )
            else:
                cfd_ev = existing_cfd
            verification_eval = cfd_ev
            best_overall = cfd_ev
        else:
            verification_eval = None
            best_overall = evals[-1]
        baseline_eval = evals[0]
    else:
        # Phase 1: Baseline + cross-section screening (fixed planform)
        if not evals:
            _run_one("baseline", base_candidate)

        tested_cs = {ev.candidate.cross_section for ev in evals}
        for cs in cfg.screen_cross_sections:
            if len(evals) >= cfg.max_sims:
                break
            if cs not in tested_cs:
                screen_cand = FinCandidate(
                    cross_section=cs,
                    root_chord=base_candidate.root_chord,
                    tip_chord=base_candidate.tip_chord,
                    span=base_candidate.span,
                    sweep_angle_deg=base_candidate.sweep_angle_deg,
                    thickness=base_candidate.thickness,
                )
                _run_one("cross_section_screen", screen_cand)
                tested_cs.add(cs)

        screen_pool = [
            e for e in evals if e.phase in {"baseline", "cross_section_screen"} and not e.diverged
        ] or [e for e in evals if e.phase in {"baseline", "cross_section_screen"}]
        feas_screen = [e for e in screen_pool if e.stability.feasible]
        best_cs = min(feas_screen or screen_pool, key=lambda e: e.cd_total).candidate.cross_section

        cs_template = FinCandidate(
            cross_section=best_cs,
            root_chord=base_candidate.root_chord,
            tip_chord=base_candidate.tip_chord,
            span=base_candidate.span,
            sweep_angle_deg=base_candidate.sweep_angle_deg,
            thickness=base_candidate.thickness,
        )

        can_verify = cfg.verify_final and cfg.max_sims >= 8
        has_eval = not cfg.dry_run or evaluator is not None
        reserve_verify = 1 if (can_verify and has_eval) else 0
        extra_verify_cs = (
            tuple(cs for cs in cfg.verify_cross_sections if cs != best_cs)
            if (has_eval and cfg.max_sims >= 5)
            else ()
        )
        already_vp = {e.candidate.cross_section for e in evals if e.phase == "verify_profile"}
        pending_vp_slots = sum(1 for cs in extra_verify_cs if cs not in already_vp)
        max_extra_slots = max(0, cfg.max_sims - 3 - reserve_verify)
        reserve_total = reserve_verify + min(pending_vp_slots, max_extra_slots)
        has_verified = any(e.phase == "verification" for e in evals)
        already_doe = sum(1 for e in evals if e.phase == "doe_lhs")
        total_optim_slots = cfg.max_sims - reserve_total
        if (
            cfg.use_analytic_preopt
            and cfg.active_params
            and len(evals) < total_optim_slots
            and already_doe == 0
            and analytic_preopt_box[0] is None
        ):
            if progress_callback is not None:
                progress_callback(
                    "Running OpenRocket / analytical pre-search to seed Sim 2...", 0.12
                )
            preopt_cfg = dataclasses.replace(cfg, screen_cross_sections=(best_cs,))
            if cfg.use_openrocket_sim and not cfg.dry_run:
                preopt_res = run_openrocket_preopt(
                    src_ork,
                    sim_rocket,
                    target_fin,
                    parent_comp,
                    design_bounds,
                    lambda c: _check_feasibility(c)[1],
                    preopt_cfg,
                    cg_x_m,
                    cg_source,
                )
            else:
                preopt_res = find_analytic_optimal_candidate(
                    sim_rocket,
                    target_fin,
                    target_ids,
                    design_bounds,
                    lambda c: _check_feasibility(c)[1],
                    preopt_cfg,
                )
            analytic_preopt_box[0] = preopt_res
            if fluent_line_callback is not None:
                pc = preopt_res.best_candidate
                with contextlib.suppress(Exception):
                    fluent_line_callback(
                        f"[PRE-OPT] {preopt_res.engine}: Cd {preopt_res.baseline_cd:.5f} -> "
                        f"{preopt_res.best_cd:.5f} ({preopt_res.evaluations} evals, "
                        f"{preopt_res.elapsed_sec:.2f}s) | Seed cr={pc.root_chord*1000:.1f} "
                        f"ct={pc.tip_chord*1000:.1f} span={pc.span*1000:.1f}mm "
                        f"swp={pc.sweep_angle_deg:.1f}deg t={pc.thickness*1000:.2f}mm"
                    )
        if cfg.active_params and len(evals) < total_optim_slots:
            remaining_after_screen = total_optim_slots - len(evals) + already_doe
            target_doe = min(
                max(len(cfg.active_params), 3),
                max(1, remaining_after_screen - 2),
            )
            need_doe = max(0, min(target_doe - already_doe, total_optim_slots - len(evals)))
            if need_doe > 0:
                existing_cs_vecs = [
                    e.candidate.to_vector(cfg.active_params)
                    for e in evals
                    if e.candidate.cross_section == best_cs
                ]
                doe_cands: list[FinCandidate] = []
                if already_doe == 0 and analytic_preopt_box[0] is not None:
                    seed_cand = analytic_preopt_box[0].best_candidate
                    if seed_cand.cross_section != best_cs:
                        seed_cand = FinCandidate(
                            cross_section=best_cs,
                            root_chord=seed_cand.root_chord,
                            tip_chord=seed_cand.tip_chord,
                            span=seed_cand.span,
                            sweep_angle_deg=seed_cand.sweep_angle_deg,
                            thickness=seed_cand.thickness,
                        )
                    seed_vec = seed_cand.to_vector(cfg.active_params)
                    is_distinct = all(
                        sum((a - b) ** 2 for a, b in zip(seed_vec, ev_v, strict=True)) > 1e-10
                        for ev_v in existing_cs_vecs
                    )
                    if is_distinct and _check_feasibility(seed_cand)[1].feasible:
                        doe_cands.append(seed_cand)
                        existing_cs_vecs.append(seed_vec)
                rem_doe = max(0, need_doe - len(doe_cands))
                if rem_doe > 0:
                    doe_cands.extend(
                        sample_feasible_lhs(
                            bounds=design_bounds,
                            active_params=cfg.active_params,
                            template_candidate=cs_template,
                            feasibility_fn=lambda c: _check_feasibility(c)[1],
                            n_samples=rem_doe,
                            existing_vectors=existing_cs_vecs,
                            seed=cfg.seed,
                        )
                    )
                for cand in doe_cands:
                    if len(evals) >= total_optim_slots:
                        break
                    _run_one("doe_lhs", cand)

        # Phase 3: Sequential Bayesian Optimization (GP + Expected Improvement)
        while cfg.active_params and len(evals) < total_optim_slots:
            train_evals = [
                e
                for e in evals
                if e.candidate.cross_section == best_cs
                and e.phase != "verification"
                and not e.diverged
            ]
            if len(train_evals) < 2:
                train_evals = [e for e in evals if not e.diverged and e.phase != "verification"]
            if len(train_evals) < 2:
                train_evals = [e for e in evals if not e.diverged] or list(evals)
            x_train = [e.candidate.to_vector(cfg.active_params) for e in train_evals]
            y_train = [e.cd_total for e in train_evals]
            feas_train = [e.cd_total for e in train_evals if e.stability.feasible]
            y_best_local = min(feas_train) if feas_train else min(y_train)

            gp = GaussianProcessSurrogate(design_bounds, cfg.active_params)
            gp.fit(x_train, y_train)
            is_last_bo = (len(evals) + 1) == total_optim_slots and reserve_verify == 0
            next_cand = propose_next_bo_candidate(
                gp=gp,
                bounds=design_bounds,
                active_params=cfg.active_params,
                template_candidate=cs_template,
                feasibility_fn=lambda c: _check_feasibility(c)[1],
                evaluated_vectors=[e.candidate.to_vector(cfg.active_params) for e in evals],
                y_best=y_best_local,
                seed=cfg.seed + len(evals),
                exploit_only=is_last_bo,
                min_static_margin_cal=cfg.min_static_margin_cal,
                min_flutter_sf=cfg.min_flutter_sf,
            )
            _run_one("bayesian_ei", next_cand)

        feasible_all = [
            e
            for e in evals
            if e.stability.feasible
            and e.phase not in {"verification", "verify_profile"}
            and not e.diverged
        ]
        valid_pre_verify = [
            e for e in evals if e.phase not in {"verification", "verify_profile"} and not e.diverged
        ]
        best_pre_verify = min(
            feasible_all or valid_pre_verify or evals, key=lambda e: e.cd_total
        )

        verification_eval = next(
            (e for e in evals if e.phase == "verification"), None
        )
        if reserve_verify == 1 and not has_verified and len(evals) < cfg.max_sims:
            verification_eval = _run_one(
                "verification",
                best_pre_verify.candidate,
                high_fidelity=True,
            )

        verify_profile_evals: list[SimEvaluation] = [
            e for e in evals if e.phase == "verify_profile" and not e.diverged
        ]
        done_vp_cs = {e.candidate.cross_section for e in evals if e.phase == "verify_profile"}
        for vcs in extra_verify_cs:
            if vcs in done_vp_cs or len(evals) >= cfg.max_sims:
                continue
            vp_cand = dataclasses.replace(best_pre_verify.candidate, cross_section=vcs)
            vp_ev = _run_one("verify_profile", vp_cand, high_fidelity=True)
            if not vp_ev.diverged:
                verify_profile_evals.append(vp_ev)

        verified_pool = [
            e
            for e in (verification_eval, *verify_profile_evals)
            if e is not None and e.stability.feasible and not e.diverged
        ]
        if verified_pool:
            best_overall = min(verified_pool, key=lambda e: e.cd_total)
        else:
            final_feasible = [e for e in evals if e.stability.feasible and not e.diverged]
            final_valid = [e for e in evals if not e.diverged]
            best_overall = min(final_feasible or final_valid or evals, key=lambda e: e.cd_total)
        baseline_eval = evals[0]

    coupled_sm_cal: float | None = None
    if full_rocket.is_multistage and cfg.stage_selection.strip().lower() not in {"", "all"}:
        full_mut = apply_candidate_to_rocket(full_rocket, full_target_ids, best_overall.candidate)
        full_cg_x, _ = estimate_cg_from_ork(src_ork, "all")
        full_cp_x, _ = compute_barrowman_cp(full_mut)
        coupled_sm_cal = (full_cp_x - full_cg_x) / max(full_rocket.max_diameter, 1e-6)
        if coupled_sm_cal < cfg.min_static_margin_cal and fluent_line_callback is not None:
            with contextlib.suppress(Exception):
                fluent_line_callback(
                    f"[WARN] Coupled full-stack static margin with optimized '{target_stage.name}' "
                    f"fins is {coupled_sm_cal:.2f} cal (< {cfg.min_static_margin_cal:.2f} cal). "
                    "Verify loaded booster CG or resize booster span."
                )

    optimized_ork = out_dir / f"{stem}_optimized.ork"
    write_modified_ork(src_ork, optimized_ork, full_target_ids, best_overall.candidate)

    best_step_path: Path | None = None
    if cfg.export_best_cad:
        best_cad_dir = out_dir / "best_cad"
        cad_res = run_pipeline(
            ork_path=optimized_ork,
            output_dir=best_cad_dir,
            config=PipelineConfig(
                cad=CadConfig(tip_blunt_radius_m=cfg.blunt_radius_m),
                domain=DomainConfig(
                    mode=domain_mode,
                    shape=cfg.enclosure_shape,
                    boi=BoiConfig(enabled=True),
                ),
                flight=FlightCondition(
                    mach=cfg.mach,
                    altitude_m=cfg.altitude_m,
                    aoa_deg=cfg.aoa_deg,
                    target_yplus=(
                        locked_mesh_box[0].target_yplus
                        if locked_mesh_box[0] is not None
                        else cfg.verify_yplus
                    ),
                    mesh_preset=(
                        locked_mesh_box[0].mesh_preset
                        if locked_mesh_box[0] is not None
                        else cfg.mesh_preset
                    ),
                    cores=cfg.cores,
                    iterations=cfg.iterations,
                ),
                deliverables=DeliverableConfig(
                    export_step=True,
                    export_rocket_step=True,
                    export_stl=False,
                    export_verification=True,
                    generate_scripts=True,
                    build_wbpj=False,
                    auto_run_cfd=False,
                ),
                stage_selection=cfg.stage_selection,
            ),
        )
        best_step_path = cad_res.step_path

    history_path, csv_path, report_path, cd_plot_path = _write_outputs(
        out_dir,
        stem,
        target_stage.name,
        cg_x_m,
        cg_source,
        cfg,
        design_bounds,
        evals,
        optimized_ork_path=optimized_ork,
        best_step_path=best_step_path,
        locked_mesh=locked_mesh_box[0],
        config_signature=config_signature,
        analytic_preopt=analytic_preopt_box[0],
        best_override=best_overall,
        coupled_full_stack_sm_cal=coupled_sm_cal,
    )
    if not cfg.dry_run:
        try:
            from ..ansys.report_pdf import (
                generate_all_runs_pdf_report,
                generate_run_pdf_report,
            )

            generate_run_pdf_report(out_dir)
            if out_dir.parent.is_dir():
                generate_all_runs_pdf_report(out_dir.parent)
        except Exception:
            pass
    if progress_callback is not None:
        progress_callback("Fin optimization complete.", 1.0)

    cfd_images_dir = out_dir / "cfd_images"
    delta_cd = best_overall.cd_total - baseline_eval.cd_total
    delta_cd_pct = (delta_cd / max(baseline_eval.cd_total, 1e-9)) * 100.0
    return FinOptimizationResult(
        output_dir=out_dir,
        target_stage_name=target_stage.name,
        baseline_eval=baseline_eval,
        best_eval=best_overall,
        verification_eval=verification_eval,
        evaluations=tuple(evals),
        optimized_ork_path=optimized_ork,
        history_json_path=history_path,
        summary_csv_path=csv_path,
        report_md_path=report_path,
        best_step_path=best_step_path,
        delta_cd=delta_cd,
        delta_cd_pct=delta_cd_pct,
        cd_plot_path=cd_plot_path,
        cfd_images_dir=cfd_images_dir if cfd_images_dir.exists() else None,
        locked_mesh=locked_mesh_box[0],
        analytic_preopt=analytic_preopt_box[0],
        coupled_full_stack_sm_cal=coupled_sm_cal,
    )
