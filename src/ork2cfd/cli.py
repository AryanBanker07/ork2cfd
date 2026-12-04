"""Thin Click/Rich CLI for ork2cfd (defaults to launching the desktop GUI)."""

from __future__ import annotations

import math
import webbrowser
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .ansys.next_steps import build_ansys_next_steps_summary
from .ansys.script_generator import _symmetry_multiplier
from .geometry import (
    export_cad_viewer_html,
    export_cad_views_png,
    load_step_for_verification,
    tessellate_domain_zones,
    verify_cad_model,
    write_verification_reports,
)
from .models.cfd import (
    DEFAULT_MESH_CONV_FACTOR,
    DEFAULT_MESH_CONV_MAX_LEVELS,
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
from .models.rocket import FinCrossSection
from .optimize import (
    FLUTTER_EPSILON_MODES,
    FLUTTER_FORMULA_DISPLAY,
    FinOptimizationConfig,
    compute_flutter_thickness_sensitivity,
    compute_mach_cone_diagnostics,
    run_fin_optimization,
)
from .optimize.models import ACTIVE_CONTINUOUS_PARAMS
from .parser.ork_parser import parse_ork_file
from .physics.boundary_layer import compute_boundary_layer
from .physics.regime import recommend_solver
from .pipeline import run_pipeline, sanitize_stem
from .run_log import get_run_log
from .workfile import (
    is_work_file,
    load_work_file,
    register_work_extension_windows,
    unregister_work_extension_windows,
)

console = Console()


def _require_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise click.BadParameter(f"must be a finite number (got {value}).", param_hint=name)
    return val


def _require_positive(
    name: str,
    value: float,
    minimum: float = 0.0,
    inclusive: bool = False,
) -> float:
    val = _require_finite(name, value)
    if (val < minimum) if inclusive else (val <= minimum):
        cmp_lbl = f">= {minimum}" if inclusive else f"> {minimum}"
        raise click.BadParameter(f"must be {cmp_lbl} (got {value}).", param_hint=name)
    return val


@click.group(invoke_without_command=True)
@click.pass_context
def main(ctx: click.Context) -> None:
    """Convert OpenRocket (.ork) files into CFD-ready STEP, ANSYS scripts, and Workbench."""
    run_log = get_run_log()
    run_log.install_exception_hooks()
    if ctx.invoked_subcommand is None:
        from .gui.app import launch_gui

        launch_gui()


@main.command()
@click.argument("input_file", required=False, type=click.Path(exists=True, path_type=Path))
def gui(input_file: Path | None = None) -> None:
    """Launch the ork2cfd desktop GUI (optionally pre-loading an .ork or .work file)."""
    from .gui.app import launch_gui

    if input_file is not None and is_work_file(input_file):
        launch_gui(initial_work=input_file)
    else:
        launch_gui(initial_ork=input_file)


@main.command()
@click.argument("ork_file", type=click.Path(exists=True, path_type=Path))
def inspect(ork_file: Path) -> None:
    """Inspect an OpenRocket (.ork) file and print aerodynamic OML summary."""
    rocket = parse_ork_file(ork_file)
    table = Table(title=f"Rocket OML Summary: {rocket.name}")
    table.add_column("Stage", style="cyan")
    table.add_column("Component", style="bold")
    table.add_column("Type")
    table.add_column("Start (m)", justify="right")
    table.add_column("End (m)", justify="right")
    table.add_column("Fore/Aft R (mm)", justify="right")
    table.add_column("Fins")

    for st in rocket.stages:
        for comp in st.components:
            fins_str = ", ".join(
                f"{f.fin_count}x {f.fin_type} ({f.cross_section.value})" for f in comp.fins
            )
            table.add_row(
                st.name,
                comp.name,
                comp.component_type,
                f"{comp.axial_start:.3f}",
                f"{comp.axial_end:.3f}",
                f"{comp.fore_radius*1000:.1f} -> {comp.aft_radius*1000:.1f}",
                fins_str or "-",
            )

    console.print(table)
    n_sym = rocket.rotational_symmetry_order
    stage_kind = "Multistage" if rocket.is_multistage else "Single-stage"
    console.print(
        f"[bold]Stages:[/] {rocket.stage_count} ({stage_kind}) | "
        f"[bold]Rotational Symmetry:[/] {n_sym}-fold "
        f"({360.0 / n_sym:.1f}° sector / {180.0 / n_sym:.1f}° half-sector)"
    )
    console.print(
        f"[bold]Total Length:[/] {rocket.total_length:.3f} m | "
        f"[bold]Max Dia:[/] {rocket.max_diameter*1000:.1f} mm | "
        f"[bold]Ref Area:[/] {rocket.reference_area:.6f} m^2"
    )
    for w in rocket.warnings:
        console.print(f"[yellow]WARN:[/] {w}")


@main.command()
@click.argument("ork_file", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "out_dir", type=click.Path(path_type=Path), default=None)
@click.option(
    "--mode",
    type=click.Choice([m.value for m in DomainMode]),
    default=DomainMode.FLUID_DOMAIN.value,
)
@click.option(
    "--shape",
    type=click.Choice([s.value for s in EnclosureShape]),
    default=EnclosureShape.BULLET.value,
)
@click.option(
    "--stage",
    default="all",
    help="Stage selection: all, stage_1, stage_2, up_to_2, or stage name.",
)
@click.option("--mach", type=float, default=0.8)
@click.option("--alt", "altitude_m", type=float, default=500.0)
@click.option("--aoa", "aoa_deg", type=float, default=0.0)
@click.option("--yplus", "target_yplus", type=float, default=1.0)
@click.option(
    "--regime",
    type=click.Choice([r.value for r in FlowRegime]),
    default=FlowRegime.AUTO.value,
)
@click.option(
    "--preset",
    type=click.Choice([p.value for p in MeshPreset]),
    default=MeshPreset.STANDARD.value,
)
@click.option("--blunt-mm", type=float, default=1.0)
@click.option("--boi/--no-boi", default=True)
@click.option("--fillets/--no-fillets", default=False)
@click.option("--rail-buttons/--no-rail-buttons", default=False)
@click.option("--launch-lugs/--no-launch-lugs", default=False)
@click.option("--step/--no-step", default=True, help="Export CFD fluid domain .step (m).")
@click.option(
    "--rocket-step/--no-rocket-step",
    default=True,
    help="Also export standalone rocket-only .step with per-component Named Selections.",
)
@click.option(
    "--rocket-only",
    is_flag=True,
    default=False,
    help="Export only the standalone rocket .step (no fluid enclosure, scripts, or Workbench).",
)
@click.option("--stl/--no-stl", default=False, help="Export multi-region ASCII STL mesh (m).")
@click.option(
    "--verify/--no-verify",
    default=True,
    help="Generate 3D HTML CAD viewer, 4-view PNG, and verification report.",
)
@click.option("--wbpj/--no-wbpj", default=True)
@click.option("--wbpz/--no-wbpz", default=False)
@click.option(
    "--run-cfd/--no-run-cfd",
    default=False,
    help="Automatically run headless ANSYS Fluent to compute Cd and save solved .cas.h5/.dat.h5.",
)
@click.option(
    "--sweep-videos/--no-sweep-videos",
    default=False,
    help="Auto-generate 3D axial sweep MP4 videos (Velocity, Pressure, Density) via CFD-Post.",
)
@click.option(
    "--mesh-convergence/--no-mesh-convergence",
    default=False,
    show_default=True,
    help="Iteratively refine mesh from coarse to fine until |ΔCd|/Cd stabilizes.",
)
@click.option(
    "--mesh-conv-tol",
    type=float,
    default=1.0,
    show_default=True,
    help="Relative Cd convergence threshold in percent (e.g. 1.0 = <= 1.0%).",
)
@click.option(
    "--mesh-conv-levels",
    type=int,
    default=DEFAULT_MESH_CONV_MAX_LEVELS,
    show_default=True,
    help="Maximum refinement levels during mesh convergence study.",
)
@click.option(
    "--mesh-conv-factor",
    type=float,
    default=DEFAULT_MESH_CONV_FACTOR,
    show_default=True,
    help="Linear element refinement factor r per level (cells scale ~r^3).",
)
@click.option("--cores", type=int, default=default_fluent_cores, show_default=True)
@click.option(
    "--iters", "iterations", type=int, default=DEFAULT_SOLVER_ITERATIONS, show_default=True
)
def convert(
    ork_file: Path,
    out_dir: Path | None,
    mode: str,
    shape: str,
    stage: str,
    mach: float,
    altitude_m: float,
    aoa_deg: float,
    target_yplus: float,
    regime: str,
    preset: str,
    blunt_mm: float,
    boi: bool,
    fillets: bool,
    rail_buttons: bool,
    launch_lugs: bool,
    step: bool,
    rocket_step: bool,
    rocket_only: bool,
    stl: bool,
    verify: bool,
    wbpj: bool,
    wbpz: bool,
    run_cfd: bool,
    sweep_videos: bool,
    mesh_convergence: bool,
    mesh_conv_tol: float,
    mesh_conv_levels: int,
    mesh_conv_factor: float,
    cores: int,
    iterations: int,
) -> None:
    """Convert an .ork file into STEP geometry, ANSYS scripts, and Workbench project."""
    _require_positive("--mach", mach)
    _require_finite("--alt", altitude_m)
    _require_finite("--aoa", aoa_deg)
    _require_positive("--yplus", target_yplus)
    _require_positive("--blunt-mm", blunt_mm, minimum=0.0, inclusive=True)
    _require_positive("--cores", float(cores), minimum=1.0, inclusive=True)
    _require_positive("--iters", float(iterations), minimum=1.0, inclusive=True)
    _require_positive("--mesh-conv-tol", mesh_conv_tol)
    _require_positive("--mesh-conv-levels", float(mesh_conv_levels), minimum=1.0, inclusive=True)
    _require_positive("--mesh-conv-factor", mesh_conv_factor, minimum=1.0, inclusive=False)

    rocket = parse_ork_file(ork_file).select_stages(stage)
    suffix = "rocket" if rocket_only else "cfd"
    target_dir = out_dir or (ork_file.parent / f"{sanitize_stem(rocket.name)}_{suffix}")

    use_cfd_step = False if rocket_only else step
    use_rocket_step = True if rocket_only else rocket_step

    cfg = PipelineConfig(
        cad=CadConfig(
            tip_blunt_radius_m=max(0.0, blunt_mm / 1000.0),
            apply_fin_fillets=fillets,
            include_rail_buttons=rail_buttons,
            include_launch_lugs=launch_lugs,
        ),
        domain=DomainConfig(
            mode=DomainMode(mode),
            shape=EnclosureShape(shape),
            boi=BoiConfig(enabled=boi),
        ),
        flight=FlightCondition(
            mach=mach,
            altitude_m=altitude_m,
            aoa_deg=aoa_deg,
            target_yplus=target_yplus,
            regime_override=FlowRegime(regime),
            mesh_preset=MeshPreset(preset),
            cores=cores,
            iterations=iterations,
        ),
        deliverables=DeliverableConfig(
            export_step=use_cfd_step,
            export_rocket_step=use_rocket_step,
            export_stl=stl,
            export_verification=verify,
            generate_scripts=use_cfd_step,
            build_wbpj=(wbpj and use_cfd_step),
            archive_wbpz=(wbpz and use_cfd_step),
            auto_run_cfd=(run_cfd and use_cfd_step),
            generate_sweep_videos=(sweep_videos and run_cfd and use_cfd_step),
        ),
        mesh_convergence=MeshConvergenceConfig(
            enabled=mesh_convergence,
            cd_rel_tol=max(0.01, mesh_conv_tol) / 100.0,
            max_levels=mesh_conv_levels,
            refinement_factor=mesh_conv_factor,
        ),
        stage_selection=stage,
    )

    res = run_pipeline(
        ork_path=ork_file,
        output_dir=target_dir,
        config=cfg,
        progress_callback=lambda msg, frac: console.print(f"[cyan][{int(frac*100):3d}%][/] {msg}"),
    )
    pkg_label = "Rocket-only CAD export" if rocket_only else "CFD package"
    console.print(f"\n[bold green]Done![/] {pkg_label} saved to: {res.output_dir}")
    if res.step_path:
        console.print(f"  STEP:      {res.step_path.name}")
    if res.rocket_step_path:
        console.print(f"  Rocket:    {res.rocket_step_path.name} (rocket-only, no enclosure)")
    if res.stl_path:
        console.print(f"  STL:       {res.stl_path.name}")
    if res.viewer_html_path:
        console.print(f"  Viewer:    {res.viewer_html_path.name}")
    if res.views_png_path:
        console.print(f"  Views:     {res.views_png_path.name}")
    if res.verification_report:
        vr = res.verification_report
        n_pass = sum(1 for c in vr.checks if c.status == "PASS")
        console.print(f"  Verify:    {vr.overall_status} ({n_pass}/{len(vr.checks)} checks PASS)")
    if res.wbpj_path:
        console.print(f"  Workbench: {res.wbpj_path.name}")
    if res.wbpz_path:
        console.print(f"  Archive:   {res.wbpz_path.name}")
    if res.cfd_result is not None and res.cfd_result.runs:
        cfd_table = Table(title="ANSYS Fluent CFD Drag Results")
        cfd_table.add_column("Mach", justify="right", style="cyan")
        cfd_table.add_column("Total Cd", justify="right", style="bold green")
        cfd_table.add_column("Total Drag (N)", justify="right")
        cfd_table.add_column("Wall y+", justify="right")
        cfd_table.add_column("Zone Cd Breakdown")
        for run in res.cfd_result.runs:
            yp_txt = f"{run.wall_yplus_avg:.2f}" if run.wall_yplus_avg is not None else "-"
            z_txt = ", ".join(
                f"{z.zone.removeprefix('rocket_')}: {z.cd:.4f}" for z in run.zones
            )
            cfd_table.add_row(
                f"{run.mach:.2f}",
                f"{run.total_cd:.4f}",
                f"{run.total_drag_n:.2f}",
                yp_txt,
                z_txt or "-",
            )
        console.print(cfd_table)
    if res.cfd_result is not None and res.cfd_result.mesh_convergence is not None:
        mc = res.cfd_result.mesh_convergence
        mc_table = Table(title="Mesh Convergence Study (Grid Independence)")
        mc_table.add_column("Level", justify="right", style="cyan")
        mc_table.add_column("Scale", justify="right")
        mc_table.add_column("Surf Max (mm)", justify="right")
        mc_table.add_column("Cells", justify="right")
        mc_table.add_column("Wall y+", justify="right")
        mc_table.add_column("Total Cd", justify="right", style="bold")
        mc_table.add_column("ΔCd %", justify="right")
        mc_table.add_column("Status")
        for lv in mc.levels:
            cells_s = f"{lv.mesh_cells:,}" if lv.mesh_cells is not None else "-"
            yp_s = f"{lv.wall_yplus_avg:.2f}" if lv.wall_yplus_avg is not None else "-"
            chg_s = f"{lv.rel_cd_change * 100.0:.2f}%" if lv.rel_cd_change is not None else "-"
            tags: list[str] = []
            if lv.level == mc.optimal_level:
                tags.append("Optimal")
            if lv.level == mc.finest_level:
                tags.append("Converged" if mc.converged else "Finest")
            status_s = " / ".join(tags) if tags else ("Baseline" if lv.level == 1 else "-")
            mc_table.add_row(
                str(lv.level),
                f"{lv.mesh_scale:.3f}",
                f"{lv.surf_max_m * 1000.0:.2f}",
                cells_s,
                yp_s,
                f"{lv.total_cd:.5f}",
                chg_s,
                status_s,
            )
        console.print(mc_table)
        gci_s = f" | GCI_fine = {mc.gci_fine_pct:.2f}%" if mc.gci_fine_pct is not None else ""
        rich_s = (
            f" | Richardson Cd = {mc.richardson_cd:.5f}" if mc.richardson_cd is not None else ""
        )
        status_txt = "CONVERGED" if mc.converged else mc.stop_reason
        console.print(
            f"  [bold green]Grid Independence:[/] {status_txt} "
            f"(Optimal L{mc.optimal_level}, Finest L{mc.finest_level}{gci_s}{rich_s})"
        )
        if mc.plot_png is not None:
            console.print(f"  Conv. Plot: {mc.plot_png.name}")
    elif mesh_convergence and use_cfd_step and res.cfd_result is None:
        console.print(
            "  [cyan]Mesh Study:[/] MESH_CONV_ENABLED = True written to run_fluent.py "
            "(pass --run-cfd to run automatically)."
        )
    for w in res.warnings:
        console.print(f"  [yellow]WARN:[/] {w}")

    if not res.script_paths and res.step_path is None:
        if res.geometry_report and res.geometry_report.named_selections:
            zones_str = ", ".join(sorted(res.geometry_report.named_selections))
            console.print(f"  Parts:     {zones_str}")
        return

    sym_mult = _symmetry_multiplier(rocket, DomainMode(mode))
    summary = build_ansys_next_steps_summary(
        stem=res.step_path.stem.removesuffix("_cfd")
        if res.step_path
        else sanitize_stem(rocket.name),
        domain_mode=DomainMode(mode),
        sym_multiplier=sym_mult,
        mach=mach,
        aoa_deg=aoa_deg,
        target_yplus=target_yplus,
        wbpj_filename=res.wbpj_path.name if res.wbpj_path else None,
    )
    console.print()
    console.print(
        Panel(
            f"{summary}\n\nFull step-by-step guide: README_RUN.md",
            title="Next Steps — View Results in ANSYS",
            border_style="cyan",
        )
    )


@main.command("calc-bl")
@click.argument("ork_file", type=click.Path(exists=True, path_type=Path))
@click.option("--stage", default="all", help="Stage selection: all, stage_1, stage_2, or name.")
@click.option("--mach", type=float, default=0.8)
@click.option("--alt", "altitude_m", type=float, default=500.0)
@click.option("--yplus", "target_yplus", type=float, default=1.0)
def calc_bl(
    ork_file: Path,
    stage: str,
    mach: float,
    altitude_m: float,
    target_yplus: float,
) -> None:
    """Calculate ISA conditions, Reynolds number, and y+ boundary-layer sizing."""
    rocket = parse_ork_file(ork_file).select_stages(stage)
    fc = FlightCondition(mach=mach, altitude_m=altitude_m, target_yplus=target_yplus)
    bl = compute_boundary_layer(rocket, fc)
    rec = recommend_solver(rocket, fc)

    console.print(f"[bold]{rocket.name}[/] | Mach {mach} @ {altitude_m} m ({rec.regime.value})")
    console.print(f"  V_inf = {bl.velocity_m_s:.2f} m/s | Re_L = {bl.reynolds_length:.3e}")
    console.print(
        f"  Target y+ = {bl.target_yplus} -> First layer Δy1 = {bl.first_layer_thickness_m:.3e} m "
        f"({bl.prism_layers} layers, growth {bl.prism_growth_rate})"
    )
    console.print(
        f"  Solver: {rec.solver_type} | {rec.fluid_model} | {rec.turbulence_model} | "
        f"Est. cells ~{bl.estimated_cell_count:,}"
    )


@main.command()
@click.argument("input_file", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "out_dir", type=click.Path(path_type=Path), default=None)
@click.option(
    "--mode",
    type=click.Choice([m.value for m in DomainMode]),
    default=DomainMode.FLUID_DOMAIN.value,
)
@click.option(
    "--shape",
    type=click.Choice([s.value for s in EnclosureShape]),
    default=EnclosureShape.BULLET.value,
)
@click.option("--stage", default="all", help="Stage selection: all, stage_1, stage_2, or name.")
@click.option("--open/--no-open", "open_browser", default=False, help="Open 3D HTML viewer.")
def verify(
    input_file: Path,
    out_dir: Path | None,
    mode: str,
    shape: str,
    stage: str,
    open_browser: bool,
) -> None:
    """Verify an .ork or .step CAD model and generate 3D HTML viewer & 4-view PNG."""
    suffix = input_file.suffix.lower()
    if suffix in {".step", ".stp"}:
        stem = sanitize_stem(input_file.stem)
        target_dir = out_dir or (input_file.parent / f"{stem}_verify")
        target_dir.mkdir(parents=True, exist_ok=True)
        console.print(f"[cyan]Loading STEP geometry:[/] {input_file}")
        domain_out = load_step_for_verification(input_file)
        zone_meshes = tessellate_domain_zones(domain_out, relative=True, include_bois=True)
        vr = verify_cad_model(
            domain_out=domain_out,
            zone_meshes=zone_meshes,
            step_path=input_file,
        )
        viewer_html = export_cad_viewer_html(
            zone_meshes=zone_meshes,
            verification_report=vr,
            html_path=target_dir / f"{stem}_cad_viewer.html",
            model_name=stem,
            domain_out=domain_out,
        )
        views_png = export_cad_views_png(
            zone_meshes=zone_meshes,
            verification_report=vr,
            png_path=target_dir / f"{stem}_cad_views.png",
            model_name=stem,
            domain_out=domain_out,
        )
        json_p, md_p = write_verification_reports(
            report=vr,
            json_path=target_dir / f"{stem}_verification.json",
            md_path=target_dir / f"{stem}_verification.md",
            model_name=stem,
            step_path=input_file,
            viewer_html_path=viewer_html,
            views_png_path=views_png,
        )
    else:
        rocket = parse_ork_file(input_file).select_stages(stage)
        target_dir = out_dir or (input_file.parent / f"{sanitize_stem(rocket.name)}_verify")
        cfg = PipelineConfig(
            domain=DomainConfig(mode=DomainMode(mode), shape=EnclosureShape(shape)),
            deliverables=DeliverableConfig(
                export_step=True,
                export_rocket_step=False,
                export_stl=False,
                export_verification=True,
                generate_scripts=False,
                build_wbpj=False,
            ),
            stage_selection=stage,
        )
        res = run_pipeline(
            ork_path=input_file,
            output_dir=target_dir,
            config=cfg,
            progress_callback=lambda m, f: console.print(f"[cyan][{int(f*100):3d}%][/] {m}"),
        )
        assert res.verification_report is not None
        vr = res.verification_report
        viewer_html = res.viewer_html_path
        views_png = res.views_png_path
        json_p = res.verification_json_path
        md_p = res.verification_md_path

    table = Table(title=f"CAD Verification Scorecard ({vr.overall_status})")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Measured")
    table.add_column("Expected")
    for chk in vr.checks:
        col = "green" if chk.status == "PASS" else ("yellow" if chk.status == "WARN" else "red")
        table.add_row(chk.name, f"[{col}]{chk.status}[/]", chk.measured, chk.expected)
    console.print(table)
    console.print(f"  Output Dir: {target_dir}")
    if viewer_html:
        console.print(f"  3D Viewer:  {viewer_html.name}")
    if views_png:
        console.print(f"  4-View PNG: {views_png.name}")
    if json_p and md_p:
        console.print(f"  Reports:    {json_p.name}, {md_p.name}")

    if open_browser and viewer_html is not None and viewer_html.exists():
        webbrowser.open(viewer_html.resolve().as_uri())


@main.command("optimize-fins")
@click.argument("ork_file", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "out_dir", type=click.Path(path_type=Path), default=None)
@click.option(
    "--max-sims",
    type=int,
    default=10,
    show_default=True,
    help="Maximum ANSYS Fluent simulation budget.",
)
@click.option(
    "--target-fin-stage",
    default="booster",
    show_default=True,
    help="Stage whose fins are optimized ('booster', 'sustainer', stage_N, or name).",
)
@click.option(
    "--stage",
    default="all",
    show_default=True,
    help="Simulated flight vehicle stack ('all', 'stage_1', 'stage_2', etc.).",
)
@click.option("--mach", type=float, default=0.80, show_default=True)
@click.option("--alt", "altitude_m", type=float, default=500.0, show_default=True)
@click.option("--aoa", "aoa_deg", type=float, default=0.0, show_default=True)
@click.option(
    "--min-sm",
    type=float,
    default=2.0,
    show_default=True,
    help="Minimum Barrowman static stability margin (calibers).",
)
@click.option(
    "--min-flutter-fos",
    "--min-flutter-sf",
    "min_flutter_fos",
    type=float,
    default=2.0,
    show_default=True,
    help=(
        "Minimum updated NACA TN 4197 / Bennett (PoF #615) fin flutter factor of safety "
        "V_f / V_flight using Y = 24*eps*k*P_o/pi (0 to disable)."
    ),
)
@click.option(
    "--shear-modulus-gpa",
    type=float,
    default=15.0,
    show_default=True,
    help="Effective fin shear modulus G_E in GPa for updated fin flutter calculation.",
)
@click.option(
    "--flutter-epsilon-mode",
    type=click.Choice(list(FLUTTER_EPSILON_MODES), case_sensitive=False),
    default="swept_centroid",
    show_default=True,
    help=(
        "Fin centroid offset mode for Y = 24*eps*k*P_o/pi: "
        "'swept_centroid' uses eps = C_x/c_r - 0.25 (Bennett PoF #615/#617); "
        "'symmetric' fixes eps = 0.25 (Y = 270.92 kPa)."
    ),
)
@click.option(
    "--max-taper-ratio",
    type=float,
    default=1.0,
    show_default=True,
    help="Maximum allowed tip-to-root chord taper ratio c_t / c_r (in (0, 1]).",
)
@click.option(
    "--max-overhang-mm",
    type=float,
    default=None,
    help="Optional upper bound on aft tip overhang m + c_t - c_r (mm).",
)
@click.option(
    "--cg-m",
    type=float,
    default=None,
    help="Optional fixed vehicle CG from nose tip (m); estimated from .ork XML if omitted.",
)
@click.option(
    "--params",
    default=",".join(ACTIVE_CONTINUOUS_PARAMS),
    show_default=True,
    help=(
        "Comma-separated OpenRocket fin parameters to optimize "
        "(can be empty if --cross-sections is set)."
    ),
)
@click.option(
    "--lock-params",
    default="",
    show_default=True,
    help="Comma-separated fin parameters to keep locked/fixed (excluded from --params).",
)
@click.option(
    "--min-root-mm",
    type=float,
    default=None,
    help="Optional lower bound on optimized fin root chord (mm, >= 21).",
)
@click.option(
    "--max-root-mm",
    type=float,
    default=None,
    help="Optional upper bound on optimized fin root chord (mm, <= 2500).",
)
@click.option(
    "--min-tip-mm",
    type=float,
    default=None,
    help="Optional lower bound on optimized fin tip chord (mm, >= 15).",
)
@click.option(
    "--max-tip-mm",
    type=float,
    default=None,
    help="Optional upper bound on optimized fin tip chord (mm, <= 2500).",
)
@click.option(
    "--min-span-mm",
    type=float,
    default=None,
    help="Optional lower bound on optimized fin span/height (mm, >= 21).",
)
@click.option(
    "--max-span-mm",
    type=float,
    default=None,
    help="Optional upper bound on optimized fin span/height (mm, <= 2000).",
)
@click.option(
    "--min-sweep-deg",
    type=float,
    default=None,
    help="Optional lower bound on optimized LE sweep angle (deg, >= -15).",
)
@click.option(
    "--max-sweep-deg",
    type=float,
    default=None,
    help="Optional upper bound on optimized LE sweep angle (deg, <= 75).",
)
@click.option(
    "--min-thickness-mm",
    type=float,
    default=None,
    help="Optional lower bound on optimized fin thickness (mm, >= 0.5).",
)
@click.option(
    "--max-thickness-mm",
    type=float,
    default=None,
    help="Optional upper bound on optimized fin thickness (mm, <= 50).",
)
@click.option(
    "--analytic-preopt/--no-analytic-preopt",
    default=True,
    show_default=True,
    help="Run pre-CFD OpenRocket / analytical multi-variable search to seed Sim 2.",
)
@click.option(
    "--openrocket-preopt/--no-openrocket-preopt",
    default=True,
    show_default=True,
    help="Use local headless OpenRocket engine during pre-search when available (else Python).",
)
@click.option(
    "--cross-sections",
    default="",
    show_default=True,
    help=(
        "Optional comma-separated cross-sections to screen before geometry optimization "
        "(empty keeps .ork cross-section fixed)."
    ),
)
@click.option(
    "--verify-profiles",
    default="",
    show_default=True,
    help=(
        "Optional comma-separated cross-sections (e.g. double_wedge,airfoil) to run at "
        "verification resolution on the winning planform."
    ),
)
@click.option(
    "--mode",
    default="auto",
    show_default=True,
    help="Domain mode ('auto' picks minimal symmetry sector when valid, or explicit DomainMode).",
)
@click.option(
    "--shape",
    type=click.Choice([s.value for s in EnclosureShape]),
    default=EnclosureShape.BULLET.value,
    show_default=True,
)
@click.option(
    "--preset",
    type=click.Choice([p.value for p in MeshPreset]),
    default=MeshPreset.COARSE.value,
    show_default=True,
)
@click.option("--yplus", "target_yplus", type=float, default=30.0, show_default=True)
@click.option(
    "--mesh-conv-baseline/--no-mesh-conv-baseline",
    default=True,
    show_default=True,
    help="Run initial mesh convergence on baseline and lock optimal mesh for subsequent sims.",
)
@click.option(
    "--mesh-conv-tol",
    type=float,
    default=1.0,
    show_default=True,
    help="Mesh convergence tolerance (% |ΔCd|/Cd) for baseline convergence study.",
)
@click.option(
    "--mesh-conv-from",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Existing mesh_convergence.json (or folder) whose optimal mesh is locked for all sims.",
)
@click.option(
    "--verify-final/--no-verify-final",
    default=True,
    show_default=True,
    help="Reserve last simulation for higher-fidelity verification of best candidate.",
)
@click.option("--blunt-mm", type=float, default=0.4, show_default=True)
@click.option("--cores", type=int, default=default_fluent_cores, show_default=True)
@click.option(
    "--iters", "iterations", type=int, default=DEFAULT_SOLVER_ITERATIONS, show_default=True
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Use fast analytical drag proxy instead of ANSYS Fluent (exports valid .ork & STEP).",
)
@click.option(
    "--analytic-only-cfd/--no-analytic-only-cfd",
    "analytic_only_cfd",
    default=False,
    show_default=True,
    help="Run ONLY the fast analytic/OpenRocket proxy, apply best fin, and run 1 CFD solve.",
)
@click.option(
    "--no-cad",
    is_flag=True,
    default=False,
    help="Skip final OCCT CAD/STEP export of the winning geometry.",
)
@click.option("--resume/--no-resume", default=True, show_default=True)
def optimize_fins(
    ork_file: Path,
    out_dir: Path | None,
    max_sims: int,
    target_fin_stage: str,
    stage: str,
    mach: float,
    altitude_m: float,
    aoa_deg: float,
    min_sm: float,
    min_flutter_fos: float,
    shear_modulus_gpa: float,
    flutter_epsilon_mode: str,
    max_taper_ratio: float,
    max_overhang_mm: float | None,
    cg_m: float | None,
    params: str,
    lock_params: str,
    min_root_mm: float | None,
    max_root_mm: float | None,
    min_tip_mm: float | None,
    max_tip_mm: float | None,
    min_span_mm: float | None,
    max_span_mm: float | None,
    min_sweep_deg: float | None,
    max_sweep_deg: float | None,
    min_thickness_mm: float | None,
    max_thickness_mm: float | None,
    analytic_preopt: bool,
    openrocket_preopt: bool,
    cross_sections: str,
    verify_profiles: str,
    mode: str,
    shape: str,
    preset: str,
    target_yplus: float,
    mesh_conv_baseline: bool,
    mesh_conv_tol: float,
    mesh_conv_from: Path | None,
    verify_final: bool,
    blunt_mm: float,
    cores: int,
    iterations: int,
    dry_run: bool,
    analytic_only_cfd: bool,
    no_cad: bool,
    resume: bool,
) -> None:
    """Optimize OpenRocket fin shape to minimize Cd within <= max-sims ANSYS runs."""
    _require_positive("--max-sims", float(max_sims), minimum=3.0, inclusive=True)
    _require_positive("--mach", mach)
    _require_finite("--alt", altitude_m)
    _require_finite("--aoa", aoa_deg)
    _require_positive("--min-sm", min_sm)
    _require_positive("--min-flutter-fos", min_flutter_fos, minimum=0.0, inclusive=True)
    _require_positive("--shear-modulus-gpa", shear_modulus_gpa)
    _require_finite("--max-taper-ratio", max_taper_ratio)
    if max_taper_ratio <= 0.0 or max_taper_ratio > 1.0:
        raise click.BadParameter(
            f"must be in (0, 1] (got {max_taper_ratio}).",
            param_hint="--max-taper-ratio",
        )
    if max_overhang_mm is not None:
        _require_finite("--max-overhang-mm", max_overhang_mm)
    _require_positive("--yplus", target_yplus)
    _require_positive("--mesh-conv-tol", mesh_conv_tol)
    _require_positive("--blunt-mm", blunt_mm, minimum=0.0, inclusive=True)
    _require_positive("--cores", float(cores), minimum=1.0, inclusive=True)
    _require_positive("--iters", float(iterations), minimum=1.0, inclusive=True)
    if cg_m is not None:
        _require_positive("--cg-m", cg_m, minimum=0.0, inclusive=True)

    for min_val, max_val, min_flag, max_flag, lo_lim, hi_lim in (
        (min_root_mm, max_root_mm, "--min-root-mm", "--max-root-mm", 21.0, 2500.0),
        (min_tip_mm, max_tip_mm, "--min-tip-mm", "--max-tip-mm", 15.0, 2500.0),
        (min_span_mm, max_span_mm, "--min-span-mm", "--max-span-mm", 21.0, 2000.0),
        (min_sweep_deg, max_sweep_deg, "--min-sweep-deg", "--max-sweep-deg", -15.0, 75.0),
        (min_thickness_mm, max_thickness_mm, "--min-thickness-mm", "--max-thickness-mm", 0.5, 50.0),
    ):
        for flag, val in ((min_flag, min_val), (max_flag, max_val)):
            if val is not None:
                _require_finite(flag, val)
                if val < lo_lim or val > hi_lim:
                    raise click.BadParameter(
                        f"must be between {lo_lim:g} and {hi_lim:g} (got {val}).",
                        param_hint=flag,
                    )
        if min_val is not None and max_val is not None and max_val <= min_val:
            raise click.BadParameter(
                f"{max_flag} must be greater than {min_flag}.",
                param_hint=max_flag,
            )

    rocket = parse_ork_file(ork_file).select_stages(stage)
    target_dir = out_dir or (ork_file.parent / f"{sanitize_stem(rocket.name)}_fin_opt")
    raw_active = [p.strip() for p in params.split(",") if p.strip()]
    raw_locked = [p.strip() for p in lock_params.split(",") if p.strip()]
    for opt_name, tokens in (("--params", raw_active), ("--lock-params", raw_locked)):
        invalid = [tok for tok in tokens if tok not in ACTIVE_CONTINUOUS_PARAMS]
        if invalid:
            raise click.BadParameter(
                f"Unsupported fin parameter(s): {', '.join(invalid)}. "
                f"Allowed: {', '.join(ACTIVE_CONTINUOUS_PARAMS)}.",
                param_hint=opt_name,
            )
    locked_set = set(raw_locked)
    active_params = tuple(dict.fromkeys(p for p in raw_active if p not in locked_set))
    cs_list = tuple(
        dict.fromkeys(
            FinCrossSection.from_str(c.strip()) for c in cross_sections.split(",") if c.strip()
        )
    )
    verify_cs_list = tuple(
        dict.fromkeys(
            FinCrossSection.from_str(c.strip()) for c in verify_profiles.split(",") if c.strip()
        )
    )
    if not active_params and not cs_list:
        raise click.BadParameter(
            "At least one parameter must remain active in --params or --cross-sections.",
            param_hint="--params / --lock-params",
        )

    cfg = FinOptimizationConfig(
        max_sims=max_sims,
        stage_selection=stage,
        target_fin_stage=target_fin_stage,
        active_params=active_params,
        screen_cross_sections=cs_list,
        verify_cross_sections=verify_cs_list,
        mach=mach,
        altitude_m=altitude_m,
        aoa_deg=aoa_deg,
        min_static_margin_cal=min_sm,
        fin_shear_modulus_pa=shear_modulus_gpa * 1e9,
        min_flutter_sf=min_flutter_fos,
        flutter_epsilon_mode=flutter_epsilon_mode.lower(),
        max_taper_ratio=max_taper_ratio,
        max_aft_overhang_m=(max_overhang_mm / 1000.0 if max_overhang_mm is not None else None),
        min_root_chord_m=(min_root_mm / 1000.0 if min_root_mm is not None else None),
        max_root_chord_m=(max_root_mm / 1000.0 if max_root_mm is not None else None),
        min_tip_chord_m=(min_tip_mm / 1000.0 if min_tip_mm is not None else None),
        max_tip_chord_m=(max_tip_mm / 1000.0 if max_tip_mm is not None else None),
        min_span_m=(min_span_mm / 1000.0 if min_span_mm is not None else None),
        max_span_m=(max_span_mm / 1000.0 if max_span_mm is not None else None),
        min_sweep_angle_deg=min_sweep_deg,
        max_sweep_angle_deg=max_sweep_deg,
        min_thickness_m=(min_thickness_mm / 1000.0 if min_thickness_mm is not None else None),
        max_thickness_m=(max_thickness_mm / 1000.0 if max_thickness_mm is not None else None),
        use_analytic_preopt=analytic_preopt,
        use_openrocket_sim=openrocket_preopt,
        analytic_only_then_cfd=analytic_only_cfd,
        cg_x_m=cg_m,
        domain_mode=mode,
        enclosure_shape=EnclosureShape(shape),
        mesh_preset=MeshPreset(preset),
        target_yplus=target_yplus,
        mesh_convergence_baseline=mesh_conv_baseline,
        mesh_conv_tol=max(0.05, mesh_conv_tol) / 100.0,
        mesh_convergence_source=mesh_conv_from,
        verify_final=verify_final,
        blunt_radius_m=max(0.0, blunt_mm / 1000.0),
        cores=cores,
        iterations=iterations,
        dry_run=dry_run,
        export_best_cad=not no_cad,
        resume=resume,
    )
    eps_desc = (
        "swept_centroid (eps = C_x/c_r - 0.25)"
        if cfg.flutter_epsilon_mode == "swept_centroid"
        else "symmetric (eps = 0.25, Y = 270.92 kPa)"
    )
    console.print(
        f"[bold cyan]Fin Flutter Model (Updated NACA TN 4197 / Bennett PoF #615):[/] "
        f"{FLUTTER_FORMULA_DISPLAY}\n"
        f"  [dim]Active mode: {eps_desc} | G_E = {shear_modulus_gpa:g} GPa | "
        f"Min FOS = {min_flutter_fos:g}[/]"
    )
    res = run_fin_optimization(
        ork_path=ork_file,
        output_dir=target_dir,
        config=cfg,
        progress_callback=lambda msg, frac: console.print(f"[cyan][{int(frac*100):3d}%][/] {msg}"),
    )

    thick_mode = "Thickness Optimized" if "thickness" in active_params else "Thickness Locked"
    table = Table(
        title=(
            f"Fin Optimization Results: {rocket.name} "
            f"(Target Stage: {res.target_stage_name}, {thick_mode})"
        )
    )
    table.add_column("Sim", justify="right", style="cyan")
    table.add_column("Phase")
    table.add_column("Section")
    table.add_column("Root (mm)", justify="right")
    table.add_column("Tip (mm)", justify="right")
    table.add_column("Span (mm)", justify="right")
    table.add_column("Sweep (°)", justify="right")
    table.add_column("Thick (mm)", justify="right")
    table.add_column("SM (cal)", justify="right")
    table.add_column("Flutter FOS", justify="right")
    table.add_column("Cd Total", justify="right", style="bold")
    table.add_column("ΔCd %", justify="right")

    base_cd = res.baseline_eval.cd_total
    for ev in res.evaluations:
        c = ev.candidate
        delta_pct = ((ev.cd_total - base_cd) / max(base_cd, 1e-9)) * 100.0
        is_best = ev.sim_index == res.best_eval.sim_index
        cd_str = f"[green]{ev.cd_total:.5f}[/]" if is_best else f"{ev.cd_total:.5f}"
        fos_str = (
            f"{ev.stability.flutter_fos:.2f}" if ev.stability.flutter_fos is not None else "—"
        )
        table.add_row(
            str(ev.sim_index),
            ev.phase,
            c.cross_section.value,
            f"{c.root_chord*1000:.1f}",
            f"{c.tip_chord*1000:.1f}",
            f"{c.span*1000:.1f}",
            f"{c.sweep_angle_deg:.1f}",
            f"{c.thickness*1000:.2f}",
            f"{ev.stability.static_margin_cal:.2f}",
            fos_str,
            cd_str,
            f"{delta_pct:+.2f}%",
        )
    console.print(table)
    console.print(
        f"[bold green]Best Cd:[/] {res.best_eval.cd_total:.6f} "
        f"(Whole-Stage/Rocket, {res.delta_cd:+.6f}, {res.delta_cd_pct:+.2f}% vs baseline)"
    )
    if res.best_eval.cd_fins is not None:
        air_cd = res.best_eval.cd_total - res.best_eval.cd_fins
        console.print(
            f"  Component Split: Airframe Cd = {air_cd:.5f} | Fins Cd = {res.best_eval.cd_fins:.5f}"
        )
    if mach > 1.0:
        mc_diag = compute_mach_cone_diagnostics(mach, res.best_eval.candidate.sweep_angle_deg)
        le_tag = "subsonic LE" if mc_diag.is_subsonic_leading_edge else "supersonic LE"
        console.print(
            f"  Mach-Cone Check: Lambda_Mach={mc_diag.mach_cone_sweep_deg:.2f} deg, "
            f"LE={mc_diag.sweep_angle_deg:.2f} deg -> M_n={mc_diag.normal_mach:.3f} ({le_tag})"
        )
    if res.coupled_full_stack_sm_cal is not None:
        sm_style = "bold yellow" if res.coupled_full_stack_sm_cal < min_sm else "dim"
        console.print(
            f"  [{sm_style}]Full-Stack SM:[/]   {res.coupled_full_stack_sm_cal:.3f} cal "
            f"(all stages coupled; target >= {min_sm:.2f} cal)"
        )
    ge_rows = compute_flutter_thickness_sensitivity(
        res.best_eval.candidate,
        mach=mach,
        altitude_m=altitude_m,
        target_fos=(min_flutter_fos if min_flutter_fos > 0.0 else 2.0),
        epsilon_mode=cfg.flutter_epsilon_mode,
    )
    ge_summary = ", ".join(
        f"{r.shear_modulus_gpa:g} GPa->{r.required_thickness_mm:.2f} mm" for r in ge_rows
    )
    console.print(f"  G_E Sizing:     {ge_summary}")
    if res.locked_mesh is not None:
        lm = res.locked_mesh
        console.print(
            f"  Locked Mesh:    preset={lm.mesh_preset.value}, scale={lm.mesh_scale:.4f}, "
            f"y+={lm.target_yplus:.2f}, L{lm.optimal_level}/{lm.finest_level}"
        )
    if res.analytic_preopt is not None:
        ap = res.analytic_preopt
        console.print(
            f"  Pre-Opt:        engine={ap.engine}, evals={ap.evaluations}, "
            f"Cd {ap.baseline_cd:.5f} -> {ap.best_cd:.5f} ({ap.elapsed_sec:.2f}s)"
        )
    console.print(f"  Optimized .ork: {res.optimized_ork_path}")
    console.print(f"  Summary CSV:    {res.summary_csv_path}")
    if res.cd_plot_path is not None:
        console.print(f"  Cd Plot PNG:    {res.cd_plot_path}")
    if res.cfd_images_dir is not None and any(res.cfd_images_dir.glob("*.png")):
        console.print(f"  CFD Images:     {res.cfd_images_dir}")
    console.print(f"  Report MD:      {res.report_md_path}")
    if res.best_step_path is not None:
        console.print(f"  Best CFD STEP:  {res.best_step_path}")


@main.group()
def work() -> None:
    """Inspect, open, run, and register custom .work project files."""


@work.command("open")
@click.argument("work_file", type=click.Path(exists=True, path_type=Path))
def work_open(work_file: Path) -> None:
    """Open a .work project file in the ork2cfd desktop GUI."""
    from .gui.app import launch_gui

    launch_gui(initial_work=work_file)


@work.command("inspect")
@click.argument("work_file", type=click.Path(exists=True, path_type=Path))
def work_inspect(work_file: Path) -> None:
    """Display saved rocket, flight, CAD, and optimization details from a .work file."""
    proj = load_work_file(work_file)
    cfg = proj.pipeline_config

    table = Table(title=f"ork2cfd Project (.work): {proj.project_name}")
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value")

    table.add_row("Work File", str(proj.source_path or work_file))
    ver_str = f"v{proj.schema_version} (ork2cfd {proj.app_version or '?'})"
    table.add_row("Schema / App Version", ver_str)
    table.add_row("Saved At (UTC)", proj.saved_at or "-")
    table.add_row("OpenRocket (.ork)", str(proj.ork_file) if proj.ork_file else "(none)")
    table.add_row("Output Directory", str(proj.output_dir) if proj.output_dir else "(auto)")
    table.add_row("Stage Selection", cfg.stage_selection)
    table.add_row(
        "Flight Point",
        f"Mach {cfg.flight.mach:.3f} | Alt {cfg.flight.altitude_m:.1f} m | "
        f"AoA {cfg.flight.aoa_deg:.2f}° | y+ {cfg.flight.target_yplus:.2f}",
    )
    table.add_row(
        "Solver & Mesh",
        f"Regime={cfg.flight.regime_override.value} | Preset={cfg.flight.mesh_preset.value} | "
        f"Cores={cfg.flight.cores} | Iters={cfg.flight.iterations}",
    )
    table.add_row(
        "Domain & CAD",
        f"Mode={cfg.domain.mode.value} | Shape={cfg.domain.shape.value} | "
        f"BOI={cfg.domain.boi.enabled} | Blunt={cfg.cad.tip_blunt_radius_m*1000:.2f} mm",
    )
    table.add_row(
        "Deliverables",
        f"STEP={cfg.deliverables.export_step}, RocketSTEP={cfg.deliverables.export_rocket_step}, "
        f"STL={cfg.deliverables.export_stl}, Verify={cfg.deliverables.export_verification}, "
        f"Scripts={cfg.deliverables.generate_scripts}, WBPJ={cfg.deliverables.build_wbpj}, "
        f"AutoCFD={cfg.deliverables.auto_run_cfd}",
    )
    table.add_row(
        "Mesh Convergence",
        f"Enabled={cfg.mesh_convergence.enabled} "
        f"(tol={cfg.mesh_convergence.cd_rel_tol*100:.2f}%, "
        f"levels={cfg.mesh_convergence.max_levels})",
    )
    table.add_row(
        "Fin Optimization",
        f"Target={proj.fin_optimization.target_stage_key} | "
        f"MaxSims={proj.fin_optimization.max_sims} | "
        f"MinSM={proj.fin_optimization.min_static_margin_cal:.2f} cal",
    )
    if proj.last_run is not None:
        cd_s = f"{proj.last_run.last_cd:.5f}" if proj.last_run.last_cd is not None else "-"
        table.add_row(
            "Last Run",
            f"{proj.last_run.timestamp or '-'} | Cd={cd_s} | {proj.last_run.notes}",
        )
    console.print(table)


@work.command("run")
@click.argument("work_file", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", "out_dir", type=click.Path(path_type=Path), default=None)
@click.option("--run-cfd/--no-run-cfd", default=None, help="Override auto_run_cfd from .work.")
def work_run(work_file: Path, out_dir: Path | None, run_cfd: bool | None) -> None:
    """Execute the ork2cfd pipeline using all settings loaded from a .work project file."""
    from dataclasses import replace

    proj = load_work_file(work_file)
    if proj.ork_file is None or not proj.ork_file.exists():
        raise click.ClickException(
            f"The .ork file referenced by '{work_file.name}' was not found: {proj.ork_file}"
        )

    cfg = proj.pipeline_config
    if run_cfd is not None:
        cfg = replace(cfg, deliverables=replace(cfg.deliverables, auto_run_cfd=run_cfd))

    target_dir = (
        out_dir
        or proj.output_dir
        or (proj.ork_file.parent / f"{sanitize_stem(proj.project_name)}_cfd")
    )
    res = run_pipeline(
        ork_path=proj.ork_file,
        output_dir=target_dir,
        config=cfg,
        progress_callback=lambda msg, frac: console.print(f"[cyan][{int(frac*100):3d}%][/] {msg}"),
    )
    console.print(f"[bold green]Done![/] Output directory: {res.output_dir}")
    if res.work_file_path is not None:
        console.print(f"  Project .work: {res.work_file_path}")
    if res.run_log_path is not None:
        console.print(f"  Run Log:       {res.run_log_path}")


@work.command("register")
def work_register() -> None:
    """Register the custom .work file extension in Windows Explorer (current user)."""
    ok, msg = register_work_extension_windows()
    if ok:
        console.print(f"[green]{msg}[/]")
    else:
        raise click.ClickException(msg)


@work.command("unregister")
def work_unregister() -> None:
    """Remove the custom .work file extension association from Windows Explorer."""
    ok, msg = unregister_work_extension_windows()
    if ok:
        console.print(f"[green]{msg}[/]")
    else:
        raise click.ClickException(msg)


@main.command()
@click.option("--bugs", is_flag=True, default=False, help="Show persistent bug/error log entries.")
@click.option("--tail", type=int, default=40, show_default=True, help="Number of entries to show.")
@click.option("--path", "show_path", is_flag=True, default=False, help="Print log file paths.")
@click.option(
    "--export",
    "export_zip",
    type=click.Path(path_type=Path),
    default=None,
    help="Export a .zip debug bundle containing system info, run log, and bug log.",
)
def logs(bugs: bool, tail: int, show_path: bool, export_zip: Path | None) -> None:
    """Inspect or export ork2cfd inbuilt run logs and persistent bug logs."""
    run_log = get_run_log()

    if export_zip is not None:
        out_zip = run_log.export_debug_bundle(export_zip)
        console.print(f"[bold green]Debug bundle exported:[/] {out_zip}")
        return

    if show_path:
        console.print(f"[bold]Log Directory:[/] {run_log.log_dir}")
        console.print(f"[bold]Session Log:[/]   {run_log.session_log_path}")
        console.print(f"[bold]Bug Log:[/]       {run_log.bug_log_path}")
        return

    if bugs:
        entries = run_log.read_bug_log(limit=max(1, tail))
        if not entries:
            console.print("[green]No bugs/errors recorded in the persistent bug log.[/]")
            return
        console.print(f"[bold red]Persistent Bug Log ({len(entries)} entries):[/]")
        for e in entries:
            console.print(e.format_line(include_traceback=True))
        return

    # Show latest non-empty session log file on disk (or current session)
    log_files = sorted(
        run_log.log_dir.glob("ork2cfd_run_*.log"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    target_log = log_files[0] if log_files else run_log.session_log_path
    console.print(f"[bold cyan]Run Log:[/] {target_log}")
    if target_log.exists():
        lines = target_log.read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in lines[-max(1, tail) :]:
            console.print(ln)
    else:
        console.print("[yellow]No run log entries yet.[/]")


@main.command()
@click.argument("output_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def post(output_dir: Path) -> None:
    """Generate Mach, Static Pressure, Velocity+Streamlines, Residual PNGs & HDF5 force split."""
    import json as _json

    from .ansys.hdf5_forces import extract_directory_force_decomposition
    from .ansys.post_plots import generate_post_images

    outputs = generate_post_images(output_dir)
    console.print(
        f"[bold green]Generated {len(outputs)} post-processing images in {output_dir}:[/]"
    )
    for kind, path in outputs.items():
        console.print(f"  {kind:20s}: {path.name}")

    try:
        decomp = extract_directory_force_decomposition(output_dir)
    except Exception as exc:
        console.print(f"[dim]HDF5 pressure/viscous split skipped: {exc}[/]")
        return

    split_json = output_dir / "hdf5_force_split.json"
    split_json.write_text(_json.dumps(decomp.to_dict(), indent=2), encoding="utf-8")
    err_txt = (
        f" | Reconciliation Err: {decomp.reconciliation_err_pct:.3f}%"
        if decomp.reconciliation_err_pct is not None
        else ""
    )
    ftbl = Table(
        title=(
            f"HDF5 Pressure vs Viscous Drag Decomposition "
            f"(shear_sign={decomp.shear_sign:+.0f}{err_txt})"
        )
    )
    ftbl.add_column("Zone", style="cyan")
    ftbl.add_column("Cd Pressure", justify="right")
    ftbl.add_column("Cd Viscous", justify="right")
    ftbl.add_column("Cd Total", justify="right", style="bold")
    ftbl.add_column("Fp (N)", justify="right")
    ftbl.add_column("Fv (N)", justify="right")
    ftbl.add_column("F Total (N)", justify="right")
    for z in (*decomp.zones, *decomp.stage_fin_splits):
        ftbl.add_row(
            z.zone,
            f"{z.cd_pressure:.5f}",
            f"{z.cd_viscous:.5f}",
            f"{z.cd_total:.5f}",
            f"{z.force_pressure_n:.2f}",
            f"{z.force_viscous_n:.2f}",
            f"{z.force_total_n:.2f}",
        )
    console.print(ftbl)
    console.print(f"  HDF5 Force Split JSON: {split_json.name}")


@main.command("sweep-videos")
@click.argument("output_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--vars",
    "variables",
    default="velocity,pressure,density",
    show_default=True,
    help="Comma-separated sweep variables (velocity, pressure, density, mach).",
)
@click.option("--frames", type=int, default=270, show_default=True, help="Frames per video.")
@click.option("--fps", type=int, default=30, show_default=True, help="Video framerate.")
@click.option("--width", type=int, default=1280, show_default=True, help="Video width (px).")
@click.option("--height", type=int, default=720, show_default=True, help="Video height (px).")
def sweep_videos(
    output_dir: Path,
    variables: str,
    frames: int,
    fps: int,
    width: int,
    height: int,
) -> None:
    """Render 3D axial sweep MP4 videos (Velocity, Pressure, Density) via ANSYS CFD-Post."""
    from .ansys.sweep_video import generate_sweep_videos

    var_tuple = tuple(v.strip().lower() for v in variables.split(",") if v.strip())
    videos = generate_sweep_videos(
        output_dir,
        variables=var_tuple,
        n_frames=frames,
        fps=fps,
        width=width,
        height=height,
        log_callback=lambda msg: console.print(f"[cyan]{msg}[/]"),
    )
    console.print(f"[bold green]Generated {len(videos)} sweep video(s) in {output_dir}:[/]")
    for vname, vpath in videos.items():
        console.print(f"  {vname:12s}: {vpath}")


@main.command("ansys-gradients")
@click.argument("output_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--width", type=int, default=3840, show_default=True, help="Image width (px).")
@click.option("--height", type=int, default=2160, show_default=True, help="Image height (px).")
def ansys_gradients(output_dir: Path, width: int, height: int) -> None:
    """Render 4K ANSYS CFD-Post Pressure Gradient & Velocity Gradient PNGs."""
    from .ansys.ansys_gradients import generate_ansys_gradient_images

    images = generate_ansys_gradient_images(
        output_dir,
        width=width,
        height=height,
        log_callback=lambda msg: console.print(f"[cyan]{msg}[/]"),
    )
    console.print(f"[bold green]Generated {len(images)} ANSYS gradient PNGs in {output_dir}:[/]")
    for kname, kpath in images.items():
        console.print(f"  {kname:26s}: {kpath}")


@main.command("report")
@click.argument("target_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--all-runs/--single-run",
    default=None,
    help="Generate a consolidated multi-run PDF across subdirectories, or single-run PDF.",
)
@click.option(
    "-o",
    "--output",
    "out_pdf",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional destination PDF path.",
)
def report(target_dir: Path, all_runs: bool | None, out_pdf: Path | None) -> None:
    """Generate a single consolidated PDF (or single-run PDF) summarizing achievements & regimes."""
    from .ansys.report_pdf import generate_all_runs_pdf_report, generate_run_pdf_report

    tdir = target_dir.resolve()
    has_direct = (
        (tdir / "cfd_summary.json").exists()
        or (tdir / "optimization_history.json").exists()
    )
    use_all = (not has_direct) if all_runs is None else bool(all_runs)
    if use_all:
        pdf_path = generate_all_runs_pdf_report(tdir, out_pdf=out_pdf)
    else:
        pdf_path = generate_run_pdf_report(tdir, out_pdf=out_pdf)
    console.print(f"[bold green]Generated PDF report:[/] {pdf_path}")
