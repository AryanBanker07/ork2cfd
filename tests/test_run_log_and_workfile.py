"""Unit tests for inbuilt run/bug logging and custom .work project files."""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from ork2cfd.cli import main
from ork2cfd.exceptions import WorkFileError
from ork2cfd.models.cfd import (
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
)
from ork2cfd.pipeline import run_pipeline
from ork2cfd.run_log import (
    BUG_LOG_FILENAME,
    RUN_LOG_FILENAME,
    RunLogManager,
    reset_run_log_for_tests,
)
from ork2cfd.workfile import (
    WORK_FORMAT_ID,
    FinOptProjectSettings,
    LastRunSummary,
    UiProjectSettings,
    WorkProject,
    ensure_work_extension,
    is_work_file,
    load_work_file,
    save_work_file,
)


def test_run_log_records_session_bug_log_and_run_file(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    mgr = RunLogManager(log_dir=log_dir)
    mgr.set_context(ork_file=tmp_path / "demo.ork")

    mgr.info("pipeline", "Started conversion")
    mgr.warning("cad", "Small sliver face detected")

    try:
        raise ValueError("simulated mesh failure")
    except ValueError as exc:
        mgr.log_exception("fluent", "Fluent solve crashed", exc)

    # Check in-memory filtering
    assert len(mgr.get_entries()) == 3
    assert len(mgr.get_entries(level="WARNING")) == 1
    assert len(mgr.get_entries(level="BUGS")) == 1
    assert len(mgr.get_entries(search="simulated mesh")) == 1

    # Check session log on disk
    session_txt = mgr.session_log_path.read_text(encoding="utf-8")
    assert "Started conversion" in session_txt
    assert "ValueError: simulated mesh failure" in session_txt
    assert "Traceback" in session_txt

    # Check persistent bug log JSONL
    bugs = mgr.read_bug_log(limit=10)
    assert len(bugs) == 1
    assert bugs[0].level == "ERROR"
    assert bugs[0].source == "fluent"
    assert "simulated mesh failure" in bugs[0].message
    assert bugs[0].traceback_text and "ValueError" in bugs[0].traceback_text
    assert bugs[0].context.get("ork_file") == str(tmp_path / "demo.ork")

    # Check attach_run_file mirroring
    out_dir = tmp_path / "out_run"
    with mgr.attach_run_file(out_dir) as run_file:
        mgr.info("pipeline", "Mirrored line inside run")
    assert run_file == out_dir / RUN_LOG_FILENAME
    assert "Mirrored line inside run" in run_file.read_text(encoding="utf-8")

    # Check debug bundle export (.zip)
    bundle = mgr.export_debug_bundle(tmp_path / "debug_report", extra_metadata={"case": "unit"})
    assert bundle.suffix == ".zip"
    assert bundle.exists()
    with zipfile.ZipFile(bundle, "r") as zf:
        names = set(zf.namelist())
        assert "debug_info.json" in names
        assert BUG_LOG_FILENAME in names
        assert mgr.session_log_path.name in names
        meta = json.loads(zf.read("debug_info.json").decode("utf-8"))
        assert meta["extra"]["case"] == "unit"


def test_std_logging_bridge_captures_ork2cfd_logger(tmp_path: Path) -> None:
    mgr = reset_run_log_for_tests(log_dir=tmp_path / "logs")
    logger = logging.getLogger("ork2cfd.test_bridge")
    logger.warning("Bridge warning check")
    entries = mgr.get_entries(search="Bridge warning check")
    assert len(entries) == 1
    assert entries[0].level == "WARNING"
    assert entries[0].source == "ork2cfd.test_bridge"


def test_workfile_roundtrip_all_settings(tmp_path: Path) -> None:
    ork_file = tmp_path / "rockets" / "test_rocket.ork"
    ork_file.parent.mkdir(parents=True)
    ork_file.write_text("<openrocket/>", encoding="utf-8")
    out_dir = tmp_path / "outputs" / "run1"
    out_dir.mkdir(parents=True)

    cfg = PipelineConfig(
        cad=CadConfig(
            tip_blunt_radius_m=0.0025,
            apply_fin_fillets=True,
            include_rail_buttons=True,
            include_launch_lugs=False,
            step_schema="AP203",
        ),
        domain=DomainConfig(
            mode=DomainMode.SYMMETRY_SECTOR,
            shape=EnclosureShape.CYLINDER,
            upstream_L=6.0,
            downstream_L=12.0,
            radial_L=5.0,
            boi=BoiConfig(enabled=False, wake_length_L=4.5),
        ),
        flight=FlightCondition(
            mach=1.45,
            altitude_m=1200.0,
            aoa_deg=2.5,
            target_yplus=1.2,
            regime_override=FlowRegime.SUPERSONIC,
            mesh_preset=MeshPreset.FINE,
            cores=6,
            iterations=450,
            ram_limit_gb=12.5,
        ),
        deliverables=DeliverableConfig(
            export_step=True,
            export_rocket_step=True,
            export_stl=True,
            export_verification=False,
            generate_scripts=True,
            build_wbpj=False,
            archive_wbpz=True,
            auto_run_cfd=False,
            generate_sweep_videos=True,
            ansys_version="252",
        ),
        mesh_convergence=MeshConvergenceConfig(
            enabled=True,
            cd_rel_tol=0.005,
            max_levels=3,
            refinement_factor=1.3,
            max_cells=500000,
        ),
        stage_selection="stage_1",
    )

    project = WorkProject(
        project_name="Test Rocket Alpha",
        ork_file=ork_file,
        output_dir=out_dir,
        pipeline_config=cfg,
        ui=UiProjectSettings(export_preset="Full CFD Package", dark_mode=False),
        fin_optimization=FinOptProjectSettings(
            target_stage_key="stage_2",
            max_sims=14,
            min_static_margin_cal=2.25,
            min_flutter_fos=2.5,
            shear_modulus_gpa=18.0,
            flutter_epsilon_mode="symmetric",
            max_taper_ratio=0.5,
            max_aft_overhang_mm=12.5,
            verify_final=False,
            dry_run=True,
            analytic_preopt=False,
            analytic_only_then_cfd=True,
            param_root_chord=True,
            param_tip_chord=False,
            param_span=True,
            param_sweep_angle_deg=True,
            param_thickness=False,
            param_cross_section=True,
            bounds={"root_chord": ("120.0", "250.0"), "span": ("60.0", "140.0")},
        ),
        last_run=LastRunSummary(
            timestamp="2026-11-30T10:00:00+00:00",
            run_log_path=str(out_dir / RUN_LOG_FILENAME),
            last_cd=0.4123,
            last_mach=1.45,
            notes="Converged cleanly",
        ),
    )

    saved = save_work_file(project, tmp_path / "my_project")
    assert saved.suffix == ".work"
    assert is_work_file(saved)
    assert ensure_work_extension(tmp_path / "abc") == tmp_path / "abc.work"

    # Verify JSON structure has format header and relative path
    raw = json.loads(saved.read_text(encoding="utf-8"))
    assert raw["format"] == WORK_FORMAT_ID
    assert not Path(raw["ork_file"]).is_absolute()

    loaded = load_work_file(saved)
    assert loaded.project_name == "Test Rocket Alpha"
    assert loaded.ork_file == ork_file.resolve()
    assert loaded.output_dir == out_dir.resolve()
    assert loaded.pipeline_config == cfg
    assert loaded.ui == project.ui
    assert loaded.fin_optimization == project.fin_optimization
    assert loaded.last_run is not None
    assert loaded.last_run.last_cd == pytest.approx(0.4123)
    assert loaded.source_path == saved.resolve()


def test_workfile_rejects_invalid_files(tmp_path: Path) -> None:
    bad_json = tmp_path / "broken.work"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(WorkFileError):
        load_work_file(bad_json)

    wrong_fmt = tmp_path / "wrong.work"
    wrong_fmt.write_text(json.dumps({"format": "other-tool"}), encoding="utf-8")
    with pytest.raises(WorkFileError, match="Unsupported .work file format"):
        load_work_file(wrong_fmt)

    future_ver = tmp_path / "future.work"
    future_ver.write_text(
        json.dumps({"format": WORK_FORMAT_ID, "schema_version": 99}),
        encoding="utf-8",
    )
    with pytest.raises(WorkFileError, match="newer schema version"):
        load_work_file(future_ver)

    with pytest.raises(WorkFileError, match="not found"):
        load_work_file(tmp_path / "missing.work")


def test_pipeline_writes_run_log_and_companion_work_file(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    reset_run_log_for_tests(log_dir=tmp_path / "global_logs")
    out_dir = tmp_path / "pkg_out"
    cfg = PipelineConfig(
        deliverables=DeliverableConfig(
            export_step=False,
            export_rocket_step=False,
            export_stl=False,
            export_verification=False,
            generate_scripts=False,
            build_wbpj=False,
            archive_wbpz=False,
            auto_run_cfd=False,
        )
    )
    res = run_pipeline(ork_path=synthetic_ork_file, output_dir=out_dir, config=cfg)

    assert res.run_log_path is not None and res.run_log_path.exists()
    assert res.work_file_path is not None and res.work_file_path.exists()
    assert is_work_file(res.work_file_path)

    run_log_text = res.run_log_path.read_text(encoding="utf-8")
    assert "Starting pipeline" in run_log_text

    loaded = load_work_file(res.work_file_path)
    assert loaded.ork_file == synthetic_ork_file.resolve()
    assert loaded.output_dir == out_dir.resolve()
    assert loaded.pipeline_config.flight.mach == pytest.approx(cfg.flight.mach)


def test_cli_work_inspect_and_logs_commands(synthetic_ork_file: Path, tmp_path: Path) -> None:
    mgr = reset_run_log_for_tests(log_dir=tmp_path / "cli_logs")
    mgr.error("cli.test", "Sample recorded bug for CLI test")

    work_path = save_work_file(
        WorkProject(
            project_name="CLI Demo Rocket",
            ork_file=synthetic_ork_file,
            output_dir=tmp_path / "cli_out",
        ),
        tmp_path / "demo.work",
    )

    runner = CliRunner()
    r_inspect = runner.invoke(main, ["work", "inspect", str(work_path)])
    assert r_inspect.exit_code == 0, r_inspect.output
    assert "CLI Demo Rocket" in r_inspect.output

    r_paths = runner.invoke(main, ["logs", "--path"])
    assert r_paths.exit_code == 0, r_paths.output
    assert "Bug Log:" in r_paths.output

    r_bugs = runner.invoke(main, ["logs", "--bugs", "--tail", "10"])
    assert r_bugs.exit_code == 0, r_bugs.output
    assert "Sample recorded bug for CLI test" in r_bugs.output

    bundle_path = tmp_path / "cli_bundle.zip"
    r_export = runner.invoke(main, ["logs", "--export", str(bundle_path)])
    assert r_export.exit_code == 0, r_export.output
    assert bundle_path.exists()


def test_sweep_video_cse_builder_and_discovery(tmp_path: Path) -> None:
    from ork2cfd.ansys.sweep_video import _build_cfdpost_sweep_cse, find_sweep_videos

    dat_path = tmp_path / "demo_rocket.dat.h5"
    dat_path.write_bytes(b"")
    info = {
        "stem": "demo_rocket",
        "cas_path": tmp_path / "demo_rocket.cas.h5",
        "dat_path": dat_path,
        "x_min": 0.0,
        "x_max": 2.4,
        "r_max": 0.2,
        "n_passages": 4,
        "rocket_zones": ["rocket_nosecone", "rocket_body.10", "rocket_fins.11"],
        "ranges": {
            "velocity": (10.0, 280.0),
            "pressure": (-4000.0, 4000.0),
            "density": (0.95, 1.35),
        },
    }
    cse = _build_cfdpost_sweep_cse(
        info,
        ("velocity", "pressure", "density"),
        tmp_path / "frames",
        n_frames=60,
        width=1280,
        height=720,
    )
    assert "Colour Variable = Velocity" in cse
    assert "Colour Variable = Pressure" in cse
    assert "Colour Variable = Density" in cse
    assert "BOUNDARY:rocket_body.10" in cse
    assert "Number of Copies = 4" in cse
    assert ">quit" in cse

    (tmp_path / "demo_rocket_sweep_velocity.mp4").write_bytes(b"mp4")
    (tmp_path / "demo_rocket_sweep_density.mp4").write_bytes(b"mp4")
    found = find_sweep_videos(tmp_path)
    assert set(found.keys()) == {"velocity", "density"}


def test_analytic_only_then_cfd_runs_single_cfd_on_proxy_winner(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    from ork2cfd.optimize import FinOptimizationConfig, run_fin_optimization

    eval_calls: list[tuple[int, str, object]] = []

    def _mock_cfd_eval(sim_idx, phase, _rocket, cand, _sim_dir, _cfg, _hf):
        eval_calls.append((sim_idx, phase, cand))
        return 0.41234, 0.0812, 185.0, 29.5, 190000

    cfg = FinOptimizationConfig(
        max_sims=10,
        stage_selection="all",
        target_fin_stage="stage_1",
        mach=0.80,
        altitude_m=500.0,
        min_static_margin_cal=1.5,
        min_flutter_sf=0.0,
        use_analytic_preopt=True,
        use_openrocket_sim=False,
        analytic_only_then_cfd=True,
        export_best_cad=False,
    )
    res = run_fin_optimization(
        ork_path=synthetic_ork_file,
        output_dir=tmp_path / "analytic_cfd_opt",
        config=cfg,
        evaluator=_mock_cfd_eval,
    )

    assert len(eval_calls) == 1
    assert eval_calls[0][1] == "analytic_cfd"
    assert res.analytic_preopt is not None
    assert res.best_eval.phase == "analytic_cfd"
    assert res.best_eval.cd_total == pytest.approx(0.41234)
    assert res.optimized_ork_path.exists()
    assert [e.phase for e in res.evaluations] == [
        "analytic_baseline",
        "analytic_proxy",
        "analytic_cfd",
    ]


def test_sweep_video_default_frames_tripled_and_gradients(tmp_path: Path) -> None:
    import inspect

    from ork2cfd.ansys.ansys_gradients import (
        DEFAULT_GRADIENT_HEIGHT,
        DEFAULT_GRADIENT_WIDTH,
        _build_cfdpost_gradient_cse,
        find_ansys_gradient_images,
    )
    from ork2cfd.ansys.post_plots import find_post_images
    from ork2cfd.ansys.sweep_video import DEFAULT_SWEEP_FRAMES, generate_sweep_videos

    assert DEFAULT_SWEEP_FRAMES == 270
    sig = inspect.signature(generate_sweep_videos)
    assert sig.parameters["n_frames"].default == 270
    assert DEFAULT_GRADIENT_WIDTH == 3840
    assert DEFAULT_GRADIENT_HEIGHT == 2160

    dat_path = tmp_path / "rocket_x.dat.h5"
    dat_path.write_bytes(b"")
    info = {
        "stem": "rocket_x",
        "cas_path": tmp_path / "rocket_x.cas.h5",
        "dat_path": dat_path,
        "x_min": 0.0,
        "x_max": 3.0,
        "r_max": 0.2,
        "n_passages": 4,
        "rocket_zones": ["rocket_nosecone", "rocket_body"],
        "ranges": {"velocity": (0.0, 280.0), "pressure": (-4000.0, 8000.0)},
    }
    cse = _build_cfdpost_gradient_cse(info, tmp_path)
    assert "USER VECTOR VARIABLE:Pressure Gradient" in cse
    assert "USER SCALAR VARIABLE:Velocity Gradient" in cse
    assert "Colour Scale = Logarithmic" in cse
    assert "rocket_x_ansys_pressure_gradient.png" in cse
    assert "rocket_x_ansys_velocity_gradient.png" in cse
    assert "Image Width = 3840" in cse
    assert "Image Height = 2160" in cse

    p_png = tmp_path / "rocket_x_ansys_pressure_gradient.png"
    v_png = tmp_path / "rocket_x_ansys_velocity_gradient.png"
    p_png.write_bytes(b"png")
    v_png.write_bytes(b"png")
    g_found = find_ansys_gradient_images(tmp_path)
    assert set(g_found.keys()) == {"ansys_pressure_gradient", "ansys_velocity_gradient"}
    p_found = find_post_images(tmp_path)
    assert "ansys_pressure_gradient" in p_found
    assert "ansys_velocity_gradient" in p_found


def test_report_pdf_single_and_all_runs(tmp_path: Path) -> None:
    import json

    import pypdf
    from PIL import Image as PilImage

    from ork2cfd.ansys.report_pdf import (
        classify_aerodynamic_regime,
        discover_all_runs,
        find_all_runs_pdf_report,
        find_run_pdf_report,
        generate_all_runs_pdf_report,
        generate_run_pdf_report,
    )

    assert classify_aerodynamic_regime(0.50) == "Subsonic"
    assert classify_aerodynamic_regime(0.80) == "Transonic"
    assert classify_aerodynamic_regime(1.75) == "Supersonic"
    assert classify_aerodynamic_regime(5.50) == "Hypersonic"

    out_root = tmp_path / "outputs"
    r1 = out_root / "run_subsonic_supersonic"
    r1.mkdir(parents=True)
    for name in (
        "demo_ansys_pressure_gradient.png",
        "demo_ansys_velocity_gradient.png",
        "demo_M0.50_post_sheet.png",
    ):
        PilImage.new("RGB", (320, 180), color=(30, 80, 160)).save(r1 / name)
    (r1 / "cfd_summary.json").write_text(
        json.dumps(
            {
                "rocket_name": "demo",
                "stem": "demo",
                "altitude_m": 1000.0,
                "aoa_deg": 0.0,
                "sym_factor": 4.0,
                "s_ref_m2": 0.0113,
                "mesh_cells": 250000,
                "runs": [
                    {
                        "mach": 0.5,
                        "velocity_m_s": 168.0,
                        "total_cd": 0.45,
                        "total_drag_n": 110.0,
                        "wall_yplus_avg": 1.2,
                        "zones": [{"zone": "rocket_fins", "cd": 0.12}],
                    },
                    {
                        "mach": 1.75,
                        "velocity_m_s": 568.0,
                        "total_cd": 0.72,
                        "total_drag_n": 1050.0,
                        "wall_yplus_avg": 2.4,
                        "zones": [{"zone": "rocket_fins", "cd": 0.18}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    r2 = out_root / "run_transonic_opt"
    r2.mkdir(parents=True)
    PilImage.new("RGB", (400, 300), color=(40, 120, 90)).save(r2 / "optimization_cd_plot.png")
    (r2 / "optimization_history.json").write_text(
        json.dumps(
            {
                "stem": "demo",
                "target_stage_name": "Stage",
                "mach": 0.80,
                "altitude_m": 500.0,
                "aoa_deg": 0.0,
                "config_signature": {"stage_selection": "all"},
                "evaluations": [
                    {
                        "sim_index": 1,
                        "phase": "baseline",
                        "cd_total": 0.61,
                        "cd_fins": 0.21,
                        "mesh_cells": 300000,
                        "wall_yplus_avg": 28.0,
                        "diverged": False,
                        "candidate": {
                            "cross_section": "square",
                            "root_chord": 0.30,
                            "tip_chord": 0.10,
                            "span": 0.14,
                            "sweep_angle_deg": 55.0,
                            "thickness": 0.003,
                        },
                        "stability": {
                            "static_margin_cal": 1.9,
                            "flutter_fos": 1.5,
                            "feasible": False,
                        },
                    },
                    {
                        "sim_index": 2,
                        "phase": "doe_lhs",
                        "cd_total": 0.54,
                        "cd_fins": 0.14,
                        "mesh_cells": 290000,
                        "wall_yplus_avg": 28.5,
                        "diverged": False,
                        "candidate": {
                            "cross_section": "square",
                            "root_chord": 0.25,
                            "tip_chord": 0.08,
                            "span": 0.11,
                            "sweep_angle_deg": 65.0,
                            "thickness": 0.003,
                        },
                        "stability": {
                            "static_margin_cal": 2.1,
                            "flutter_fos": 2.1,
                            "feasible": True,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    recs = discover_all_runs(out_root)
    assert len(recs) == 2

    single_pdf = generate_run_pdf_report(r1)
    assert single_pdf.exists()
    assert find_run_pdf_report(r1) == single_pdf
    assert len(pypdf.PdfReader(str(single_pdf)).pages) >= 1

    all_pdf = generate_all_runs_pdf_report(out_root)
    assert all_pdf.exists()
    assert find_all_runs_pdf_report(out_root) == all_pdf
    reader = pypdf.PdfReader(str(all_pdf))
    assert len(reader.pages) >= 3
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "Subsonic" in full_text
    assert "Supersonic" in full_text
    assert "Transonic" in full_text
