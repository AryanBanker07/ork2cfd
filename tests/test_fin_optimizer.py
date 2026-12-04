"""Tests for the <=10-sim constrained Bayesian fin optimization workflow."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from click.testing import CliRunner

from ork2cfd.cli import main as cli_main
from ork2cfd.geometry.domain_builder import build_cfd_domain
from ork2cfd.models import DomainConfig, DomainMode, FinCrossSection, PipelineConfig
from ork2cfd.optimize import (
    ACTIVE_CONTINUOUS_PARAMS,
    FinCandidate,
    FinDesignBounds,
    FinOptimizationConfig,
    GaussianProcessSurrogate,
    apply_candidate_to_rocket,
    candidate_from_fin,
    compute_barrowman_cp,
    compute_flutter_thickness_sensitivity,
    compute_mach_cone_diagnostics,
    default_bounds_for_fin,
    estimate_cg_from_ork,
    propose_next_bo_candidate,
    resolve_domain_mode,
    resolve_target_fin,
    run_fin_optimization,
    sample_feasible_lhs,
    write_modified_ork,
)
from ork2cfd.optimize.constraints import evaluate_constraints
from ork2cfd.parser import parse_ork_file
from ork2cfd.physics import recommend_solver


def test_barrowman_cp_and_stability_margin_947(synthetic_ork_file: Path) -> None:
    sample_947 = Path("sample orks/finalfinal947.ork")
    ork_path = sample_947 if sample_947.exists() else synthetic_ork_file
    rocket = parse_ork_file(ork_path)
    x_cp, cna = compute_barrowman_cp(rocket)
    cg_x, cg_src = estimate_cg_from_ork(ork_path, "all")

    assert cna > 5.0
    assert 0.3 * rocket.total_length < x_cp < rocket.total_length
    assert 0.2 * rocket.total_length < cg_x < x_cp

    target_ids, _stage, comp, orig_fin = resolve_target_fin(rocket, "booster")
    base_cand = candidate_from_fin(orig_fin)
    cfg = FinOptimizationConfig(min_static_margin_cal=2.0)

    rep_default = evaluate_constraints(rocket, orig_fin, comp, base_cand, cg_x, cg_src, cfg)
    assert rep_default.static_margin_cal >= 2.0
    assert rep_default.v_flutter_m_s > 0.0
    assert rep_default.flutter_fos is not None
    if sample_947.exists():
        # 947 baseline booster fin has swept-centroid FOS < 1.0 at M=0.80 -> flagged under FOS=2
        assert not rep_default.feasible
        assert any("flutter_speed" in v for v in rep_default.violations)

    cfg_relaxed_flutter = FinOptimizationConfig(
        min_static_margin_cal=2.0,
        min_flutter_sf=0.7,
    )
    rep_ok = evaluate_constraints(
        rocket, orig_fin, comp, base_cand, cg_x, cg_src, cfg_relaxed_flutter
    )
    assert rep_ok.feasible
    assert rep_ok.static_margin_cal >= 2.0

    # Mutating thickness must violate locked-thickness when thickness is excluded from active_params
    cfg_locked_t = FinOptimizationConfig(
        min_static_margin_cal=2.0,
        active_params=("root_chord", "tip_chord", "span", "sweep_angle_deg"),
    )
    bad_thick = FinCandidate(
        cross_section=base_cand.cross_section,
        root_chord=base_cand.root_chord,
        tip_chord=base_cand.tip_chord,
        span=base_cand.span,
        sweep_angle_deg=base_cand.sweep_angle_deg,
        thickness=orig_fin.thickness + 0.001,
    )
    rep_t = evaluate_constraints(rocket, orig_fin, comp, bad_thick, cg_x, cg_src, cfg_locked_t)
    assert not rep_t.feasible
    assert any("thickness_changed" in v for v in rep_t.violations)

    # When thickness IS active (default), thicker fin resolves flutter FOS without violation
    thickened = FinCandidate(
        cross_section=base_cand.cross_section,
        root_chord=base_cand.root_chord,
        tip_chord=base_cand.tip_chord,
        span=base_cand.span,
        sweep_angle_deg=base_cand.sweep_angle_deg,
        thickness=max(orig_fin.thickness + 0.0035, 0.0065),
    )
    rep_thick_ok = evaluate_constraints(rocket, orig_fin, comp, thickened, cg_x, cg_src, cfg)
    assert not any("thickness_changed" in v for v in rep_thick_ok.violations)
    assert rep_thick_ok.flutter_fos is not None and rep_thick_ok.flutter_fos >= 2.0

    # Extremely thin (< 0.5 mm) fails geometric thickness_too_small check
    too_thin = FinCandidate(
        cross_section=base_cand.cross_section,
        root_chord=base_cand.root_chord,
        tip_chord=base_cand.tip_chord,
        span=base_cand.span,
        sweep_angle_deg=base_cand.sweep_angle_deg,
        thickness=0.0002,
    )
    rep_thin = evaluate_constraints(rocket, orig_fin, comp, too_thin, cg_x, cg_src, cfg)
    assert not rep_thin.feasible
    assert any("thickness_too_small" in v for v in rep_thin.violations)

    # Moving CG far aft must violate 2.0 cal static margin
    rep_sm = evaluate_constraints(
        rocket, orig_fin, comp, base_cand, x_cp - 0.5 * rocket.max_diameter, "test", cfg
    )
    assert not rep_sm.feasible
    assert any("static_margin" in v for v in rep_sm.violations)


def test_ork_parameterizer_roundtrip_booster_preserves_sustainer_and_thickness(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    # 1. Plain XML rocket roundtrip
    syn_rocket = parse_ork_file(synthetic_ork_file)
    s_ids, _st, _comp, s_fin = resolve_target_fin(syn_rocket, "booster")
    s_cand = FinCandidate(
        cross_section=FinCrossSection.AIRFOIL,
        root_chord=0.22,
        tip_chord=0.07,
        span=0.105,
        sweep_angle_deg=52.0,
        thickness=s_fin.thickness,
    )
    syn_out = tmp_path / "syn_opt.ork"
    write_modified_ork(synthetic_ork_file, syn_out, s_ids, s_cand)
    syn_re = parse_ork_file(syn_out)
    re_fin = syn_re.all_fins[0]
    assert re_fin.cross_section == FinCrossSection.AIRFOIL
    assert re_fin.root_chord == pytest.approx(0.22, rel=1e-5)
    assert re_fin.tip_chord == pytest.approx(0.07, rel=1e-5)
    assert re_fin.span == pytest.approx(0.105, rel=1e-5)
    assert re_fin.thickness == pytest.approx(s_fin.thickness, rel=1e-6)
    assert re_fin.sweep_length == pytest.approx(0.105 * math.tan(math.radians(52.0)), rel=1e-4)

    # 2. Multi-stage ZIP .ork: optimizing booster preserves sustainer option and thickness
    sample_947 = Path("sample orks/finalfinal947.ork")
    if not sample_947.exists():
        return
    r947 = parse_ork_file(sample_947)
    sust_ids, sust_stage, _sc, sust_fin = resolve_target_fin(r947, "sustainer")
    boost_ids, boost_stage, _bc, boost_fin = resolve_target_fin(r947, "booster")
    assert sust_ids[0] == 0 and sust_stage.name == "Sustainer"
    assert boost_ids[0] == 1 and boost_stage.name == "Stage"

    new_boost = FinCandidate(
        cross_section=FinCrossSection.DOUBLE_WEDGE,
        root_chord=0.25,
        tip_chord=0.08,
        span=0.115,
        sweep_angle_deg=60.0,
        thickness=boost_fin.thickness,
    )
    mutated_in_mem = apply_candidate_to_rocket(r947, boost_ids, new_boost)
    assert (
        mutated_in_mem.stages[1].components[boost_ids[1]].fins[boost_ids[2]].root_chord
        == pytest.approx(0.25)
    )
    zip_out = tmp_path / "947_opt.ork"
    write_modified_ork(sample_947, zip_out, boost_ids, new_boost)
    r947_after = parse_ork_file(zip_out)

    # Sustainer fins must be 100% untouched
    sust_after = r947_after.stages[0].components[sust_ids[1]].fins[sust_ids[2]]
    assert sust_after == sust_fin

    # Booster fins updated while thickness stays locked
    boost_after = r947_after.stages[1].components[boost_ids[1]].fins[boost_ids[2]]
    assert boost_after.cross_section == FinCrossSection.DOUBLE_WEDGE
    assert boost_after.root_chord == pytest.approx(0.25, rel=1e-5)
    assert boost_after.tip_chord == pytest.approx(0.08, rel=1e-5)
    assert boost_after.span == pytest.approx(0.115, rel=1e-5)
    assert boost_after.thickness == pytest.approx(boost_fin.thickness, rel=1e-6)
    assert resolve_domain_mode(r947, FinOptimizationConfig()) == DomainMode.SYMMETRY_SECTOR

    # 3. Updating booster thickness updates only booster <thickness> and leaves sustainer untouched
    thick_boost = FinCandidate(
        cross_section=FinCrossSection.DOUBLE_WEDGE,
        root_chord=0.25,
        tip_chord=0.08,
        span=0.115,
        sweep_angle_deg=60.0,
        thickness=0.0045,
    )
    zip_thick = tmp_path / "947_thick.ork"
    write_modified_ork(sample_947, zip_thick, boost_ids, thick_boost)
    r947_thick = parse_ork_file(zip_thick)
    assert r947_thick.stages[0].components[sust_ids[1]].fins[sust_ids[2]] == sust_fin
    boost_thick_after = r947_thick.stages[1].components[boost_ids[1]].fins[boost_ids[2]]
    assert boost_thick_after.thickness == pytest.approx(0.0045, rel=1e-6)


def test_gp_surrogate_and_constrained_ei(synthetic_ork_file: Path) -> None:
    rocket = parse_ork_file(synthetic_ork_file)
    _ids, _st, comp, fin = resolve_target_fin(rocket, "booster")
    bounds: FinDesignBounds = default_bounds_for_fin(fin, comp)
    base = candidate_from_fin(fin)

    def _always_feasible(cand: FinCandidate):
        # Enforce tip_chord <= root_chord
        feasible = cand.tip_chord <= cand.root_chord
        return type("Rep", (), {"feasible": feasible, "static_margin_cal": 2.5})()

    samples = sample_feasible_lhs(
        bounds=bounds,
        active_params=ACTIVE_CONTINUOUS_PARAMS,
        template_candidate=base,
        feasibility_fn=_always_feasible,
        n_samples=5,
        existing_vectors=[base.to_vector(ACTIVE_CONTINUOUS_PARAMS)],
        seed=7,
    )
    assert len(samples) == 5
    for c in samples:
        assert c.tip_chord <= c.root_chord
        assert bounds.thickness[0] <= c.thickness <= bounds.thickness[1]

    all_cands = [base, *samples]
    x_train = [c.to_vector(ACTIVE_CONTINUOUS_PARAMS) for c in all_cands]
    y_train = [
        0.35 + (c.span - 0.08) ** 2 * 10.0 + (c.sweep_angle_deg - 55.0) ** 2 * 1e-4
        for c in all_cands
    ]

    gp = GaussianProcessSurrogate(bounds, ACTIVE_CONTINUOUS_PARAMS)
    gp.fit(x_train, y_train)
    mu, std = gp.predict(x_train)
    assert mu.shape == (6,)
    assert std.shape == (6,)
    assert max(abs(float(m) - float(y)) for m, y in zip(mu, y_train, strict=True)) < 0.02

    nxt = propose_next_bo_candidate(
        gp=gp,
        bounds=bounds,
        active_params=ACTIVE_CONTINUOUS_PARAMS,
        template_candidate=base,
        feasibility_fn=_always_feasible,
        evaluated_vectors=x_train,
        y_best=min(y_train),
        seed=11,
    )
    assert nxt.tip_chord <= nxt.root_chord
    assert bounds.thickness[0] <= nxt.thickness <= bounds.thickness[1]


def test_run_fin_optimization_947_booster_dry_run_and_resume(tmp_path: Path) -> None:
    sample_947 = Path("sample orks/finalfinal947.ork")
    if not sample_947.exists():
        pytest.skip("sample orks/finalfinal947.ork not present")

    out_dir = tmp_path / "opt_947"
    cfg = FinOptimizationConfig(
        max_sims=10,
        stage_selection="all",
        target_fin_stage="booster",
        mach=0.80,
        altitude_m=500.0,
        min_static_margin_cal=2.0,
        dry_run=True,
        export_best_cad=False,
        resume=True,
    )
    res = run_fin_optimization(sample_947, out_dir, config=cfg)

    assert len(res.evaluations) == 10
    assert res.target_stage_name == "Stage"
    phases = [e.phase for e in res.evaluations]
    assert phases[0] == "baseline"
    assert phases.count("cross_section_screen") == 0
    assert phases.count("doe_lhs") == 5
    assert phases.count("bayesian_ei") == 4

    orig = parse_ork_file(sample_947)
    _, _, orig_booster_comp, orig_booster_fin = resolve_target_fin(orig, "booster")
    bounds_947 = default_bounds_for_fin(orig_booster_fin, orig_booster_comp, config=cfg)
    orig_booster_cs = orig_booster_fin.cross_section
    for ev in res.evaluations:
        assert ev.candidate.cross_section == orig_booster_cs
        if ev.sim_index > 1:
            assert bounds_947.thickness[0] <= ev.candidate.thickness <= bounds_947.thickness[1]
            assert ev.stability.feasible
            assert ev.stability.static_margin_cal >= 2.0
            assert ev.stability.flutter_fos is not None and ev.stability.flutter_fos >= 2.0 - 1e-6

    assert res.best_eval.cd_total < res.baseline_eval.cd_total
    assert res.optimized_ork_path.exists()
    assert res.history_json_path.exists()
    assert res.summary_csv_path.exists()
    assert res.report_md_path.exists()
    assert res.cd_plot_path is not None and res.cd_plot_path.exists()

    # Verify sustainer untouched and optimized geometry builds a valid watertight OCCT fluid domain
    opt = parse_ork_file(res.optimized_ork_path)
    assert opt.stages[0].components[3].fins == orig.stages[0].components[3].fins
    dom = build_cfd_domain(
        opt,
        PipelineConfig().cad,
        DomainConfig(mode=DomainMode.SYMMETRY_HALF_SECTOR),
        recommend_solver(opt, PipelineConfig().flight),
    )
    assert dom.report.is_watertight

    # Resume on same directory must load all 10 existing evaluations cleanly
    res2 = run_fin_optimization(sample_947, out_dir, config=cfg)
    assert len(res2.evaluations) == 10
    assert res2.best_eval.sim_index == res.best_eval.sim_index


def test_run_fin_optimization_budget_with_verification_slot(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    calls: list[tuple[int, str, bool]] = []

    def _mock_eval(sim_idx, phase, _rocket, cand, _sim_dir, _cfg, high_fidelity):
        calls.append((sim_idx, phase, high_fidelity))
        cs_pen = 0.04 if cand.cross_section == FinCrossSection.SQUARE else 0.0
        cd = 0.30 + cs_pen + 0.5 * cand.span + 0.2 * cand.tip_chord
        return cd, 0.12 + cs_pen, cd * 100.0, 1.0 if high_fidelity else 28.0, 250000

    cfg = FinOptimizationConfig(
        max_sims=10,
        stage_selection="all",
        target_fin_stage="booster",
        min_static_margin_cal=1.5,
        verify_final=True,
        dry_run=False,
        export_best_cad=False,
    )
    eval_counts: list[int] = []
    res = run_fin_optimization(
        synthetic_ork_file,
        tmp_path / "mock_opt",
        config=cfg,
        evaluator=_mock_eval,
        eval_callback=lambda evs: eval_counts.append(len(evs)),
    )
    assert eval_counts == list(range(1, 11))
    assert len(res.evaluations) == 10
    assert res.verification_eval is not None
    assert res.verification_eval.phase == "verification"
    assert res.verification_eval.sim_index == 10
    assert calls[-1] == (10, "verification", True)
    assert [c[1] for c in calls] == [
        "baseline",
        "doe_lhs",
        "doe_lhs",
        "doe_lhs",
        "doe_lhs",
        "doe_lhs",
        "bayesian_ei",
        "bayesian_ei",
        "bayesian_ei",
        "verification",
    ]


def test_cli_optimize_fins_dry_run(synthetic_ork_file: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    out_dir = tmp_path / "cli_opt"
    res = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "-o",
            str(out_dir),
            "--max-sims",
            "8",
            "--min-sm",
            "1.5",
            "--dry-run",
            "--no-cad",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Best Cd:" in res.output
    assert (out_dir / "TestRocket_optimized.ork").exists()
    assert (out_dir / "optimization_summary.csv").exists()
    assert (out_dir / "optimization_cd_plot.png").exists()
    assert (out_dir / "optimization_report.md").exists()


def test_hdf5_contour_renderer_and_mpi_flag(
    synthetic_ork_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    import h5py
    import numpy as np

    from ork2cfd.ansys.detector import AnsysInstallation
    from ork2cfd.ansys.fluent_launcher import run_fluent_solve_blocking
    from ork2cfd.optimize import render_fluent_hdf5_contours

    rocket = parse_ork_file(synthetic_ork_file)
    fin = rocket.all_fins[0]

    # Build a minimal valid Fluent HDF5 mesh + data pair with hexahedra on +Y plane
    cas_p = tmp_path / "mini.cas.h5"
    dat_p = tmp_path / "mini.dat.h5"
    pts: list[list[float]] = []
    face_nodes: list[int] = []
    face_nnodes: list[int] = []
    c0_list: list[int] = []
    c1_list: list[int] = []
    # Create 20 small quad faces / 20 cells along X=[1.0, 2.0], Y=[0.05, 0.25], Z=0
    for i in range(20):
        x0 = 1.0 + i * 0.05
        y0 = 0.06 + (i % 4) * 0.04
        base = len(pts) + 1
        pts.extend([
            [x0, y0, 0.0],
            [x0 + 0.05, y0, 0.0],
            [x0 + 0.05, y0 + 0.04, 0.0],
            [x0, y0 + 0.04, 0.0],
        ])
        face_nodes.extend([base, base + 1, base + 2, base + 3])
        face_nnodes.append(4)
        c0_list.append(i + 1)
        c1_list.append(0)

    with h5py.File(cas_p, "w") as fc:
        fc.create_dataset("meshes/1/nodes/coords/1", data=np.array(pts, dtype=np.float64))
        fc.create_dataset(
            "meshes/1/faces/nodes/1/nnodes", data=np.array(face_nnodes, dtype=np.int32)
        )
        fc.create_dataset(
            "meshes/1/faces/nodes/1/nodes", data=np.array(face_nodes, dtype=np.int32)
        )
        fc.create_dataset("meshes/1/faces/c0/1", data=np.array(c0_list, dtype=np.int32))
        fc.create_dataset("meshes/1/faces/c1/1", data=np.array(c1_list, dtype=np.int32))
        fc.create_dataset("meshes/1/cells/zoneTopology/maxId", data=np.array([20], dtype=np.int64))
        fc.create_dataset("meshes/1/faces/zoneTopology/name", data=np.array([b"rocket_fins.1"]))
        fc.create_dataset("meshes/1/faces/zoneTopology/minId", data=np.array([1], dtype=np.int64))
        fc.create_dataset("meshes/1/faces/zoneTopology/maxId", data=np.array([20], dtype=np.int64))

    with h5py.File(dat_p, "w") as fd:
        fd.create_dataset("results/1/phase-1/cells/SV_U/1", data=np.full(20, 260.0))
        fd.create_dataset("results/1/phase-1/cells/SV_V/1", data=np.full(20, 5.0))
        fd.create_dataset("results/1/phase-1/cells/SV_W/1", data=np.zeros(20))
        fd.create_dataset("results/1/phase-1/cells/SV_T/1", data=np.full(20, 285.0))
        fd.create_dataset("results/1/phase-1/cells/SV_P/1", data=np.full(20, 96000.0))

    png_out = tmp_path / "mini_contours.png"
    res_png = render_fluent_hdf5_contours(
        cas_p,
        dat_p,
        png_out,
        title="Test HDF5 Contour",
        rocket=rocket,
        target_fin=fin,
        mach_inf=0.80,
        p_inf_pa=95460.0,
        rho_inf=1.167,
        v_inf=270.7,
    )
    assert res_png == png_out and png_out.exists() and png_out.stat().st_size > 5000

    # Verify optional mpi flag passes through to fluent command cleanly
    pkg_dir = tmp_path / "mpi_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "run_fluent.py").write_text("# test", encoding="utf-8")
    fexe = tmp_path / "fluent.exe"
    fexe.write_text("stub", encoding="utf-8")
    inst = AnsysInstallation("25.2", "v252", "25.2.170", tmp_path, None, fexe, None)
    seen: list[list[str]] = []

    class _P:
        stdout = io.StringIO("ok\n")

        def wait(self) -> int:
            (pkg_dir / "aero_results.csv").write_text(
                "rocket,mach,altitude_m,aoa_deg,zone,drag_force_n,cd\n"
                "R,0.8,500,0,total,100,0.4\n",
                encoding="utf-8",
            )
            return 0

    monkeypatch.setattr(
        "ork2cfd.ansys.fluent_launcher.subprocess.Popen",
        lambda cmd, **_kw: seen.append(list(cmd)) or _P(),
    )
    run_fluent_solve_blocking(pkg_dir, inst, cores=4, mpi="msmpi")
    assert seen[0] == [
        str(fexe),
        "3ddp",
        "-meshing",
        "-g",
        "-t4",
        "-mpi=msmpi",
        "-py",
        "-i",
        "run_fluent.py",
    ]


def test_fin_opt_reuses_existing_mesh_convergence_characteristics(
    synthetic_ork_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from ork2cfd.ansys.detector import AnsysInstallation
    from ork2cfd.models import CfdMachPoint, CfdSolveResult, MeshPreset

    prior_dir = tmp_path / "prior_study"
    prior_dir.mkdir()
    conv_json = prior_dir / "mesh_convergence.json"
    conv_json.write_text(
        json.dumps({
            "converged": True,
            "cd_rel_tol": 0.01,
            "refinement_factor": 1.35,
            "optimal_level": 2,
            "finest_level": 3,
            "gci_fine_pct": 0.65,
            "base_preset": "standard",
            "target_yplus": 12.5,
            "levels": [
                {"level": 1, "mesh_scale": 1.647, "mesh_cells": 110000, "total_cd": 0.55},
                {"level": 2, "mesh_scale": 1.220, "mesh_cells": 240000, "total_cd": 0.52},
                {"level": 3, "mesh_scale": 0.904, "mesh_cells": 510000, "total_cd": 0.518},
            ],
        }),
        encoding="utf-8",
    )

    fake_exe = tmp_path / "fluent.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    fake_inst = AnsysInstallation(
        version_code="25.2",
        release_tag="v252",
        wb_script_version="25.2.170",
        root_dir=tmp_path,
        runwb2_exe=None,
        fluent_exe=fake_exe,
        discovery_exe=None,
    )
    seen_scales: list[float | None] = []
    seen_presets: list[str] = []

    def _fake_solve(
        output_dir: Path,
        ansys_install=None,
        mesh_scale=None,
        **_kw,
    ) -> CfdSolveResult:
        run_src = (output_dir / "run_fluent.py").read_text(encoding="utf-8")
        assert "standard" in run_src
        seen_presets.append("standard")
        seen_scales.append(mesh_scale)
        return CfdSolveResult(
            rocket_name="TestRocket",
            output_dir=output_dir,
            altitude_m=500.0,
            aoa_deg=0.0,
            sym_factor=4.0,
            s_ref_m2=0.01,
            mesh_cells=240000,
            runs=(CfdMachPoint(0.8, 270.0, 0.45 - 0.01 * len(seen_scales), 190.0, 12.5),),
        )

    monkeypatch.setattr(
        "ork2cfd.optimize.runner.select_best_installation", lambda _v=None: fake_inst
    )
    monkeypatch.setattr("ork2cfd.optimize.runner.run_fluent_solve_blocking", _fake_solve)

    out_dir = tmp_path / "reused_opt"
    res = run_fin_optimization(
        synthetic_ork_file,
        out_dir,
        config=FinOptimizationConfig(
            max_sims=4,
            min_static_margin_cal=1.5,
            verify_final=False,
            export_best_cad=False,
            mesh_convergence_source=conv_json,
        ),
    )
    assert res.locked_mesh is not None
    assert res.locked_mesh.mesh_preset == MeshPreset.STANDARD
    assert res.locked_mesh.mesh_scale == pytest.approx(1.220)
    assert res.locked_mesh.target_yplus == pytest.approx(12.5)
    assert seen_scales == [pytest.approx(1.220)] * 4
    assert len(seen_presets) == 4


def test_fin_opt_baseline_mesh_convergence_locks_scale_for_following_sims_and_resume(
    synthetic_ork_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from ork2cfd.ansys.detector import AnsysInstallation
    from ork2cfd.models import (
        CfdMachPoint,
        CfdSolveResult,
        MeshConvergenceReport,
        MeshRefinementLevel,
    )

    fake_exe = tmp_path / "fluent.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    fake_inst = AnsysInstallation(
        version_code="25.2",
        release_tag="v252",
        wb_script_version="25.2.170",
        root_dir=tmp_path,
        runwb2_exe=None,
        fluent_exe=fake_exe,
        discovery_exe=None,
    )

    conv_calls = 0
    seen_solve_scales: list[float | None] = []

    def _fake_conv(output_dir: Path, *_a, **_kw) -> CfdSolveResult:
        nonlocal conv_calls
        conv_calls += 1
        opt_lv_dir = output_dir / "mesh_convergence" / "level_02"
        opt_lv_dir.mkdir(parents=True, exist_ok=True)
        (opt_lv_dir / "cfd_summary.json").write_text(
            json.dumps({
                "rocket_name": "TestRocket",
                "altitude_m": 500.0,
                "aoa_deg": 0.0,
                "sym_factor": 4.0,
                "s_ref_m2": 0.01,
                "mesh_cells": 245000,
                "runs": [{
                    "mach": 0.80,
                    "velocity_m_s": 270.0,
                    "total_cd": 0.5200,
                    "total_drag_n": 210.0,
                    "wall_yplus_avg": 29.1,
                }],
            }),
            encoding="utf-8",
        )
        return CfdSolveResult(
            rocket_name="TestRocket",
            output_dir=output_dir,
            altitude_m=500.0,
            aoa_deg=0.0,
            sym_factor=4.0,
            s_ref_m2=0.01,
            mesh_cells=520000,
            runs=(CfdMachPoint(0.80, 270.0, 0.5190, 209.5, 29.0),),
            mesh_convergence=MeshConvergenceReport(
                converged=True,
                cd_rel_tol=0.01,
                refinement_factor=1.35,
                levels=(
                    MeshRefinementLevel(1, 1.647, 0.016, 110000, 0.22, 0.5500, 222.0, 29.5),
                    MeshRefinementLevel(
                        2, 1.220, 0.012, 245000, 0.24, 0.5200, 210.0, 29.1, 0.05
                    ),
                    MeshRefinementLevel(
                        3, 0.904, 0.009, 520000, 0.26, 0.5190, 209.5, 29.0, 0.0019
                    ),
                ),
                optimal_level=2,
                finest_level=3,
                gci_fine_pct=0.29,
                richardson_cd=0.5188,
                observed_order_p=2.0,
            ),
        )

    def _fake_solve(
        output_dir: Path,
        ansys_install=None,
        mesh_scale=None,
        **_kw,
    ) -> CfdSolveResult:
        seen_solve_scales.append(mesh_scale)
        return CfdSolveResult(
            rocket_name="TestRocket",
            output_dir=output_dir,
            altitude_m=500.0,
            aoa_deg=0.0,
            sym_factor=4.0,
            s_ref_m2=0.01,
            mesh_cells=245000,
            runs=(CfdMachPoint(0.80, 270.0, 0.4900, 198.0, 29.1),),
        )

    monkeypatch.setattr(
        "ork2cfd.optimize.runner.select_best_installation", lambda _v=None: fake_inst
    )
    monkeypatch.setattr("ork2cfd.optimize.runner.run_mesh_convergence_blocking", _fake_conv)
    monkeypatch.setattr("ork2cfd.optimize.runner.run_fluent_solve_blocking", _fake_solve)

    out_dir = tmp_path / "conv_then_opt"
    cfg = FinOptimizationConfig(
        max_sims=4,
        min_static_margin_cal=1.5,
        verify_final=False,
        export_best_cad=False,
        mesh_convergence_baseline=True,
    )
    res = run_fin_optimization(synthetic_ork_file, out_dir, config=cfg)

    assert conv_calls == 1
    assert res.baseline_eval.cd_total == pytest.approx(0.5200)
    assert res.baseline_eval.mesh_cells == 245000
    assert seen_solve_scales == [pytest.approx(1.220), pytest.approx(1.220), pytest.approx(1.220)]
    assert res.locked_mesh is not None and res.locked_mesh.mesh_scale == pytest.approx(1.220)

    # Extend max_sims to 5 via resume: must reuse locked_mesh without re-running convergence
    res2 = run_fin_optimization(
        synthetic_ork_file,
        out_dir,
        config=FinOptimizationConfig(
            max_sims=5,
            min_static_margin_cal=1.5,
            verify_final=False,
            export_best_cad=False,
            mesh_convergence_baseline=True,
            resume=True,
        ),
    )
    assert conv_calls == 1
    assert len(seen_solve_scales) == 4
    assert seen_solve_scales[-1] == pytest.approx(1.220)
    assert res2.locked_mesh is not None and res2.locked_mesh.optimal_level == 2


def test_fin_opt_divergence_filtering_and_verification_ram_cap(
    synthetic_ork_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from ork2cfd.ansys.detector import AnsysInstallation
    from ork2cfd.exceptions import Ork2CfdError
    from ork2cfd.models import CfdMachPoint, CfdSolveResult

    # 1. Baseline divergence aborts early
    def _bad_base(_idx, _phase, _r, _c, _dir, _cfg, _hf):
        return -5.0, -1.0, -500.0, 10.0, 100_000

    with pytest.raises(Ork2CfdError, match="Baseline Simulation 1 diverged"):
        run_fin_optimization(
            synthetic_ork_file,
            tmp_path / "bad_base",
            config=FinOptimizationConfig(max_sims=4, dry_run=False, export_best_cad=False),
            evaluator=_bad_base,
        )

    # 2. Mid-run diverged sims are marked diverged and ignored in best selection
    def _mixed_eval(idx, _phase, _r, _c, _dir, _cfg, _hf):
        if idx == 3:
            return -22.15, -2.0, -33000.0, 3.2, 200_000
        if idx == 4:
            return 22_000_000.0, 22_000_000.0, 3e10, 5600.0, 200_000
        cd = 0.58 - 0.02 * idx
        return cd, cd * 0.35, cd * 400.0, 28.0, 200_000

    res_div = run_fin_optimization(
        synthetic_ork_file,
        tmp_path / "div_filter",
        config=FinOptimizationConfig(
            max_sims=6,
            min_static_margin_cal=1.5,
            verify_final=False,
            dry_run=False,
            export_best_cad=False,
        ),
        evaluator=_mixed_eval,
    )
    assert res_div.evaluations[2].diverged is True
    assert res_div.evaluations[3].diverged is True
    assert not res_div.best_eval.diverged
    assert 0.02 < res_div.best_eval.cd_total < 5.0

    # 3. Verification keeps locked mesh when baseline study did not converge or hits RAM cap
    prior = tmp_path / "unconv"
    prior.mkdir()
    conv_json = prior / "mesh_convergence.json"
    conv_json.write_text(
        json.dumps({
            "converged": False,
            "stop_reason": "max_levels_reached",
            "optimal_level": 4,
            "finest_level": 4,
            "base_preset": "standard",
            "target_yplus": 30.0,
            "levels": [
                {"level": 4, "mesh_scale": 0.669434, "mesh_cells": 950_000, "total_cd": 0.61}
            ],
        }),
        encoding="utf-8",
    )
    fake_exe = tmp_path / "fluent.exe"
    fake_exe.write_text("stub", encoding="utf-8")
    fake_inst = AnsysInstallation("25.2", "v252", "25.2.170", tmp_path, None, fake_exe, None)
    seen_verify: list[tuple[float | None, bool]] = []

    def _cap_solve(output_dir: Path, mesh_scale=None, **_kw):
        run_src = (output_dir / "run_fluent.py").read_text(encoding="utf-8")
        seen_verify.append((mesh_scale, "PRISM_LAYERS" in run_src and "30.0" or True))
        return CfdSolveResult(
            rocket_name="TestRocket",
            output_dir=output_dir,
            altitude_m=500.0,
            aoa_deg=0.0,
            sym_factor=4.0,
            s_ref_m2=0.01,
            mesh_cells=950_000,
            runs=(CfdMachPoint(0.8, 270.0, 0.55 - 0.01 * len(seen_verify), 210.0, 29.0),),
        )

    monkeypatch.setattr(
        "ork2cfd.optimize.runner.select_best_installation", lambda _v=None: fake_inst
    )
    monkeypatch.setattr("ork2cfd.optimize.runner.run_fluent_solve_blocking", _cap_solve)

    run_fin_optimization(
        synthetic_ork_file,
        tmp_path / "verify_cap",
        config=FinOptimizationConfig(
            max_sims=8,
            min_static_margin_cal=1.5,
            verify_final=True,
            export_best_cad=False,
            max_cells=1_000_000,
            mesh_convergence_source=conv_json,
        ),
    )
    assert len(seen_verify) == 8
    assert seen_verify[-1][0] == pytest.approx(0.669434)


def test_duplicate_stage_names_cg_shift_resume_signature_and_plot_cleanup(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    import json
    import xml.etree.ElementTree as ET

    import matplotlib.pyplot as plt

    from ork2cfd.optimize.plots import render_fluent_hdf5_contours
    from ork2cfd.parser import parse_ork_file

    # 1. Duplicate stage names ("Stage") with stage_selection="stage_2" & explicit CG shift
    dup_xml = """<?xml version="1.0" encoding="utf-8"?>
<openrocket version="1.9">
  <rocket>
    <name>DupStage</name>
    <subcomponents>
      <stage>
        <name>Stage</name>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <length>0.30</length>
            <shape>ogive</shape>
            <aftradius>0.05</aftradius>
          </nosecone>
          <bodytube>
            <name>UpperBody</name>
            <length>0.70</length>
            <radius>0.05</radius>
            <subcomponents>
              <trapezoidfinset>
                <name>UpperFins</name>
                <fincount>4</fincount>
                <rootchord>0.12</rootchord>
                <tipchord>0.06</tipchord>
                <sweeplength>0.04</sweeplength>
                <height>0.07</height>
                <thickness>0.003</thickness>
                <crosssection>square</crosssection>
                <position type="bottom">-0.02</position>
              </trapezoidfinset>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
      <stage>
        <name>Stage</name>
        <subcomponents>
          <bodytube>
            <name>BoosterBody</name>
            <length>0.90</length>
            <radius>0.05</radius>
            <subcomponents>
              <trapezoidfinset>
                <name>BoosterFins</name>
                <fincount>4</fincount>
                <rootchord>0.22</rootchord>
                <tipchord>0.08</tipchord>
                <sweeplength>0.06</sweeplength>
                <height>0.11</height>
                <thickness>0.003</thickness>
                <crosssection>square</crosssection>
                <position type="bottom">-0.02</position>
              </trapezoidfinset>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
</openrocket>
"""
    dup_ork = tmp_path / "dup_stages.ork"
    dup_ork.write_text(dup_xml, encoding="utf-8")
    opt_dir = tmp_path / "dup_opt"
    res = run_fin_optimization(
        dup_ork,
        opt_dir,
        config=FinOptimizationConfig(
            max_sims=4,
            stage_selection="stage_2",
            target_fin_stage="booster",
            min_static_margin_cal=1.5,
            cg_x_m=1.35,  # full-vehicle CG -> shifted by stage_1 length (1.00 m) to 0.35 m
            dry_run=True,
            export_best_cad=False,
        ),
    )
    hist_data = json.loads(res.history_json_path.read_text(encoding="utf-8"))
    assert hist_data["cg_source"] == "user_specified_shifted"
    assert hist_data["cg_x_m"] == pytest.approx(0.35, abs=1e-4)

    # Upper stage fins must remain untouched; booster fins must hold the optimized chord
    out_root = ET.fromstring(res.optimized_ork_path.read_text(encoding="utf-8"))
    stages_el = out_root.findall("./rocket/subcomponents/stage")
    upper_rc = float(stages_el[0].findtext(".//trapezoidfinset/rootchord"))
    booster_rc = float(stages_el[1].findtext(".//trapezoidfinset/rootchord"))
    assert upper_rc == pytest.approx(0.12)
    assert booster_rc == pytest.approx(res.best_eval.candidate.root_chord, abs=1e-5)

    # 2. Config mismatch resets stale --resume history; resume=False ignores baseline conv
    res_changed = run_fin_optimization(
        dup_ork,
        opt_dir,
        config=FinOptimizationConfig(
            max_sims=4,
            stage_selection="stage_2",
            target_fin_stage="booster",
            mach=1.40,
            min_static_margin_cal=1.5,
            cg_x_m=1.35,
            dry_run=True,
            export_best_cad=False,
            resume=True,
        ),
    )
    assert len(res_changed.evaluations) == 4
    assert res_changed.evaluations[0].cd_total != pytest.approx(res.evaluations[0].cd_total)

    base_conv_dir = opt_dir / "sim_01_baseline"
    base_conv_dir.mkdir(parents=True, exist_ok=True)
    (base_conv_dir / "mesh_convergence.json").write_text(
        json.dumps({"optimal_level": 1, "levels": [{"level": 1, "mesh_scale": 1.6}]}),
        encoding="utf-8",
    )
    res_no_resume = run_fin_optimization(
        dup_ork,
        opt_dir,
        config=FinOptimizationConfig(
            max_sims=3,
            stage_selection="stage_2",
            target_fin_stage="booster",
            mach=1.40,
            min_static_margin_cal=1.5,
            cg_x_m=1.35,
            dry_run=True,
            export_best_cad=False,
            resume=False,
        ),
    )
    assert res_no_resume.locked_mesh is None

    # 3. render_fluent_hdf5_contours must not leak matplotlib figures on HDF5 read errors
    rkt = parse_ork_file(synthetic_ork_file)
    bad_h5 = tmp_path / "missing.cas.h5"
    before_figs = set(plt.get_fignums())
    assert (
        render_fluent_hdf5_contours(
            bad_h5,
            bad_h5,
            tmp_path / "out.png",
            title="t",
            rocket=rkt,
            target_fin=rkt.all_fins[0],
            mach_inf=0.8,
            p_inf_pa=101325.0,
            rho_inf=1.225,
            v_inf=270.0,
        )
        is None
    )
    assert set(plt.get_fignums()) == before_figs


def test_user_selectable_and_locked_fin_parameters(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    import json
    import xml.etree.ElementTree as ET

    from click.testing import CliRunner

    from ork2cfd.cli import main as cli_main
    from ork2cfd.exceptions import Ork2CfdError
    from ork2cfd.models import FinCrossSection
    from ork2cfd.parser import parse_ork_file

    base_fin = parse_ork_file(synthetic_ork_file).all_fins[0]
    base_sweep_deg = math.degrees(math.atan2(base_fin.sweep_length, max(base_fin.span, 1e-4)))

    # 1. Subset optimization (span & sweep active; root_chord, tip_chord, cross_section locked)
    sub_dir = tmp_path / "subset_opt"
    res_sub = run_fin_optimization(
        synthetic_ork_file,
        sub_dir,
        config=FinOptimizationConfig(
            max_sims=6,
            active_params=("span", "sweep_angle_deg"),
            min_static_margin_cal=1.5,
            dry_run=True,
            export_best_cad=False,
        ),
    )
    assert len(res_sub.evaluations) == 6
    for ev in res_sub.evaluations:
        assert ev.candidate.root_chord == pytest.approx(base_fin.root_chord, abs=1e-6)
        assert ev.candidate.tip_chord == pytest.approx(base_fin.tip_chord, abs=1e-6)
        assert ev.candidate.cross_section == base_fin.cross_section
        assert ev.candidate.thickness == pytest.approx(base_fin.thickness, abs=1e-9)

    md_text = res_sub.report_md_path.read_text(encoding="utf-8")
    assert "**Optimized Parameters:** `span, sweep_angle_deg`" in md_text
    assert "**Locked Parameters:** `root_chord, tip_chord, thickness, cross_section`" in md_text
    hist_sub = json.loads(res_sub.history_json_path.read_text(encoding="utf-8"))
    assert hist_sub["active_params"] == ["span", "sweep_angle_deg"]
    assert hist_sub["locked_params"] == ["root_chord", "tip_chord", "thickness"]

    out_root = ET.fromstring(res_sub.optimized_ork_path.read_text(encoding="utf-8"))
    assert float(out_root.findtext(".//trapezoidfinset/rootchord")) == pytest.approx(
        base_fin.root_chord, abs=1e-5
    )
    assert float(out_root.findtext(".//trapezoidfinset/tipchord")) == pytest.approx(
        base_fin.tip_chord, abs=1e-5
    )

    # 2. Single-parameter (1D) optimization: only sweep_angle_deg active
    res_1d = run_fin_optimization(
        synthetic_ork_file,
        tmp_path / "one_d_opt",
        config=FinOptimizationConfig(
            max_sims=5,
            active_params=("sweep_angle_deg",),
            min_static_margin_cal=1.5,
            dry_run=True,
            export_best_cad=False,
        ),
    )
    assert len(res_1d.evaluations) == 5
    for ev in res_1d.evaluations:
        assert ev.candidate.root_chord == pytest.approx(base_fin.root_chord, abs=1e-6)
        assert ev.candidate.tip_chord == pytest.approx(base_fin.tip_chord, abs=1e-6)
        assert ev.candidate.span == pytest.approx(base_fin.span, abs=1e-6)
        assert ev.candidate.thickness == pytest.approx(base_fin.thickness, abs=1e-9)

    # 3. Cross-section-only optimization (empty active_params + screen_cross_sections)
    res_cs = run_fin_optimization(
        synthetic_ork_file,
        tmp_path / "cs_only_opt",
        config=FinOptimizationConfig(
            max_sims=4,
            active_params=(),
            screen_cross_sections=(FinCrossSection.AIRFOIL, FinCrossSection.DOUBLE_WEDGE),
            min_static_margin_cal=1.5,
            dry_run=True,
            export_best_cad=False,
        ),
    )
    assert len(res_cs.evaluations) == 3
    for ev in res_cs.evaluations:
        assert ev.candidate.root_chord == pytest.approx(base_fin.root_chord, abs=1e-6)
        assert ev.candidate.tip_chord == pytest.approx(base_fin.tip_chord, abs=1e-6)
        assert ev.candidate.span == pytest.approx(base_fin.span, abs=1e-6)
        assert ev.candidate.sweep_angle_deg == pytest.approx(base_sweep_deg, abs=1e-4)

    # 4. Empty active_params + empty screen_cross_sections must raise Ork2CfdError
    with pytest.raises(Ork2CfdError, match="Select at least one fin parameter"):
        run_fin_optimization(
            synthetic_ork_file,
            tmp_path / "empty_opt",
            config=FinOptimizationConfig(
                max_sims=4,
                active_params=(),
                screen_cross_sections=(),
                dry_run=True,
                export_best_cad=False,
            ),
        )

    # 5. CLI --lock-params and validation
    cli_dir = tmp_path / "cli_lock_opt"
    runner = CliRunner()
    res_cli = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "-o",
            str(cli_dir),
            "--max-sims",
            "4",
            "--min-sm",
            "1.5",
            "--lock-params",
            "root_chord,tip_chord",
            "--dry-run",
            "--no-cad",
        ],
    )
    assert res_cli.exit_code == 0, res_cli.output
    cli_hist = json.loads((cli_dir / "optimization_history.json").read_text(encoding="utf-8"))
    assert cli_hist["active_params"] == ["span", "sweep_angle_deg", "thickness"]
    assert cli_hist["locked_params"] == ["root_chord", "tip_chord"]

    res_bad = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "--lock-params",
            "bogus_param",
            "--dry-run",
        ],
    )
    assert res_bad.exit_code != 0

    res_all_locked = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "--lock-params",
            "root_chord,tip_chord,span,sweep_angle_deg,thickness",
            "--dry-run",
        ],
    )
    assert res_all_locked.exit_code != 0


def test_fin_flutter_formula_fos_default_and_editable_params(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    import json

    from ork2cfd.optimize.constraints import (
        compute_fin_flutter_speed,
        compute_fin_flutter_terms,
    )
    from ork2cfd.physics.atmosphere import compute_atmosphere

    # 1. Exact agreement with updated NACA TN 4197 / Bennett (PoF #615/#617) & default FOS == 2.0
    assert FinOptimizationConfig().min_flutter_sf == pytest.approx(2.0)
    assert FinOptimizationConfig().flutter_epsilon_mode == "swept_centroid"

    cand = FinCandidate(
        cross_section=FinCrossSection.SQUARE,
        root_chord=0.25,
        tip_chord=0.10,
        span=0.12,
        sweep_angle_deg=45.0,
        thickness=0.003,
    )
    alt = 500.0
    g_pa = 15.0e9
    p0 = 101325.0
    atmo = compute_atmosphere(alt)
    ar = (cand.span**2) / (0.5 * (cand.root_chord + cand.tip_chord) * cand.span)
    lam = cand.tip_chord / cand.root_chord
    tc = cand.thickness / cand.root_chord
    m = cand.sweep_length
    cx = (
        cand.root_chord**2
        + cand.root_chord * cand.tip_chord
        + cand.tip_chord**2
        + m * (cand.root_chord + 2.0 * cand.tip_chord)
    ) / (3.0 * (cand.root_chord + cand.tip_chord))
    eps_swept = cx / cand.root_chord - 0.25
    y_swept = (24.0 * eps_swept * 1.4 * p0) / math.pi
    expected_vf_swept = atmo.speed_of_sound_m_s * math.sqrt(
        g_pa
        / (
            (y_swept * (ar**3) / ((tc**3) * (ar + 2.0)))
            * ((lam + 1.0) / 2.0)
            * (atmo.pressure_pa / p0)
        )
    )
    assert compute_fin_flutter_speed(cand, alt, g_pa) == pytest.approx(expected_vf_swept, rel=1e-9)
    cx_out, eps_out, y_out = compute_fin_flutter_terms(cand, "swept_centroid")
    assert cx_out == pytest.approx(cx, rel=1e-9)
    assert eps_out == pytest.approx(eps_swept, rel=1e-9)
    assert y_out == pytest.approx(y_swept, rel=1e-9)

    # Symmetric mode fixes eps = 0.25 -> Y = 24 * 0.25 * 1.4 * P0 / pi (270.92 kPa)
    y_sym = (24.0 * 0.25 * 1.4 * p0) / math.pi
    expected_vf_sym = atmo.speed_of_sound_m_s * math.sqrt(
        g_pa
        / (
            (y_sym * (ar**3) / ((tc**3) * (ar + 2.0)))
            * ((lam + 1.0) / 2.0)
            * (atmo.pressure_pa / p0)
        )
    )
    assert compute_fin_flutter_speed(cand, alt, g_pa, epsilon_mode="symmetric") == pytest.approx(
        expected_vf_sym, rel=1e-9
    )

    # Verify John K. Bennett PoF #615 worked example (cr=7.5", ct=2.5", b=3", m=4.285")
    bennett_fin = FinCandidate(
        cross_section=FinCrossSection.SQUARE,
        root_chord=7.5 * 0.0254,
        tip_chord=2.5 * 0.0254,
        span=3.0 * 0.0254,
        sweep_angle_deg=math.degrees(math.atan2(4.285, 3.0)),
        thickness=0.125 * 0.0254,
    )
    b_cx, b_eps, b_y = compute_fin_flutter_terms(bennett_fin, "swept_centroid")
    assert b_cx / 0.0254 == pytest.approx(4.49375, rel=1e-4)
    assert b_eps == pytest.approx(0.34917, rel=1e-3)
    assert b_y / 6894.757 == pytest.approx(54.88, rel=1e-3)

    # 2. Custom FOS=2.5 is enforced on proposed candidates; report & CSV include FOS & formula
    res_strict = run_fin_optimization(
        synthetic_ork_file,
        tmp_path / "strict_fos",
        config=FinOptimizationConfig(
            max_sims=5,
            mach=0.80,
            altitude_m=alt,
            min_static_margin_cal=1.5,
            min_flutter_sf=2.5,
            fin_shear_modulus_pa=15.0e9,
            dry_run=True,
            export_best_cad=False,
        ),
    )
    for ev in res_strict.evaluations:
        assert ev.stability.flutter_fos is not None
        assert ev.stability.flutter_epsilon is not None
        if ev.sim_index > 1:
            assert ev.stability.feasible
            assert ev.stability.flutter_fos >= 2.5 - 1e-6

    csv_header = res_strict.summary_csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert "flutter_fos" in csv_header
    assert "flutter_epsilon" in csv_header
    md_text = res_strict.report_md_path.read_text(encoding="utf-8")
    assert "V_f >= 2.50" in md_text
    assert "Flutter FOS ($V_f / V$)" in md_text
    assert "Y = 24 * ε * k * P_o / π" in md_text

    # 3. FOS=0 disables flutter constraint
    rocket = parse_ork_file(synthetic_ork_file)
    _ids, _st, comp, orig_fin = resolve_target_fin(rocket, "booster")
    cg_x, cg_src = estimate_cg_from_ork(synthetic_ork_file, "all")
    rep_disabled = evaluate_constraints(
        rocket,
        orig_fin,
        comp,
        candidate_from_fin(orig_fin),
        cg_x,
        cg_src,
        FinOptimizationConfig(mach=4.0, min_static_margin_cal=1.0, min_flutter_sf=0.0),
    )
    assert not any("flutter_speed" in v for v in rep_disabled.violations)

    # 4. CLI editable --min-flutter-fos and --shear-modulus-gpa + validation
    runner = CliRunner()
    cli_out = tmp_path / "cli_flutter"
    res_cli = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "-o",
            str(cli_out),
            "--max-sims",
            "4",
            "--min-sm",
            "1.5",
            "--min-flutter-fos",
            "2.2",
            "--shear-modulus-gpa",
            "20.0",
            "--flutter-epsilon-mode",
            "symmetric",
            "--dry-run",
            "--no-cad",
        ],
    )
    assert res_cli.exit_code == 0, res_cli.output
    assert "Fin Flutter Model (Updated NACA TN 4197" in res_cli.output
    hist = json.loads((cli_out / "optimization_history.json").read_text(encoding="utf-8"))
    assert hist["min_flutter_sf"] == pytest.approx(2.2)
    assert hist["fin_shear_modulus_pa"] == pytest.approx(20.0e9)
    assert hist["flutter_epsilon_mode"] == "symmetric"
    assert "Y = 24 * ε * k * P_o / π" in hist["flutter_formula"]

    assert (
        runner.invoke(
            cli_main,
            ["optimize-fins", str(synthetic_ork_file), "--min-flutter-fos", "-1", "--dry-run"],
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(
            cli_main,
            ["optimize-fins", str(synthetic_ork_file), "--shear-modulus-gpa", "0", "--dry-run"],
        ).exit_code
        != 0
    )


def test_thickness_optimization_and_cli_bounds(synthetic_ork_file: Path, tmp_path: Path) -> None:
    import json

    from ork2cfd.exceptions import Ork2CfdError

    assert "thickness" in ACTIVE_CONTINUOUS_PARAMS

    rocket = parse_ork_file(synthetic_ork_file)
    _ids, _st, comp, base_fin = resolve_target_fin(rocket, "booster")

    with pytest.raises(Ork2CfdError, match="Minimum fin thickness"):
        default_bounds_for_fin(base_fin, comp, FinOptimizationConfig(min_thickness_m=0.0002))
    with pytest.raises(Ork2CfdError, match="Invalid fin thickness bounds"):
        default_bounds_for_fin(
            base_fin,
            comp,
            FinOptimizationConfig(min_thickness_m=0.008, max_thickness_m=0.004),
        )

    # Active thickness with custom [2.0 mm, 6.0 mm] bounds varies thickness and persists in .ork
    opt_dir = tmp_path / "thick_opt"
    res = run_fin_optimization(
        synthetic_ork_file,
        opt_dir,
        config=FinOptimizationConfig(
            max_sims=7,
            active_params=("root_chord", "tip_chord", "span", "sweep_angle_deg", "thickness"),
            min_static_margin_cal=1.5,
            min_thickness_m=0.002,
            max_thickness_m=0.006,
            dry_run=True,
            export_best_cad=False,
        ),
    )
    thicknesses = {round(ev.candidate.thickness, 6) for ev in res.evaluations}
    assert len(thicknesses) >= 2
    for ev in res.evaluations[1:]:
        assert 0.002 - 1e-9 <= ev.candidate.thickness <= 0.006 + 1e-9
    md_text = res.report_md_path.read_text(encoding="utf-8")
    assert "**Fin Thickness Bounds:** `[2.00, 6.00] mm`" in md_text
    assert "**Fixed Fin Thickness:**" not in md_text

    opt_rocket = parse_ork_file(res.optimized_ork_path)
    _, _, _, opt_fin = resolve_target_fin(opt_rocket, "booster")
    assert opt_fin.thickness == pytest.approx(res.best_eval.candidate.thickness, rel=1e-5)

    # CLI custom bounds & explicit lock
    runner = CliRunner()
    cli_custom = tmp_path / "cli_thick_bounds"
    res_bounds = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "-o",
            str(cli_custom),
            "--max-sims",
            "6",
            "--min-sm",
            "1.5",
            "--min-thickness-mm",
            "2.2",
            "--max-thickness-mm",
            "5.5",
            "--dry-run",
            "--no-cad",
        ],
    )
    assert res_bounds.exit_code == 0, res_bounds.output
    hist = json.loads((cli_custom / "optimization_history.json").read_text(encoding="utf-8"))
    assert "thickness" in hist["active_params"]
    assert hist["bounds"]["thickness"] == pytest.approx([0.0022, 0.0055], rel=1e-6)

    cli_locked = tmp_path / "cli_thick_locked"
    res_lock = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "-o",
            str(cli_locked),
            "--max-sims",
            "5",
            "--min-sm",
            "1.5",
            "--lock-params",
            "thickness",
            "--dry-run",
            "--no-cad",
        ],
    )
    assert res_lock.exit_code == 0, res_lock.output
    hist_lock = json.loads((cli_locked / "optimization_history.json").read_text(encoding="utf-8"))
    assert "thickness" in hist_lock["locked_params"]
    assert "Thickness Locked" in " ".join(res_lock.output.split())

    assert (
        runner.invoke(
            cli_main,
            ["optimize-fins", str(synthetic_ork_file), "--min-thickness-mm", "0.2", "--dry-run"],
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(
            cli_main,
            [
                "optimize-fins",
                str(synthetic_ork_file),
                "--min-thickness-mm",
                "4.0",
                "--max-thickness-mm",
                "2.0",
                "--dry-run",
            ],
        ).exit_code
        != 0
    )


def test_wave4_nested_motormount_empty_stage_isolated_target_and_plot(tmp_path: Path) -> None:
    from ork2cfd.optimize.models import SimEvaluation, StabilityReport
    from ork2cfd.optimize.plots import render_optimization_cd_plot

    # 1. Nested <innertube><motormount><motor> inside an .ork with a leading empty <stage>
    xml_template = """<?xml version="1.0" encoding="utf-8"?>
<openrocket version="1.9"><rocket><name>Wave4TwoStage</name><subcomponents>
  <stage><name>EmptyStage</name></stage>
  <stage><name>Sustainer</name><subcomponents>
    <nosecone><name>Nose</name><length>0.30</length><shape>conical</shape>
      <aftradius>0.05</aftradius></nosecone>
    <bodytube><name>S1Body</name><length>0.70</length><radius>0.05</radius>
      <overridemass>3.0</overridemass>
      <subcomponents><trapezoidfinset><name>S1Fins</name><fincount>4</fincount>
        <position type="bottom">0.0</position><rootchord>0.18</rootchord><tipchord>0.06</tipchord>
        <height>0.08</height><sweeplength>0.08</sweeplength><thickness>0.005</thickness>
      </trapezoidfinset></subcomponents></bodytube>
  </subcomponents></stage>
  <stage><name>Booster</name><subcomponents>
    <bodytube><name>S2Body</name><length>0.80</length><radius>0.05</radius>
      <overridemass>2.0</overridemass>
      <subcomponents>
        <trapezoidfinset><name>S2Fins</name><fincount>4</fincount>
          <position type="bottom">0.0</position><rootchord>0.24</rootchord><tipchord>0.09</tipchord>
          <height>0.12</height><sweeplength>0.12</sweeplength><thickness>0.005</thickness>
        </trapezoidfinset>
        {inner_block}
      </subcomponents></bodytube>
  </subcomponents></stage>
</subcomponents></rocket></openrocket>
"""
    no_motor = tmp_path / "no_motor.ork"
    no_motor.write_text(xml_template.format(inner_block=""), encoding="utf-8")
    with_nested_motor = tmp_path / "with_motor.ork"
    with_nested_motor.write_text(
        xml_template.format(
            inner_block=(
                "<innertube><name>MMT</name><length>0.60</length>"
                "<position type='bottom'>0.0</position><subcomponents>"
                "<motormount><overhang>0.02</overhang><motor><diameter>0.075</diameter>"
                "<length>0.55</length></motor></motormount></subcomponents></innertube>"
            )
        ),
        encoding="utf-8",
    )

    cg_bare, src_bare = estimate_cg_from_ork(no_motor, "all")
    cg_motor, src_motor = estimate_cg_from_ork(with_nested_motor, "all")
    assert src_bare == "ork_xml_mass_estimate" and src_motor == "ork_xml_mass_estimate"
    assert cg_motor > cg_bare + 0.15

    # 2. stage_selection="stage_2" combined with target_fin_stage="stage_2" + empty stage write
    cfg = FinOptimizationConfig(
        max_sims=5,
        stage_selection="stage_2",
        target_fin_stage="stage_2",
        min_static_margin_cal=0.5,
        min_flutter_sf=0.0,
        dry_run=True,
        export_best_cad=False,
    )
    res = run_fin_optimization(with_nested_motor, tmp_path / "opt_s2", config=cfg)
    assert len(res.evaluations) == 5
    re_parsed = parse_ork_file(res.optimized_ork_path)
    assert re_parsed.stages[1].components[0].fins[0].root_chord == pytest.approx(
        res.best_eval.candidate.root_chord, rel=1e-5
    )

    # 3. Partial max_thickness_m below baseline fin thickness auto-adjusts min bound safely
    _ids, _st, comp_b, fin_b = resolve_target_fin(re_parsed, "booster")
    bounds_tight = default_bounds_for_fin(
        fin_b,
        comp_b,
        FinOptimizationConfig(max_thickness_m=0.002),
    )
    assert 0.0005 <= bounds_tight.thickness[0] < bounds_tight.thickness[1] <= 0.002 + 1e-9

    # 4. Plot renderer works cleanly with infeasible baseline & overhanging swept planform
    ev_bad = SimEvaluation(
        sim_index=1,
        phase="baseline",
        candidate=FinCandidate(FinCrossSection.SQUARE, 0.20, 0.12, 0.12, 65.0, 0.004),
        stability=StabilityReport(2.0, 1.5, "xml", 8.0, 1.0, 350.0, False),
        cd_total=0.35,
    )
    ev_good = SimEvaluation(
        sim_index=2,
        phase="doe_lhs",
        candidate=FinCandidate(FinCrossSection.SQUARE, 0.22, 0.08, 0.14, -15.0, 0.004),
        stability=StabilityReport(2.0, 1.5, "xml", 8.0, 2.5, 450.0, True),
        cd_total=0.45,
    )
    out_png = render_optimization_cd_plot(
        [ev_bad, ev_good],
        tmp_path / "cd_plot.png",
        rocket_name="TestRkt",
        target_stage_name="Booster",
        min_sm_cal=2.0,
    )
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_manual_bounds_all_params_and_cli_flags(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    import json

    from click.testing import CliRunner

    from ork2cfd.cli import main as cli_main
    from ork2cfd.exceptions import Ork2CfdError
    from ork2cfd.optimize import (
        FinOptimizationConfig,
        default_bounds_for_fin,
        resolve_target_fin,
        run_fin_optimization,
    )
    from ork2cfd.parser import parse_ork_file

    rocket = parse_ork_file(synthetic_ork_file)
    _ids, _st, comp, fin = resolve_target_fin(rocket, "sustainer")

    # 1. Explicit manual overrides on all 5 continuous parameters
    cfg_manual = FinOptimizationConfig(
        min_root_chord_m=0.140,
        max_root_chord_m=0.195,
        min_tip_chord_m=0.050,
        max_tip_chord_m=0.095,
        min_span_m=0.075,
        max_span_m=0.115,
        min_sweep_angle_deg=20.0,
        max_sweep_angle_deg=55.0,
        min_thickness_m=0.0025,
        max_thickness_m=0.0055,
    )
    b = default_bounds_for_fin(fin, comp, cfg_manual)
    assert b.root_chord == pytest.approx((0.140, 0.195))
    assert b.tip_chord == pytest.approx((0.050, 0.095))
    assert b.span == pytest.approx((0.075, 0.115))
    assert b.sweep_angle_deg == pytest.approx((20.0, 55.0))
    assert b.thickness == pytest.approx((0.0025, 0.0055))

    # 2. Invalid manual bounds fail loudly
    with pytest.raises(Ork2CfdError, match="root chord"):
        default_bounds_for_fin(
            fin, comp, FinOptimizationConfig(min_root_chord_m=0.20, max_root_chord_m=0.15)
        )
    with pytest.raises(Ork2CfdError, match="tip chord"):
        default_bounds_for_fin(
            fin, comp, FinOptimizationConfig(min_tip_chord_m=0.18, max_root_chord_m=0.15)
        )

    # 3. End-to-end dry-run optimization obeys all manual bounds & CLI manual bound flags
    opt_cfg = FinOptimizationConfig(
        max_sims=5,
        min_static_margin_cal=0.5,
        min_flutter_sf=0.0,
        min_root_chord_m=0.130,
        max_root_chord_m=0.185,
        min_tip_chord_m=0.045,
        max_tip_chord_m=0.090,
        min_span_m=0.075,
        max_span_m=0.110,
        min_sweep_angle_deg=22.0,
        max_sweep_angle_deg=52.0,
        min_thickness_m=0.0025,
        max_thickness_m=0.0045,
        dry_run=True,
        export_best_cad=False,
    )
    res = run_fin_optimization(synthetic_ork_file, tmp_path / "manual_opt", config=opt_cfg)
    assert res.analytic_preopt is not None
    assert res.analytic_preopt.engine == "ork2cfd_analytic"
    for ev in res.evaluations[1:]:
        c = ev.candidate
        assert 0.130 - 1e-6 <= c.root_chord <= 0.185 + 1e-6
        assert 0.045 - 1e-6 <= c.tip_chord <= 0.090 + 1e-6
        assert 0.075 - 1e-6 <= c.span <= 0.110 + 1e-6
        assert 22.0 - 1e-4 <= c.sweep_angle_deg <= 52.0 + 1e-4
        assert 0.0025 - 1e-6 <= c.thickness <= 0.0045 + 1e-6

    runner = CliRunner()
    cli_out = tmp_path / "cli_bounds"
    cli_res = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "--output",
            str(cli_out),
            "--max-sims",
            "4",
            "--min-sm",
            "0.5",
            "--min-flutter-fos",
            "0",
            "--min-root-mm",
            "135",
            "--max-root-mm",
            "190",
            "--min-tip-mm",
            "50",
            "--max-tip-mm",
            "85",
            "--min-span-mm",
            "80",
            "--max-span-mm",
            "110",
            "--min-sweep-deg",
            "20",
            "--max-sweep-deg",
            "55",
            "--no-analytic-preopt",
            "--dry-run",
            "--no-cad",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    hist = json.loads((cli_out / "optimization_history.json").read_text(encoding="utf-8"))
    assert hist["analytic_preopt"] is None
    assert hist["config_signature"]["min_root_chord_m"] == pytest.approx(0.135)
    assert hist["config_signature"]["use_analytic_preopt"] is False

    bad_cli = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "--min-root-mm",
            "200",
            "--max-root-mm",
            "150",
            "--dry-run",
        ],
    )
    assert bad_cli.exit_code != 0


def test_openrocket_preopt_and_banana29_primary_rocket(tmp_path: Path) -> None:
    import json

    from ork2cfd.optimize import (
        FinOptimizationConfig,
        apply_candidate_to_rocket,
        default_bounds_for_fin,
        detect_openrocket_installation,
        estimate_cg_from_ork,
        find_analytic_optimal_candidate,
        resolve_target_fin,
        run_fin_optimization,
        run_openrocket_preopt,
    )
    from ork2cfd.optimize.constraints import evaluate_constraints
    from ork2cfd.parser import parse_ork_file
    from tests.conftest import MAIN_TEST_ORK

    if not MAIN_TEST_ORK.exists():
        pytest.skip(f"Primary test .ork not found: {MAIN_TEST_ORK}")

    rkt_full = parse_ork_file(MAIN_TEST_ORK)
    assert rkt_full.name == "banana_29_11_26"
    assert rkt_full.stage_count == 2

    rkt_s1 = rkt_full.select_stages("stage_1")
    tids, _st, pcomp, fin = resolve_target_fin(rkt_s1, "sustainer")
    cfg = FinOptimizationConfig(
        max_sims=5,
        stage_selection="stage_1",
        target_fin_stage="sustainer",
        mach=0.80,
        min_static_margin_cal=1.5,
        dry_run=False,
        export_best_cad=False,
    )
    cg_x, cg_src = estimate_cg_from_ork(MAIN_TEST_ORK, "stage_1")
    bounds = default_bounds_for_fin(fin, pcomp, cfg)

    def _ffn(c):
        return evaluate_constraints(
            apply_candidate_to_rocket(rkt_s1, tids, c),
            fin,
            pcomp,
            c,
            cg_x,
            cg_src,
            cfg,
        )

    # 1. Pure-Python fallback multi-variable search always works cleanly
    py_pre = find_analytic_optimal_candidate(rkt_s1, fin, tids, bounds, _ffn, cfg)
    assert py_pre.engine == "ork2cfd_analytic"
    assert py_pre.evaluations >= 50
    assert py_pre.best_cd <= py_pre.baseline_cd + 1e-6
    assert _ffn(py_pre.best_candidate).feasible

    # 2. Headless OpenRocket pre-optimization when OpenRocket JAR + JPype are installed
    jar_path, jvm_path = detect_openrocket_installation()
    or_pre = run_openrocket_preopt(
        MAIN_TEST_ORK, rkt_s1, fin, pcomp, bounds, _ffn, cfg, cg_x, cg_src
    )
    assert _ffn(or_pre.best_candidate).feasible
    if jar_path is not None and jvm_path is not None:
        assert or_pre.engine.startswith("openrocket")
        assert or_pre.fallback_reason is None
        assert or_pre.best_cd <= or_pre.baseline_cd + 1e-6

    # 3. End-to-end optimizer seeds Sim 2 (doe_lhs) with the pre-optimized candidate
    from ork2cfd.optimize.surrogate import estimate_analytic_drag

    def _mock_cfd_eval(
        _sim_idx: int,
        _phase: str,
        cand_rkt,
        _cand,
        _sim_dir: Path,
        ev_cfg: FinOptimizationConfig,
        _hi: bool,
    ):
        cd_tot, cd_f = estimate_analytic_drag(cand_rkt, cand_rkt.all_fins[-1], ev_cfg)
        return cd_tot, cd_f, cd_tot * 100.0, 25.0, 120000

    res = run_fin_optimization(
        MAIN_TEST_ORK,
        tmp_path / "banana29_opt",
        config=cfg,
        evaluator=_mock_cfd_eval,
    )
    assert len(res.evaluations) == 5
    assert res.analytic_preopt is not None
    sim2 = res.evaluations[1]
    assert sim2.phase == "doe_lhs"
    ap_cand = res.analytic_preopt.best_candidate
    assert sim2.candidate.root_chord == pytest.approx(ap_cand.root_chord, abs=1e-5)
    assert sim2.candidate.tip_chord == pytest.approx(ap_cand.tip_chord, abs=1e-5)
    assert sim2.candidate.span == pytest.approx(ap_cand.span, abs=1e-5)
    hist = json.loads(res.history_json_path.read_text(encoding="utf-8"))
    assert hist["analytic_preopt"]["engine"] == res.analytic_preopt.engine
    report_txt = res.report_md_path.read_text(encoding="utf-8")
    assert "Pre-CFD Analytical / OpenRocket Search" in report_txt


def test_max_taper_ratio_constraint_and_cli(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    import json

    rocket = parse_ork_file(synthetic_ork_file)
    _ids, _st, comp, orig_fin = resolve_target_fin(rocket, "booster")
    cg_x, cg_src = estimate_cg_from_ork(synthetic_ork_file, "all")

    high_taper = FinCandidate(
        cross_section=FinCrossSection.SQUARE,
        root_chord=0.20,
        tip_chord=0.14,  # lambda = 0.70 > 0.50
        span=0.10,
        sweep_angle_deg=45.0,
        thickness=0.006,
    )
    rep_fail = evaluate_constraints(
        rocket,
        orig_fin,
        comp,
        high_taper,
        cg_x,
        cg_src,
        FinOptimizationConfig(min_static_margin_cal=1.0, min_flutter_sf=0.0, max_taper_ratio=0.5),
    )
    assert not rep_fail.feasible
    assert any("taper_ratio_exceeds_max" in v for v in rep_fail.violations)

    runner = CliRunner()
    cli_out = tmp_path / "cli_taper"
    res_cli = runner.invoke(
        cli_main,
        [
            "optimize-fins",
            str(synthetic_ork_file),
            "-o",
            str(cli_out),
            "--max-sims",
            "5",
            "--min-sm",
            "1.2",
            "--min-flutter-fos",
            "2.0",
            "--max-taper-ratio",
            "0.5",
            "--dry-run",
            "--no-cad",
        ],
    )
    assert res_cli.exit_code == 0, res_cli.output
    hist = json.loads((cli_out / "optimization_history.json").read_text(encoding="utf-8"))
    assert hist["max_taper_ratio"] == pytest.approx(0.5)
    for ev in hist["evaluations"][1:]:
        c = ev["candidate"]
        assert c["tip_chord"] / c["root_chord"] <= 0.5001
        assert ev["stability"]["feasible"] is True
        assert ev["stability"]["flutter_fos"] >= 2.0 - 1e-3


def test_overhang_diagnostics_profile_verify_and_multistage_sm(
    synthetic_ork_file: Path,
    tmp_path: Path,
) -> None:
    import json

    rocket = parse_ork_file(synthetic_ork_file)
    _ids, _st, comp, orig_fin = resolve_target_fin(rocket, "booster")
    cg_x, cg_src = estimate_cg_from_ork(synthetic_ork_file, "all")

    # Overhang = span*tan(70) + tip - root = 100*2.747 + 100 - 150 = +224.7 mm > 50 mm
    overhanging = FinCandidate(
        cross_section=FinCrossSection.SQUARE,
        root_chord=0.15,
        tip_chord=0.10,
        span=0.10,
        sweep_angle_deg=70.0,
        thickness=0.006,
    )
    rep_ov = evaluate_constraints(
        rocket,
        orig_fin,
        comp,
        overhanging,
        cg_x,
        cg_src,
        FinOptimizationConfig(
            min_static_margin_cal=0.5,
            min_flutter_sf=0.0,
            max_aft_overhang_m=0.05,
        ),
    )
    assert not rep_ov.feasible
    assert any("aft_overhang_exceeds_max" in v for v in rep_ov.violations)

    # Mach-cone diagnostics at Mach 1.75 (acos(1/1.75) = 55.15 deg)
    sub_le = compute_mach_cone_diagnostics(1.75, 68.0)
    assert sub_le.mach_cone_sweep_deg == pytest.approx(55.15, abs=0.02)
    assert sub_le.is_subsonic_leading_edge is True
    assert sub_le.normal_mach < 1.0

    sup_le = compute_mach_cone_diagnostics(1.75, 40.0)
    assert sup_le.is_subsonic_leading_edge is False
    assert sup_le.normal_mach > 1.0

    # G_E sensitivity decreases strictly monotonically as G_E increases
    sens = compute_flutter_thickness_sensitivity(
        overhanging, mach=1.75, altitude_m=4000.0, target_fos=2.0
    )
    assert [s.shear_modulus_gpa for s in sens] == [15.0, 12.0, 8.0, 5.3]
    assert (
        sens[0].required_thickness_mm
        < sens[1].required_thickness_mm
        < sens[2].required_thickness_mm
        < sens[3].required_thickness_mm
    )

    # Multi-stage Stage 1 opt with verify_cross_sections + coupled full-stack SM audit
    sample_947 = Path("sample orks/finalfinal947.ork")
    target_ork = sample_947 if sample_947.exists() else synthetic_ork_file
    stage_sel = "stage_1" if sample_947.exists() else "all"

    def _mock_eval(sim_idx, phase, _rocket, cand, _sim_dir, _cfg, high_fidelity):
        cs_pen = 0.0 if cand.cross_section == FinCrossSection.AIRFOIL else 0.05
        cd = 0.45 + cs_pen + 0.1 * cand.span
        return cd, 0.10 + cs_pen, cd * 500.0, 25.0, 150000

    out_vp = tmp_path / "verify_profiles_opt"
    cfg_vp = FinOptimizationConfig(
        max_sims=10,
        stage_selection=stage_sel,
        target_fin_stage="sustainer",
        mach=1.75,
        altitude_m=4000.0,
        min_static_margin_cal=1.5,
        min_flutter_sf=2.0,
        max_taper_ratio=0.5,
        max_aft_overhang_m=0.20,
        verify_final=True,
        verify_cross_sections=(FinCrossSection.DOUBLE_WEDGE, FinCrossSection.AIRFOIL),
        export_best_cad=False,
    )
    res_vp = run_fin_optimization(target_ork, out_vp, config=cfg_vp, evaluator=_mock_eval)
    assert len(res_vp.evaluations) == 10
    vp_phases = [e.phase for e in res_vp.evaluations]
    assert vp_phases.count("verify_profile") == 2
    assert res_vp.best_eval.candidate.cross_section == FinCrossSection.AIRFOIL
    if sample_947.exists():
        assert res_vp.coupled_full_stack_sm_cal is not None
    md_text = res_vp.report_md_path.read_text(encoding="utf-8")
    assert "Supersonic Leading-Edge Mach-Cone Diagnostic" in md_text
    assert "Composite Shear Modulus ($G_E$) Thickness Sizing" in md_text
    hist_vp = json.loads(res_vp.history_json_path.read_text(encoding="utf-8"))
    assert hist_vp["max_aft_overhang_m"] == pytest.approx(0.20)
    assert hist_vp["verify_cross_sections"] == ["double_wedge", "airfoil"]


