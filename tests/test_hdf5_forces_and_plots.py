"""Unit tests for regime-aware Mach plot scaling and HDF5 boundary force decomposition."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from ork2cfd.ansys.hdf5_forces import extract_hdf5_force_decomposition
from ork2cfd.ansys.post_plots import compute_mach_plot_range_and_levels
from ork2cfd.cli import main as cli_main


def test_compute_mach_plot_range_and_levels_by_regime() -> None:
    vals_sup = np.array([0.1, 1.25, 1.75, 1.95])
    vmin_s, vmax_s, lvls_s, ext_s = compute_mach_plot_range_and_levels(1.75, vals_sup)
    assert vmin_s > 0.0
    assert vmax_s >= 2.0
    assert ext_s == "min"
    assert all(vmin_s < lv < vmax_s and abs(lv - 1.75) >= 0.04 for lv in lvls_s)

    vals_tr = np.array([0.4, 1.0, 1.25, 1.44])
    vmin_t, vmax_t, lvls_t, _ = compute_mach_plot_range_and_levels(1.25, vals_tr)
    assert vmin_t > 0.5
    assert all(abs(lv - 1.25) >= 0.04 for lv in lvls_t)

    vals_sub = np.array([0.2, 0.72, 0.80, 0.90])
    vmin_b, vmax_b, lvls_b, _ = compute_mach_plot_range_and_levels(0.80, vals_sub)
    assert vmin_b < 0.80 < vmax_b
    assert all(abs(lv - 0.80) >= 0.04 for lv in lvls_b)


def _write_synthetic_hdf5_case(
    out_dir: Path,
    *,
    shear_multiplier: float,
) -> tuple[Path, Path]:
    cas_p = out_dir / "Rocket.cas.h5"
    dat_p = out_dir / "Rocket.dat.h5"

    # Build 6 triangular wall faces on 1 hexahedral/poly fluid cell at centroid x=3.0, y=0.5, z=0.0:
    # Faces 1..2: rocket_body (x ~ 2.0), outward +x normal area = 0.02 m^2 -> Ax = +0.02
    # Faces 3..4: rocket_fins (stage 1 around x=2.2, Ax = +0.01)
    # Faces 5..6: rocket_fins (stage 2 around x=4.3, Ax = +0.03)
    # Plus 2 symmetry faces (7..8) for post_plots extraction
    coords = np.array(
        [
            [2.0, 0.0, 0.0],
            [2.0, 0.2, 0.0],
            [2.0, 0.0, 0.2],
            [2.2, 0.1, 0.0],
            [2.2, 0.2, 0.0],
            [2.2, 0.1, 0.1],
            [4.3, 0.1, 0.0],
            [4.3, 0.3, 0.0],
            [4.3, 0.1, 0.3],
            [1.0, 0.4, 0.0],
            [5.0, 0.4, 0.0],
            [3.0, 1.4, 0.0],
            [2.5, 0.9, 0.0],
            [4.5, 1.2, 0.0],
            [1.2, 1.1, 0.0],
        ],
        dtype=np.float64,
    )
    face_nodes = np.array(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 10, 12, 13, 11, 12, 14, 10, 13, 15],
        dtype=np.int32,
    )
    nnodes = np.full(7, 3, dtype=np.int32)
    c0 = np.ones(7, dtype=np.int32)
    c1 = np.zeros(7, dtype=np.int32)

    with h5py.File(cas_p, "w") as fc:
        fc.create_dataset("meshes/1/nodes/coords/1", data=coords)
        fn = fc.create_group("meshes/1/faces/nodes/1")
        fn.create_dataset("nnodes", data=nnodes)
        fn.create_dataset("nodes", data=face_nodes)
        fc.create_dataset("meshes/1/faces/c0/1", data=c0)
        fc.create_dataset("meshes/1/faces/c1/1", data=c1)
        cz = fc.create_group("meshes/1/cells/zoneTopology")
        cz.create_dataset("maxId", data=np.array([1], dtype=np.int32))
        fz = fc.create_group("meshes/1/faces/zoneTopology")
        fz.create_dataset("name", data=np.array([b"rocket_body;rocket_fins;symmetry_wall"]))
        fz.create_dataset("id", data=np.array([1, 2, 3], dtype=np.int32))
        fz.create_dataset("minId", data=np.array([1, 2, 4], dtype=np.int32))
        fz.create_dataset("maxId", data=np.array([1, 3, 7], dtype=np.int32))
        fz.create_dataset("zoneType", data=np.array([3, 3, 7], dtype=np.int32))

    # Viscous shear per wall face: [0.5, 0.25, 0.75] * shear_multiplier
    ws_arr = np.zeros((7, 3), dtype=np.float64)
    ws_arr[0, 0] = 0.5 * shear_multiplier
    ws_arr[1, 0] = 0.25 * shear_multiplier
    ws_arr[2, 0] = 0.75 * shear_multiplier

    with h5py.File(dat_p, "w") as fd:
        fg = fd.create_group("results/1/phase-1/faces")
        for fname, min_id, max_id, arr in [
            ("SV_P", 1, 7, np.array([100.0, 200.0, 100.0, 0.0, 5.0, -5.0, 2.0], dtype=np.float64)),
            ("SV_WALL_SHEAR", 1, 7, ws_arr),
            ("SV_U", 1, 7, np.array([250.0, 250.0, 250.0, 270.0, 275.0, 265.0, 272.0])),
            ("SV_V", 1, 7, np.array([0.0, 0.0, 0.0, 2.0, -1.0, 1.0, 0.5])),
            ("SV_W", 1, 7, np.zeros(7, dtype=np.float64)),
            ("SV_T", 1, 7, np.array([285.0, 285.0, 285.0, 284.0, 286.0, 283.0, 285.0])),
        ]:
            ds = fg.create_dataset(f"{fname}/1", data=arr)
            ds.attrs["minId"] = np.array([min_id], dtype=np.int32)
            ds.attrs["maxId"] = np.array([max_id], dtype=np.int32)

        rg = fd.create_group("results/residuals/phase-1/continuity")
        rg.create_dataset("iterations", data=np.array([1, 2, 3], dtype=np.int32))
        rg.create_dataset("data", data=np.array([[1e-1], [1e-3], [1e-5]], dtype=np.float64))

    # Note orientation helper uses dot(area_vec, fcent - c0_cent) >= 0 so both outward signs
    # align consistently across wall faces regardless of fluid cell interior placement.
    return cas_p, dat_p


@pytest.mark.parametrize("shear_sign_in", [1.0, -1.0])
def test_hdf5_force_decomposition_sign_and_stage_split(
    tmp_path: Path,
    shear_sign_in: float,
) -> None:
    cas_p, dat_p = _write_synthetic_hdf5_case(tmp_path, shear_multiplier=shear_sign_in)
    # Run without summary first with known q_dyn=100, s_ref=0.1, sym=2.0
    decomp = extract_hdf5_force_decomposition(
        cas_p,
        dat_p,
        s_ref_m2=0.1,
        q_dyn_pa=100.0,
        sym_factor=2.0,
    )
    assert decomp.shear_sign == pytest.approx(shear_sign_in)
    assert len(decomp.zones) == 2
    # Fin gap between x=2.2 and x=4.3 (> 0.20 m) must auto-split into 2 stages
    assert [z.zone for z in decomp.stage_fin_splits] == [
        "rocket_fins_stage_1",
        "rocket_fins_stage_2",
    ]
    fins_zone = next(z for z in decomp.zones if z.zone == "rocket_fins")
    assert sum(s.force_total_n for s in decomp.stage_fin_splits) == pytest.approx(
        fins_zone.force_total_n
    )
    assert sum(s.force_viscous_n for s in decomp.stage_fin_splits) == pytest.approx(
        fins_zone.force_viscous_n
    )

    # Now write cfd_summary.json matching exact total and invoke `ork2cfd post` CLI
    summary = {
        "stem": "Rocket",
        "altitude_m": 500.0,
        "sym_factor": 2.0,
        "s_ref_m2": 0.1,
        "runs": [
            {
                "mach": 0.80,
                "total_cd": decomp.total_cd,
                "total_drag_n": decomp.total_drag_n,
                "zones": [
                    {"zone": z.zone, "cd": z.cd_total, "drag_force_n": z.force_total_n}
                    for z in decomp.zones
                ],
            }
        ],
    }
    (tmp_path / "cfd_summary.json").write_text(json.dumps(summary), encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(cli_main, ["post", str(tmp_path)])
    assert res.exit_code == 0, res.output
    split_json = tmp_path / "hdf5_force_split.json"
    assert split_json.exists()
    parsed = json.loads(split_json.read_text(encoding="utf-8"))
    assert parsed["reconciliation_err_pct"] == pytest.approx(0.0, abs=1e-2)
