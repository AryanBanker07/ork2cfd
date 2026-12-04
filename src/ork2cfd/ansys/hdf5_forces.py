"""Boundary pressure/viscous force decomposition and stage fin splitting from Fluent HDF5."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from ..physics.atmosphere import compute_atmosphere
from .post_plots import (
    _compute_face_centroids,
    _find_case_and_data,
    _read_boundary_field,
    _read_zone_topology,
)


@dataclass(frozen=True)
class ZoneForceSplit:
    """Pressure and viscous drag force breakdown on one boundary zone or fin stage."""

    zone: str
    cd_total: float
    cd_pressure: float
    cd_viscous: float
    force_total_n: float
    force_pressure_n: float
    force_viscous_n: float
    area_m2: float

    def to_dict(self) -> dict[str, object]:
        """Serialize force split to a JSON-safe dictionary."""
        return {
            "zone": self.zone,
            "cd_total": round(self.cd_total, 6),
            "cd_pressure": round(self.cd_pressure, 6),
            "cd_viscous": round(self.cd_viscous, 6),
            "force_total_n": round(self.force_total_n, 4),
            "force_pressure_n": round(self.force_pressure_n, 4),
            "force_viscous_n": round(self.force_viscous_n, 4),
            "area_m2": round(self.area_m2, 6),
        }


@dataclass(frozen=True)
class Hdf5ForceDecomposition:
    """Complete reconciled boundary force breakdown extracted from Fluent `.cas.h5`/`.dat.h5`."""

    case_file: str
    data_file: str
    s_ref_m2: float
    q_dyn_pa: float
    sym_factor: float
    shear_sign: float
    zones: tuple[ZoneForceSplit, ...]
    stage_fin_splits: tuple[ZoneForceSplit, ...]
    total_cd: float
    total_drag_n: float
    summary_cd: float | None = None
    reconciliation_err_pct: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize full HDF5 force decomposition to a JSON-safe dictionary."""
        return {
            "case_file": self.case_file,
            "data_file": self.data_file,
            "s_ref_m2": round(self.s_ref_m2, 8),
            "q_dyn_pa": round(self.q_dyn_pa, 3),
            "sym_factor": round(self.sym_factor, 4),
            "shear_sign": float(self.shear_sign),
            "total_cd": round(self.total_cd, 6),
            "total_drag_n": round(self.total_drag_n, 4),
            "summary_cd": round(self.summary_cd, 6) if self.summary_cd is not None else None,
            "reconciliation_err_pct": (
                round(self.reconciliation_err_pct, 4)
                if self.reconciliation_err_pct is not None
                else None
            ),
            "zones": [z.to_dict() for z in self.zones],
            "stage_fin_splits": [z.to_dict() for z in self.stage_fin_splits],
        }


def _first_numeric_dataset(grp: h5py.Group):
    key = sorted(grp.keys(), key=lambda k: int(k) if k.isdigit() else 0)[0]
    return grp[key]


def _compute_cell_centroids(
    cas: h5py.File,
    fcent_all: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fluid cell centroids and return `(cell_centroids, face_c0)`."""
    c0_ds = _first_numeric_dataset(cas["meshes/1/faces/c0"])
    c0 = c0_ds[:].astype(np.int64) - 1
    c1_grp = cas.get("meshes/1/faces/c1", None)
    c1 = _first_numeric_dataset(c1_grp)[:].astype(np.int64) - 1 if c1_grp is not None else None

    zt_cells = cas["meshes/1/cells/zoneTopology"]
    ncells = int(np.max(zt_cells["maxId"][:]))
    ccent = np.zeros((ncells, 3), dtype=np.float64)
    ccnt = np.zeros(ncells, dtype=np.int32)

    v0 = (c0 >= 0) & (c0 < ncells)
    np.add.at(ccent, c0[v0], fcent_all[v0])
    np.add.at(ccnt, c0[v0], 1)
    if c1 is not None:
        n_c1 = min(len(c1), len(fcent_all))
        v1 = (c1[:n_c1] >= 0) & (c1[:n_c1] < ncells)
        idx1 = np.nonzero(v1)[0]
        if idx1.size > 0:
            np.add.at(ccent, c1[idx1], fcent_all[idx1])
            np.add.at(ccnt, c1[idx1], 1)
    ccent /= np.maximum(ccnt[:, None], 1)
    return ccent, c0


def _face_outward_area_vectors(
    coords: np.ndarray,
    nnodes: np.ndarray,
    nodes_flat,
    offsets: np.ndarray,
    fcent_all: np.ndarray,
    ccent: np.ndarray,
    c0: np.ndarray,
    lo_id: int,
    hi_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(ax_outward, face_area_mag)` for 1-based faces `[lo_id..hi_id]`."""
    count = hi_id - lo_id + 1
    ax_out = np.zeros(count, dtype=np.float64)
    areas = np.zeros(count, dtype=np.float64)
    ncells = len(ccent)

    for k, fi in enumerate(range(lo_id - 1, hi_id)):
        s0, s1 = int(offsets[fi]), int(offsets[fi + 1])
        node_ids = nodes_flat[s0:s1].astype(np.int64) - 1
        pts = coords[node_ids]
        if len(pts) < 3:
            continue
        p0 = pts[0]
        cross_vecs = np.cross(pts[1:-1] - p0, pts[2:] - p0)
        area_vec = 0.5 * np.sum(cross_vecs, axis=0)
        cell_idx = int(c0[fi]) if fi < len(c0) else -1
        if 0 <= cell_idx < ncells and np.dot(area_vec, fcent_all[fi] - ccent[cell_idx]) < 0.0:
            area_vec = -area_vec
        ax_out[k] = float(area_vec[0])
        areas[k] = float(np.linalg.norm(area_vec))
    return ax_out, areas


def extract_hdf5_force_decomposition(
    case_path: Path,
    data_path: Path,
    *,
    summary_json: Path | None = None,
    s_ref_m2: float | None = None,
    q_dyn_pa: float | None = None,
    sym_factor: float | None = None,
    stage_split_x_m: float | None = None,
) -> Hdf5ForceDecomposition:
    """Extract pressure vs viscous zone drag and per-stage fin splits from Fluent HDF5."""
    summary_data: dict | None = None
    summary_file = summary_json or (case_path.parent / "cfd_summary.json")
    if summary_file.is_file():
        try:
            loaded = json.loads(summary_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                summary_data = loaded
        except (OSError, json.JSONDecodeError):
            summary_data = None

    eff_sym = float(sym_factor) if sym_factor is not None else float(
        (summary_data or {}).get("sym_factor", 1.0)
    )
    eff_sref = float(s_ref_m2) if s_ref_m2 is not None else float(
        (summary_data or {}).get("s_ref_m2", 1.0)
    )
    summary_cd: float | None = None
    summary_zones: list[dict] = []
    if summary_data and summary_data.get("runs"):
        run0 = summary_data["runs"][0]
        if run0.get("total_cd") is not None:
            summary_cd = float(run0["total_cd"])
        summary_zones = list(run0.get("zones") or [])
        if q_dyn_pa is None:
            if (
                run0.get("total_drag_n") is not None
                and run0.get("total_cd") not in (None, 0.0)
                and eff_sref > 0.0
            ):
                q_dyn_pa = abs(float(run0["total_drag_n"]) / (float(run0["total_cd"]) * eff_sref))
            elif run0.get("velocity_m_s") is not None:
                alt = float(summary_data.get("altitude_m", 0.0))
                rho = compute_atmosphere(alt).density_kg_m3
                vel = float(run0["velocity_m_s"])
                q_dyn_pa = 0.5 * rho * vel * vel
            elif run0.get("mach") is not None:
                alt = float(summary_data.get("altitude_m", 0.0))
                atmo = compute_atmosphere(alt)
                vel = float(run0["mach"]) * atmo.speed_of_sound_m_s
                q_dyn_pa = 0.5 * atmo.density_kg_m3 * vel * vel

    eff_q = max(float(q_dyn_pa) if q_dyn_pa is not None else 1.0, 1e-9)
    denom = max(eff_q * max(eff_sref, 1e-12), 1e-12)

    raw_zones: dict[str, dict[str, float]] = {}
    fin_face_x_all: list[np.ndarray] = []
    fin_fp_all: list[np.ndarray] = []
    fin_fv_raw_all: list[np.ndarray] = []
    fin_area_all: list[np.ndarray] = []

    with h5py.File(case_path, "r") as cas, h5py.File(data_path, "r") as dat:
        if "results/1/phase-1/faces/SV_WALL_SHEAR" not in dat:
            raise ValueError(
                f"HDF5 data file '{data_path.name}' does not contain boundary SV_WALL_SHEAR."
            )
        if "results/1/phase-1/faces/SV_P" not in dat:
            raise ValueError(
                f"HDF5 data file '{data_path.name}' does not contain boundary SV_P."
            )

        coords = _first_numeric_dataset(cas["meshes/1/nodes/coords"])[:]
        fn_ds = _first_numeric_dataset(cas["meshes/1/faces/nodes"])
        nnodes = fn_ds["nnodes"][:]
        nodes_flat = fn_ds["nodes"]
        offsets = np.empty(len(nnodes) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(nnodes, out=offsets[1:])

        zones_meta = _read_zone_topology(cas)
        n_total_faces = len(nnodes)
        fcent_all = _compute_face_centroids(cas, 1, n_total_faces)
        ccent, c0 = _compute_cell_centroids(cas, fcent_all)

        for z in zones_meta:
            zlow = z["name"].lower()
            is_wall = z["zone_type"] == 3 or zlow.startswith("rocket_")
            if not is_wall:
                continue
            lo, hi = z["min_id"], z["max_id"]
            p_face = _read_boundary_field(dat, "SV_P", lo, hi)
            ws = _read_boundary_field(dat, "SV_WALL_SHEAR", lo, hi)
            if p_face is None or ws is None or ws.ndim != 2 or ws.shape[1] < 1:
                continue

            ax_out, areas = _face_outward_area_vectors(
                coords, nnodes, nodes_flat, offsets, fcent_all, ccent, c0, lo, hi
            )
            fp_arr = p_face * ax_out * eff_sym
            fv_raw_arr = ws[:, 0] * eff_sym
            area_arr = areas * eff_sym

            canon = next(
                (
                    str(sz["zone"])
                    for sz in summary_zones
                    if str(sz.get("zone", "")).lower() in zlow
                ),
                z["name"],
            )
            acc = raw_zones.setdefault(
                canon, {"fp_n": 0.0, "fv_raw_n": 0.0, "area_m2": 0.0}
            )
            acc["fp_n"] += float(np.sum(fp_arr))
            acc["fv_raw_n"] += float(np.sum(fv_raw_arr))
            acc["area_m2"] += float(np.sum(area_arr))

            if "fin" in zlow:
                fin_face_x_all.append(fcent_all[lo - 1 : hi, 0])
                fin_fp_all.append(fp_arr)
                fin_fv_raw_all.append(fv_raw_arr)
                fin_area_all.append(area_arr)

    if not raw_zones:
        raise ValueError(
            f"No rocket wall zones with SV_P + SV_WALL_SHEAR found in {case_path.name}."
        )

    tot_fp = sum(v["fp_n"] for v in raw_zones.values())
    tot_fv_raw = sum(v["fv_raw_n"] for v in raw_zones.values())
    if summary_cd is not None:
        err_pos = abs(((tot_fp + tot_fv_raw) / denom) - summary_cd)
        err_neg = abs(((tot_fp - tot_fv_raw) / denom) - summary_cd)
        shear_sign = 1.0 if err_pos <= err_neg else -1.0
    else:
        shear_sign = 1.0 if tot_fv_raw >= 0.0 else -1.0

    zone_splits: list[ZoneForceSplit] = []
    for zname, vals in raw_zones.items():
        fp_n = vals["fp_n"]
        fv_n = shear_sign * vals["fv_raw_n"]
        ft_n = fp_n + fv_n
        zone_splits.append(
            ZoneForceSplit(
                zone=zname,
                cd_total=ft_n / denom,
                cd_pressure=fp_n / denom,
                cd_viscous=fv_n / denom,
                force_total_n=ft_n,
                force_pressure_n=fp_n,
                force_viscous_n=fv_n,
                area_m2=vals["area_m2"],
            )
        )

    stage_fin_splits: list[ZoneForceSplit] = []
    if fin_face_x_all:
        fx = np.concatenate(fin_face_x_all)
        ffp = np.concatenate(fin_fp_all)
        ffv = shear_sign * np.concatenate(fin_fv_raw_all)
        farea = np.concatenate(fin_area_all)

        groups: list[tuple[str, np.ndarray]] = []
        if stage_split_x_m is not None:
            m1 = fx < float(stage_split_x_m)
            if np.any(m1) and np.any(~m1):
                groups = [("rocket_fins_stage_1", m1), ("rocket_fins_stage_2", ~m1)]
        else:
            order = np.argsort(fx)
            fx_s = fx[order]
            breaks = np.where(np.diff(fx_s) > 0.20)[0] + 1
            if len(breaks) >= 1:
                for st_i, idx_grp in enumerate(np.split(order, breaks), start=1):
                    mask = np.zeros(len(fx), dtype=bool)
                    mask[idx_grp] = True
                    groups.append((f"rocket_fins_stage_{st_i}", mask))

        for gname, gmask in groups:
            gfp = float(np.sum(ffp[gmask]))
            gfv = float(np.sum(ffv[gmask]))
            gft = gfp + gfv
            stage_fin_splits.append(
                ZoneForceSplit(
                    zone=gname,
                    cd_total=gft / denom,
                    cd_pressure=gfp / denom,
                    cd_viscous=gfv / denom,
                    force_total_n=gft,
                    force_pressure_n=gfp,
                    force_viscous_n=gfv,
                    area_m2=float(np.sum(farea[gmask])),
                )
            )

    total_drag_n = sum(z.force_total_n for z in zone_splits)
    total_cd = total_drag_n / denom
    rec_err: float | None = None
    if summary_cd is not None and abs(summary_cd) > 1e-12:
        rec_err = abs(total_cd - summary_cd) / abs(summary_cd) * 100.0

    return Hdf5ForceDecomposition(
        case_file=case_path.name,
        data_file=data_path.name,
        s_ref_m2=eff_sref,
        q_dyn_pa=eff_q,
        sym_factor=eff_sym,
        shear_sign=shear_sign,
        zones=tuple(zone_splits),
        stage_fin_splits=tuple(stage_fin_splits),
        total_cd=total_cd,
        total_drag_n=total_drag_n,
        summary_cd=summary_cd,
        reconciliation_err_pct=rec_err,
    )


def extract_directory_force_decomposition(
    output_dir: Path,
    *,
    stage_split_x_m: float | None = None,
) -> Hdf5ForceDecomposition:
    """Locate `.cas.h5`/`.dat.h5` in `output_dir` and return its HDF5 force decomposition."""
    out_dir = Path(output_dir).resolve()
    cas_path, data_path = _find_case_and_data(out_dir)
    return extract_hdf5_force_decomposition(
        cas_path,
        data_path,
        summary_json=out_dir / "cfd_summary.json",
        stage_split_x_m=stage_split_x_m,
    )
