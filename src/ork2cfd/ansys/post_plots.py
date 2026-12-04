"""Generate Mach, Static Pressure, Velocity + Streamlines, and Residual PNGs from Fluent HDF5."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import h5py
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from scipy.interpolate import LinearNDInterpolator

GAMMA_AIR = 1.4
R_AIR = 287.058


def compute_mach_plot_range_and_levels(
    mach_inf: float,
    values: np.ndarray,
) -> tuple[float, float, list[float], str]:
    """Return regime-aware (vmin, vmax, iso_levels, extend) for Mach contour plots.

    Keeps the colorbar focused around physical shock and expansion gradients
    rather than collapsing supersonic fields into a narrow uniform orange band,
    and avoids placing an iso-contour directly on the freestream plateau.
    """
    m_inf = float(mach_inf)
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr) & (arr >= 0.0)]
    p995 = float(np.percentile(finite, 99.5)) if finite.size > 0 else m_inf + 0.25

    if m_inf >= 1.35:
        vmin = round(max(0.0, m_inf - 0.65), 2)
        vmax = round(max(m_inf + 0.30, p995), 2)
        extend = "min" if vmin > 0.0 else "neither"
        raw_levels = [1.00, m_inf - 0.30, m_inf - 0.10, m_inf + 0.05, m_inf + 0.17]
    elif m_inf >= 0.95:
        vmin = round(max(0.0, m_inf - 0.45), 2)
        vmax = round(max(m_inf + 0.25, p995), 2)
        extend = "min" if vmin > 0.0 else "neither"
        raw_levels = [1.00, m_inf - 0.10, m_inf + 0.07, m_inf + 0.17]
    else:
        vmin = round(max(0.0, m_inf - 0.35), 2)
        vmax = round(max(m_inf + 0.15, p995), 2)
        extend = "min" if vmin > 0.0 else "neither"
        raw_levels = [m_inf - 0.15, m_inf - 0.05, m_inf + 0.05]

    if vmax <= vmin + 0.05:
        vmax = round(vmin + 0.20, 2)

    levels = sorted(
        {
            round(float(lv), 2)
            for lv in raw_levels
            if (vmin + 0.03) < lv < (vmax - 0.03) and abs(lv - m_inf) >= 0.04
        }
    )
    return vmin, vmax, levels, extend


def _find_case_and_data(output_dir: Path) -> tuple[Path, Path]:
    cas_files = sorted(output_dir.glob("*.cas.h5"))
    dat_files = sorted(output_dir.glob("*.dat.h5"))
    if not cas_files or not dat_files:
        raise FileNotFoundError(f"No .cas.h5 / .dat.h5 found in {output_dir}")
    # Prefer matching stems
    dat_by_stem = {p.name[:-7]: p for p in dat_files}
    for cas in cas_files:
        stem = cas.name[:-7]
        if stem in dat_by_stem:
            return cas, dat_by_stem[stem]
    return cas_files[0], dat_files[0]


def _read_zone_topology(cas: h5py.File) -> list[dict]:
    zt = cas["meshes/1/faces/zoneTopology"]
    raw_names = zt["name"][0]
    names = (raw_names.decode() if isinstance(raw_names, bytes) else str(raw_names)).split(";")
    zones = []
    for name, zid, lo, hi, ztype in zip(
        names, zt["id"][:], zt["minId"][:], zt["maxId"][:], zt["zoneType"][:], strict=False
    ):
        zones.append(
            {
                "name": name,
                "id": int(zid),
                "min_id": int(lo),
                "max_id": int(hi),
                "zone_type": int(ztype),
            }
        )
    return zones


def _compute_face_centroids(
    cas: h5py.File,
    lo_id: int,
    hi_id: int,
) -> np.ndarray:
    """Compute (N, 3) face centroids for 1-based face IDs [lo_id..hi_id]."""
    coords_grp = cas["meshes/1/nodes/coords"]
    coords_key = sorted(coords_grp.keys(), key=lambda k: int(k) if k.isdigit() else 0)[0]
    coords = coords_grp[coords_key][:]  # (N_nodes, 3)

    fn_grp = cas["meshes/1/faces/nodes"]
    fn_key = sorted(fn_grp.keys(), key=lambda k: int(k) if k.isdigit() else 0)[0]
    nnodes = fn_grp[fn_key]["nnodes"][:]  # (N_faces,)
    nodes_flat = fn_grp[fn_key]["nodes"]

    offsets = np.empty(len(nnodes) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(nnodes, out=offsets[1:])

    start_idx = lo_id - 1
    end_idx = hi_id
    slice_start = int(offsets[start_idx])
    slice_end = int(offsets[end_idx])
    sub_nodes = nodes_flat[slice_start:slice_end].astype(np.int64) - 1  # 0-based node indices
    sub_counts = nnodes[start_idx:end_idx].astype(np.int64)

    pts = coords[sub_nodes]  # (total_verts, 3)
    local_starts = np.empty(len(sub_counts), dtype=np.int64)
    local_starts[0] = 0
    if len(sub_counts) > 1:
        np.cumsum(sub_counts[:-1], out=local_starts[1:])

    sums = np.add.reduceat(pts, local_starts, axis=0)
    return sums / sub_counts[:, None]


def _read_boundary_field(
    dat: h5py.File, field_name: str, lo_id: int, hi_id: int
) -> np.ndarray | None:
    path = f"results/1/phase-1/faces/{field_name}"
    if path not in dat:
        return None
    grp = dat[path]
    for ds_key in grp:
        ds = grp[ds_key]
        ds_min = int(ds.attrs["minId"][0])
        ds_max = int(ds.attrs["maxId"][0])
        if lo_id >= ds_min and hi_id <= ds_max:
            return ds[lo_id - ds_min : hi_id - ds_min + 1].astype(np.float64)
    return None


def _read_residuals(dat: h5py.File) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    res_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    root = "results/residuals/phase-1"
    if root not in dat:
        return res_out
    for name, grp in dat[root].items():
        if "iterations" in grp and "data" in grp:
            iters = grp["iterations"][:]
            vals = grp["data"][:, 0]
            if len(iters) > 0:
                res_out[name] = (iters, vals)
    return res_out


def _extract_symmetry_plane(cas: h5py.File, dat: h5py.File) -> dict:
    zones = _read_zone_topology(cas)
    sym_zones = [z for z in zones if "symmetry" in z["name"].lower() or z["zone_type"] == 7]
    if not sym_zones:
        raise ValueError("No symmetry plane zone found in .cas.h5")

    # Collect all symmetry faces and pick the cleanest planar half (z ≈ 0 or y ≈ 0)
    all_pts = []
    all_u, all_v, all_w, all_p, all_t = [], [], [], [], []
    for sz in sym_zones:
        lo, hi = sz["min_id"], sz["max_id"]
        pts = _compute_face_centroids(cas, lo, hi)
        u = _read_boundary_field(dat, "SV_U", lo, hi)
        v = _read_boundary_field(dat, "SV_V", lo, hi)
        w = _read_boundary_field(dat, "SV_W", lo, hi)
        p = _read_boundary_field(dat, "SV_P", lo, hi)
        t = _read_boundary_field(dat, "SV_T", lo, hi)
        if u is None or v is None or w is None or p is None:
            continue
        all_pts.append(pts)
        all_u.append(u)
        all_v.append(v)
        all_w.append(w)
        all_p.append(p)
        all_t.append(t if t is not None else np.full_like(u, 285.0))

    pts = np.vstack(all_pts)
    u = np.concatenate(all_u)
    v = np.concatenate(all_v)
    w = np.concatenate(all_w)
    p = np.concatenate(all_p)
    t = np.concatenate(all_t)

    # Auto-detect the dominant planar symmetry azimuth theta = atan2(z, y)
    # Works for any sector angle (e.g. +-45 deg for 90-deg sector, 0/180 deg for half symmetry).
    r_all = np.hypot(pts[:, 1], pts[:, 2])
    theta_deg = np.degrees(np.arctan2(pts[:, 2], pts[:, 1]))
    valid_r = r_all > 1e-4
    # Cluster azimuths to nearest 1 degree and select the most populated symmetry plane
    rounded_deg = np.round(theta_deg[valid_r]).astype(int)
    uniq, counts = np.unique(rounded_deg, return_counts=True)
    dom_deg = float(uniq[int(np.argmax(counts))])
    ang_diff = np.abs(((theta_deg - dom_deg + 180.0) % 360.0) - 180.0)
    mask = (ang_diff < 1.5) | (~valid_r)

    theta_rad = math.radians(dom_deg)
    x = pts[mask, 0]
    r = r_all[mask]
    ux = u[mask]
    vr = v[mask] * math.cos(theta_rad) + w[mask] * math.sin(theta_rad)
    vmag = np.sqrt(ux**2 + v[mask] ** 2 + w[mask] ** 2)
    temp = np.maximum(t[mask], 50.0)
    a_sound = np.sqrt(GAMMA_AIR * R_AIR * temp)
    mach = vmag / a_sound
    pressure_kpa = p[mask] / 1000.0

    # Extract rocket wall X/R envelope & axisymmetric body profile (nosecone + body + boattail)
    rocket_pts = []
    body_pts = []
    outer_body_pts = []
    fin_pts = []
    for z in zones:
        zlow = z["name"].lower()
        if zlow.startswith("rocket_"):
            rpts = _compute_face_centroids(cas, z["min_id"], z["max_id"])
            rocket_pts.append(rpts)
            if "fin" in zlow:
                fin_pts.append(rpts)
            else:
                body_pts.append(rpts)
                if "base" not in zlow:
                    outer_body_pts.append(rpts)

    fin_silhouettes: list[tuple[np.ndarray, np.ndarray]] = []
    if fin_pts and abs(dom_deg) < 2.0:
        from scipy.spatial import ConvexHull

        f_all = np.vstack(fin_pts)
        fx = f_all[:, 0]
        fr = np.hypot(f_all[:, 1], f_all[:, 2])
        order = np.argsort(fx)
        fx_s = fx[order]
        fr_s = fr[order]
        if len(fx_s) >= 4:
            diffs = np.diff(fx_s)
            breaks = np.where(diffs > 0.20)[0] + 1
            for group_idx in np.split(np.arange(len(fx_s)), breaks):
                if len(group_idx) < 4:
                    continue
                pts_2d = np.column_stack([fx_s[group_idx], fr_s[group_idx]])
                try:
                    hull = ConvexHull(pts_2d)
                    v_idx = hull.vertices
                    fin_silhouettes.append((pts_2d[v_idx, 0], pts_2d[v_idx, 1]))
                except Exception:
                    continue
    if rocket_pts:
        r_all_walls = np.vstack(rocket_pts)
        x_min_r = float(np.min(r_all_walls[:, 0]))
        x_max_r = float(np.max(r_all_walls[:, 0]))
        r_max_r = float(np.max(np.hypot(r_all_walls[:, 1], r_all_walls[:, 2])))
    else:
        x_min_r, x_max_r, r_max_r = 0.0, 2.5, 0.25

    # Build a clean upper-half (x, r) silhouette profile strictly for the body/nose/boattail
    # (never extend body OML aft to swept fin tips, and exclude flat base centroids from OML radius)
    body_profile: tuple[np.ndarray, np.ndarray] | None = None
    body_xlim = (x_min_r, x_max_r)
    if body_pts:
        b_all = np.vstack(body_pts)
        bx_min = float(np.min(b_all[:, 0]))
        bx_max = float(np.max(b_all[:, 0]))
        body_xlim = (bx_min, bx_max)

        o_all = np.vstack(outer_body_pts) if outer_body_pts else b_all
        ox = o_all[:, 0]
        orad = np.hypot(o_all[:, 1], o_all[:, 2])
        n_bins = max(80, min(240, int((bx_max - bx_min) / 0.015)))
        edges = np.linspace(bx_min, bx_max, n_bins + 1)
        px_list: list[float] = [bx_min]
        pr_list: list[float] = [0.0]
        for i in range(n_bins):
            in_bin = (ox >= edges[i]) & (ox <= edges[i + 1])
            if np.any(in_bin):
                px_list.append(float(0.5 * (edges[i] + edges[i + 1])))
                pr_list.append(float(np.percentile(orad[in_bin], 99)))
        if len(pr_list) > 1 and bx_max > px_list[-1]:
            px_list.append(bx_max)
            pr_list.append(pr_list[-1])
        px_list.append(bx_max)
        pr_list.append(0.0)
        body_profile = (np.asarray(px_list), np.asarray(pr_list))

    return {
        "x": x,
        "r": r,
        "ux": ux,
        "vr": vr,
        "vmag": vmag,
        "mach": mach,
        "p_kpa": pressure_kpa,
        "rocket_xlim": (x_min_r, x_max_r),
        "body_xlim": body_xlim,
        "rocket_rmax": r_max_r,
        "body_profile": body_profile,
        "fin_silhouettes": fin_silhouettes,
        "dom_deg": dom_deg,
    }


def _save_fig_safe(fig: Figure, out_path: Path, dpi: int) -> Path:
    """Write PNG via a temp sibling and atomic replace to avoid OneDrive/viewer lock errors."""
    tmp_path = out_path.with_name(f".{out_path.stem}_{os.getpid()}.tmp.png")
    fig.savefig(tmp_path, dpi=dpi, facecolor=fig.get_facecolor())
    for attempt in range(5):
        try:
            os.replace(tmp_path, out_path)
            return out_path
        except OSError:
            if attempt == 4:
                # Fallback: direct write if target is still locked by OneDrive
                try:
                    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
                    tmp_path.unlink(missing_ok=True)
                    return out_path
                except OSError:
                    tmp_path.unlink(missing_ok=True)
                    raise
            time.sleep(0.15)
    return out_path


def _draw_rocket_silhouette(
    ax,
    body_profile: tuple[np.ndarray, np.ndarray] | None,
    fin_silhouettes: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> None:
    """Draw the exact mirrored rocket body/nosecone/boattail and fin silhouettes over contours."""
    if fin_silhouettes:
        for fx, fr in fin_silhouettes:
            ax.fill(fx, fr, facecolor="#1e293b", edgecolor="#cbd5e1", linewidth=0.8, zorder=5)
            ax.fill(fx, -fr, facecolor="#1e293b", edgecolor="#cbd5e1", linewidth=0.8, zorder=5)
    if body_profile is None:
        return
    px, pr = body_profile
    poly_x = np.concatenate([px, px[::-1]])
    poly_y = np.concatenate([pr, -pr[::-1]])
    ax.fill(
        poly_x,
        poly_y,
        facecolor="#1e293b",
        edgecolor="#94a3b8",
        linewidth=0.75,
        zorder=6,
    )


def _build_mirrored_triangulation(
    x: np.ndarray,
    r: np.ndarray,
    vals: np.ndarray,
    body_xlim: tuple[float, float],
):
    """Mirror upper symmetry plane (r >= 0) to full centerline cross-section (-r..+r)."""
    x_full = np.concatenate([x, x])
    y_full = np.concatenate([r, -r])
    v_full = np.concatenate([vals, vals])
    tri = Triangulation(x_full, y_full)

    # Mask triangles bridging across the solid rocket body cutout (never mask wake behind base)
    xt = x_full[tri.triangles]
    yt = y_full[tri.triangles]
    max_edge = np.maximum(
        np.hypot(xt[:, 1] - xt[:, 0], yt[:, 1] - yt[:, 0]),
        np.maximum(
            np.hypot(xt[:, 2] - xt[:, 1], yt[:, 2] - yt[:, 1]),
            np.hypot(xt[:, 0] - xt[:, 2], yt[:, 0] - yt[:, 2]),
        ),
    )
    cx = np.mean(xt, axis=1)
    cy = np.mean(yt, axis=1)
    straddles_axis = (np.min(yt, axis=1) < -1e-4) & (np.max(yt, axis=1) > 1e-4)
    in_rocket_x = (cx >= body_xlim[0] + 0.002) & (cx <= body_xlim[1] - 0.002)
    mask_tri = (straddles_axis & (max_edge > 0.015) & in_rocket_x) | (
        (np.abs(cy) < 0.35) & (max_edge > 0.25)
    )
    tri.set_mask(mask_tri)
    return tri, v_full


def _plot_single_contour(
    out_path: Path,
    x: np.ndarray,
    r: np.ndarray,
    vals: np.ndarray,
    *,
    title: str,
    cbar_label: str,
    cmap: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    body_xlim: tuple[float, float],
    body_profile: tuple[np.ndarray, np.ndarray] | None = None,
    fin_silhouettes: list[tuple[np.ndarray, np.ndarray]] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    contour_levels: list[float] | None = None,
    cbar_extend: str = "neither",
) -> Path:
    in_view = (x >= xlim[0] - 0.5) & (x <= xlim[1] + 0.5) & (r <= ylim[1] + 0.5)
    xv, rv, vv = x[in_view], r[in_view], vals[in_view]
    tri, v_full = _build_mirrored_triangulation(xv, rv, vv, body_xlim)

    fig = Figure(figsize=(16, 6.8), dpi=320, facecolor="#0f172a")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#1e293b")

    lo = float(np.percentile(vv, 1)) if vmin is None else vmin
    hi = float(np.percentile(vv, 99.5)) if vmax is None else vmax
    if math.isclose(lo, hi):
        hi = lo + 1.0

    cf = ax.tripcolor(
        tri,
        v_full,
        shading="gouraud",
        cmap=cmap,
        vmin=lo,
        vmax=hi,
    )
    if contour_levels:
        try:
            cs = ax.tricontour(
                tri,
                v_full,
                levels=contour_levels,
                colors="white",
                linewidths=0.65,
                alpha=0.78,
            )
            ax.clabel(cs, inline=True, inline_spacing=4, fmt="%.2f", fontsize=7.5, colors="white")
        except Exception:
            pass
    _draw_rocket_silhouette(ax, body_profile, fin_silhouettes)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02, aspect=26, extend=cbar_extend)
    cbar.set_label(cbar_label, color="#e2e8f0", fontsize=11, fontweight="bold")
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=10)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Axial Coordinate X (m)", color="#e2e8f0", fontsize=11)
    ax.set_ylabel("Radial Coordinate Y (m)", color="#e2e8f0", fontsize=11)
    ax.set_title(title, color="#f8fafc", fontsize=13, fontweight="bold", pad=10)
    ax.tick_params(colors="#cbd5e1", labelsize=10)
    for sp in ax.spines.values():
        sp.set_color("#334155")

    fig.tight_layout()
    return _save_fig_safe(fig, out_path, dpi=320)


def _plot_velocity_streamlines(
    out_path: Path,
    x: np.ndarray,
    r: np.ndarray,
    ux: np.ndarray,
    vr: np.ndarray,
    vmag: np.ndarray,
    *,
    title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    body_xlim: tuple[float, float],
    body_profile: tuple[np.ndarray, np.ndarray] | None = None,
) -> Path:
    in_view = (x >= xlim[0] - 0.5) & (x <= xlim[1] + 0.5) & (r <= ylim[1] + 0.5)
    xv, rv = x[in_view], r[in_view]
    uxv, vrv, vmv = ux[in_view], vr[in_view], vmag[in_view]

    # Mirror for full centerline streamlines
    x_full = np.concatenate([xv, xv])
    y_full = np.concatenate([rv, -rv])
    u_full = np.concatenate([uxv, uxv])
    v_full = np.concatenate([vrv, -vrv])

    tri, vm_full = _build_mirrored_triangulation(xv, rv, vmv, body_xlim)

    # High-res regular grid for smooth streamlines
    gx = np.linspace(xlim[0], xlim[1], 420)
    gy = np.linspace(ylim[0], ylim[1], 240)
    GX, GY = np.meshgrid(gx, gy)
    pts_full = np.column_stack([x_full, y_full])
    interp_u = LinearNDInterpolator(pts_full, u_full, fill_value=np.nan)
    interp_v = LinearNDInterpolator(pts_full, v_full, fill_value=np.nan)
    UG = interp_u(GX, GY)
    VG = interp_v(GX, GY)

    fig = Figure(figsize=(16, 6.8), dpi=320, facecolor="#0f172a")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#1e293b")

    lo = 0.0
    hi = max(float(np.percentile(vmv, 99.5)), 1.0)
    cf = ax.tripcolor(tri, vm_full, shading="gouraud", cmap="viridis", vmin=lo, vmax=hi)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02, aspect=26)
    cbar.set_label("Velocity Magnitude (m/s)", color="#e2e8f0", fontsize=11, fontweight="bold")
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=10)

    ax.streamplot(
        gx,
        gy,
        np.nan_to_num(UG, nan=0.0),
        np.nan_to_num(VG, nan=0.0),
        color=(1.0, 1.0, 1.0, 0.52),
        linewidth=0.8,
        density=1.8,
        arrowsize=0.85,
    )
    _draw_rocket_silhouette(ax, body_profile)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Axial Coordinate X (m)", color="#e2e8f0", fontsize=11)
    ax.set_ylabel("Radial Coordinate Y (m)", color="#e2e8f0", fontsize=11)
    ax.set_title(title, color="#f8fafc", fontsize=13, fontweight="bold", pad=10)
    ax.tick_params(colors="#cbd5e1", labelsize=10)
    for sp in ax.spines.values():
        sp.set_color("#334155")

    fig.tight_layout()
    return _save_fig_safe(fig, out_path, dpi=320)


def _plot_summary_sheet(
    out_path: Path,
    plane: dict,
    residuals: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    case_title: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    mach_inf: float | None = None,
) -> Path:
    x, r = plane["x"], plane["r"]
    in_view = (x >= xlim[0] - 0.5) & (x <= xlim[1] + 0.5) & (r <= ylim[1] + 0.5)
    xv, rv = x[in_view], r[in_view]
    mach_v = plane["mach"][in_view]
    p_v = plane["p_kpa"][in_view]
    vm_v = plane["vmag"][in_view]
    ux_v = plane["ux"][in_view]
    vr_v = plane["vr"][in_view]

    fig = Figure(figsize=(18, 10.6), dpi=280, facecolor="#0f172a")
    FigureCanvasAgg(fig)
    fig.suptitle(case_title, color="#f8fafc", fontsize=15, fontweight="bold", y=0.98)

    # Panel 1: Mach Number
    body_xlim = plane.get("body_xlim", plane["rocket_xlim"])
    body_profile = plane.get("body_profile")
    fin_silhouettes = plane.get("fin_silhouettes")

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.set_facecolor("#1e293b")
    tri_m, m_full = _build_mirrored_triangulation(xv, rv, mach_v, body_xlim)
    if mach_inf is not None:
        m_lo, m_hi, iso_levels, m_ext = compute_mach_plot_range_and_levels(mach_inf, mach_v)
        m_cbar_lbl = f"Local Mach Number (M∞ = {mach_inf:.2f})"
    else:
        m_lo = 0.0
        m_hi = max(float(np.percentile(mach_v, 99.5)), 0.1)
        iso_levels = []
        m_ext = "neither"
        m_cbar_lbl = "Mach Number"
    cf1 = ax1.tripcolor(
        tri_m,
        m_full,
        shading="gouraud",
        cmap="turbo",
        vmin=m_lo,
        vmax=m_hi,
    )
    if iso_levels:
        try:
            cs1 = ax1.tricontour(
                tri_m,
                m_full,
                levels=iso_levels,
                colors="white",
                linewidths=0.60,
                alpha=0.78,
            )
            ax1.clabel(cs1, inline=True, inline_spacing=4, fmt="%.2f", fontsize=7.0, colors="white")
        except Exception:
            pass
    _draw_rocket_silhouette(ax1, body_profile, fin_silhouettes)
    cb1 = fig.colorbar(cf1, ax=ax1, pad=0.02, extend=m_ext)
    cb1.set_label(m_cbar_lbl, color="#e2e8f0", fontsize=10)
    cb1.ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax1.set_xlim(*xlim)
    ax1.set_ylim(*ylim)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_title("Mach Number Contours", color="#f8fafc", fontsize=12, fontweight="bold")
    ax1.tick_params(colors="#cbd5e1", labelsize=9)

    # Panel 2: Static Pressure
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.set_facecolor("#1e293b")
    tri_p, p_full = _build_mirrored_triangulation(xv, rv, p_v, body_xlim)
    p_lo, p_hi = float(np.percentile(p_v, 1)), float(np.percentile(p_v, 99.5))
    cf2 = ax2.tripcolor(
        tri_p,
        p_full,
        shading="gouraud",
        cmap="coolwarm",
        vmin=p_lo,
        vmax=max(p_hi, p_lo + 0.1),
    )
    _draw_rocket_silhouette(ax2, body_profile, fin_silhouettes)
    cb2 = fig.colorbar(cf2, ax=ax2, pad=0.02)
    cb2.set_label("Static Pressure (kPa)", color="#e2e8f0", fontsize=10)
    cb2.ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax2.set_xlim(*xlim)
    ax2.set_ylim(*ylim)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_title("Static Pressure Contours (kPa)", color="#f8fafc", fontsize=12, fontweight="bold")
    ax2.tick_params(colors="#cbd5e1", labelsize=9)

    # Panel 3: Velocity + Streamlines
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.set_facecolor("#1e293b")
    tri_v, vm_full = _build_mirrored_triangulation(xv, rv, vm_v, body_xlim)
    cf3 = ax3.tripcolor(
        tri_v,
        vm_full,
        shading="gouraud",
        cmap="viridis",
        vmin=0.0,
        vmax=max(float(np.percentile(vm_v, 99.5)), 1.0),
    )
    cb3 = fig.colorbar(cf3, ax=ax3, pad=0.02)
    cb3.set_label("Velocity (m/s)", color="#e2e8f0", fontsize=10)
    cb3.ax.tick_params(colors="#cbd5e1", labelsize=9)

    gx = np.linspace(xlim[0], xlim[1], 300)
    gy = np.linspace(ylim[0], ylim[1], 180)
    GX, GY = np.meshgrid(gx, gy)
    pts_full = np.column_stack([np.concatenate([xv, xv]), np.concatenate([rv, -rv])])
    UG = LinearNDInterpolator(pts_full, np.concatenate([ux_v, ux_v]), fill_value=0.0)(GX, GY)
    VG = LinearNDInterpolator(pts_full, np.concatenate([vr_v, -vr_v]), fill_value=0.0)(GX, GY)
    ax3.streamplot(
        gx, gy, UG, VG, color=(1.0, 1.0, 1.0, 0.5), linewidth=0.75, density=1.5, arrowsize=0.75
    )
    _draw_rocket_silhouette(ax3, body_profile)
    ax3.set_xlim(*xlim)
    ax3.set_ylim(*ylim)
    ax3.set_aspect("equal", adjustable="box")
    ax3.set_xlabel("Axial X (m)", color="#e2e8f0", fontsize=9)
    ax3.set_ylabel("Radial Y (m)", color="#e2e8f0", fontsize=9)
    ax3.set_title(
        "Velocity Magnitude & Streamlines", color="#f8fafc", fontsize=11, fontweight="bold"
    )
    ax3.tick_params(colors="#cbd5e1", labelsize=8)

    # Panel 4: Residuals Convergence
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.set_facecolor("#1e293b")
    for rname, (iters, vals) in sorted(residuals.items()):
        pos = vals > 0
        if np.any(pos):
            ax4.semilogy(iters[pos], vals[pos], label=rname, linewidth=1.5)
    ax4.grid(True, which="both", color="#334155", alpha=0.6, linestyle="--")
    ax4.set_xlabel("Iteration", color="#e2e8f0", fontsize=9)
    ax4.set_ylabel("Scaled Residual", color="#e2e8f0", fontsize=9)
    ax4.set_title("Solver Residuals Convergence", color="#f8fafc", fontsize=11, fontweight="bold")
    ax4.tick_params(colors="#cbd5e1", labelsize=8)
    leg = ax4.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    leg.set_frame_on(True)

    for ax in (ax1, ax2, ax3, ax4):
        for sp in ax.spines.values():
            sp.set_color("#334155")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save_fig_safe(fig, out_path, dpi=280)


def find_post_images(output_dir: Path) -> dict[str, Path]:
    """Discover existing post-processing PNGs in `output_dir`, keyed by plot type."""
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return {}
    found: dict[str, Path] = {}
    patterns = (
        ("post_sheet", "*_post_sheet.png"),
        ("mach", "*_mach.png"),
        ("pressure", "*_pressure.png"),
        ("velocity_streamlines", "*_velocity_streamlines.png"),
        ("ansys_pressure_gradient", "*_ansys_pressure_gradient.png"),
        ("ansys_velocity_gradient", "*_ansys_velocity_gradient.png"),
    )
    for key, pat in patterns:
        matches = sorted(
            out_dir.glob(pat),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            found[key] = matches[0]
    return found


def generate_post_images(output_dir: Path) -> dict[str, Path]:
    """Generate Mach, Static Pressure, Velocity+Streamlines, and 2x2 Summary PNGs from HDF5."""
    out_dir = Path(output_dir).resolve()
    cas_path, dat_path = _find_case_and_data(out_dir)
    stem = cas_path.name[:-7]

    mach_val = 0.80
    alt_val = 500.0
    cd_str = ""
    summary_file = out_dir / "cfd_summary.json"
    if summary_file.exists():
        data = json.loads(summary_file.read_text(encoding="utf-8"))
        alt_val = float(data.get("altitude_m", alt_val))
        runs = data.get("runs") or []
        if runs:
            mach_val = float(runs[0].get("mach", mach_val))
            cd_v = runs[0].get("total_cd")
            if cd_v is not None:
                cd_str = f" | Cd = {float(cd_v):.4f}"

    with h5py.File(cas_path, "r") as cas, h5py.File(dat_path, "r") as dat:
        plane = _extract_symmetry_plane(cas, dat)
        residuals = _read_residuals(dat)

    x0, x1 = plane["rocket_xlim"]
    length = max(x1 - x0, 1.0)
    xlim = (x0 - 0.22 * length, x1 + 0.55 * length)
    y_half = max(0.24 * length, plane["rocket_rmax"] * 3.0)
    ylim = (-y_half, y_half)

    tag = f"M{mach_val:.2f}"
    header = f"{stem} | Mach {mach_val:.2f}, Alt {alt_val:.0f} m{cd_str}"
    body_xlim = plane.get("body_xlim", plane["rocket_xlim"])
    fin_silhouettes = plane.get("fin_silhouettes")
    m_lo, m_hi, m_levels, m_ext = compute_mach_plot_range_and_levels(mach_val, plane["mach"])

    mach_png = _plot_single_contour(
        out_dir / f"{stem}_{tag}_mach.png",
        plane["x"],
        plane["r"],
        plane["mach"],
        title=f"Mach Number Contours (M∞ = {mach_val:.2f}) | {header}",
        cbar_label=f"Local Mach Number (M∞ = {mach_val:.2f})",
        cmap="turbo",
        xlim=xlim,
        ylim=ylim,
        body_xlim=body_xlim,
        body_profile=plane.get("body_profile"),
        fin_silhouettes=fin_silhouettes,
        vmin=m_lo,
        vmax=m_hi,
        contour_levels=m_levels,
        cbar_extend=m_ext,
    )
    press_png = _plot_single_contour(
        out_dir / f"{stem}_{tag}_pressure.png",
        plane["x"],
        plane["r"],
        plane["p_kpa"],
        title=f"Static Pressure Contours | {header}",
        cbar_label="Static Pressure (kPa)",
        cmap="coolwarm",
        xlim=xlim,
        ylim=ylim,
        body_xlim=body_xlim,
        body_profile=plane.get("body_profile"),
        fin_silhouettes=fin_silhouettes,
    )
    vel_png = _plot_velocity_streamlines(
        out_dir / f"{stem}_{tag}_velocity_streamlines.png",
        plane["x"],
        plane["r"],
        plane["ux"],
        plane["vr"],
        plane["vmag"],
        title=f"Velocity Magnitude & Streamlines | {header}",
        xlim=xlim,
        ylim=ylim,
        body_xlim=body_xlim,
        body_profile=plane.get("body_profile"),
    )
    sheet_png = _plot_summary_sheet(
        out_dir / f"{stem}_{tag}_post_sheet.png",
        plane,
        residuals,
        case_title=f"CFD Post-Processing Summary | {header}",
        xlim=xlim,
        ylim=ylim,
        mach_inf=mach_val,
    )

    return {
        "mach": mach_png,
        "pressure": press_png,
        "velocity_streamlines": vel_png,
        "post_sheet": sheet_png,
    }
