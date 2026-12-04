"""Automated CFD-Post 3D axial sweep video generator (Velocity, Pressure, Density)."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np

from ..exceptions import AnsysError
from .detector import AnsysInstallation, select_best_installation
from .post_plots import (
    _compute_face_centroids,
    _find_case_and_data,
    _read_boundary_field,
    _read_zone_topology,
)

DEFAULT_SWEEP_VARIABLES: tuple[str, ...] = ("velocity", "pressure", "density")
DEFAULT_SWEEP_FRAMES: int = 270

# Map canonical variable key -> (CFD-Post variable name, HDF5 face field, label)
_VAR_SPECS: dict[str, tuple[str, str, str]] = {
    "velocity": ("Velocity", "SV_VMAG", "Velocity"),
    "pressure": ("Pressure", "SV_P", "Static Pressure"),
    "density": ("Density", "SV_DENSITY", "Density"),
    "mach": ("Mach Number", "SV_MACH", "Mach Number"),
}


def _inspect_case_for_sweep(output_dir: Path) -> dict:
    """Inspect .cas.h5/.dat.h5 for rocket bounds, wall zone names, symmetry, and color ranges."""
    cas_path, dat_path = _find_case_and_data(output_dir)
    stem = cas_path.name[:-7]

    with h5py.File(cas_path, "r") as cas, h5py.File(dat_path, "r") as dat:
        zones = _read_zone_topology(cas)
        rocket_zone_names: list[str] = []
        rocket_pts = []
        sym_zones = []
        for z in zones:
            zlow = z["name"].lower()
            if zlow.startswith("rocket_"):
                rocket_zone_names.append(z["name"])
                rocket_pts.append(_compute_face_centroids(cas, z["min_id"], z["max_id"]))
            elif "sym" in zlow or z["zone_type"] == 7:
                sym_zones.append(z)

        if rocket_pts:
            r_all = np.vstack(rocket_pts)
            x_min = float(np.min(r_all[:, 0]))
            x_max = float(np.max(r_all[:, 0]))
            r_max = float(np.max(np.hypot(r_all[:, 1], r_all[:, 2])))
        else:
            x_min, x_max, r_max = 0.0, 2.5, 0.20

        # Estimate symmetry passages from angular span of rocket walls (e.g. 90 deg -> 4)
        n_passages = 1
        if rocket_pts:
            ang = np.degrees(np.arctan2(r_all[:, 2], r_all[:, 1]))
            span = float(np.percentile(ang, 99) - np.percentile(ang, 1))
            if 35.0 < span < 55.0:
                n_passages = 8
            elif 75.0 < span < 105.0:
                n_passages = 4
            elif 105.0 < span < 135.0:
                n_passages = 3
            elif 160.0 < span < 200.0:
                n_passages = 2

        # Compute tight near-rocket color ranges from symmetry faces (fallback: walls)
        sample_zones = sym_zones if sym_zones else [
            z for z in zones if z["name"] in rocket_zone_names
        ]
        u_list, v_list, w_list, p_list, rho_list = [], [], [], [], []
        for sz in sample_zones:
            pts = _compute_face_centroids(cas, sz["min_id"], sz["max_id"])
            near = (
                (pts[:, 0] >= x_min - 0.15)
                & (pts[:, 0] <= x_max + 0.8)
                & (np.hypot(pts[:, 1], pts[:, 2]) <= max(0.35, r_max * 2.2))
            )
            if not np.any(near):
                continue
            u = _read_boundary_field(dat, "SV_U", sz["min_id"], sz["max_id"])
            v = _read_boundary_field(dat, "SV_V", sz["min_id"], sz["max_id"])
            w = _read_boundary_field(dat, "SV_W", sz["min_id"], sz["max_id"])
            p = _read_boundary_field(dat, "SV_P", sz["min_id"], sz["max_id"])
            rho = _read_boundary_field(dat, "SV_DENSITY", sz["min_id"], sz["max_id"])
            if u is not None and v is not None and w is not None:
                u_list.append(u[near])
                v_list.append(v[near])
                w_list.append(w[near])
            if p is not None:
                p_list.append(p[near])
            if rho is not None:
                rho_list.append(rho[near])

        ranges: dict[str, tuple[float, float]] = {}
        if u_list:
            vm = np.sqrt(
                np.concatenate(u_list) ** 2
                + np.concatenate(v_list) ** 2
                + np.concatenate(w_list) ** 2
            )
            v_free = float(np.percentile(vm, 95))
            ranges["velocity"] = (
                float(max(0.0, min(np.percentile(vm, 4), 0.50 * v_free))),
                float(max(1.0, np.percentile(vm, 99.0))),
            )
        else:
            ranges["velocity"] = (0.0, 300.0)

        if p_list:
            pv = np.concatenate(p_list)
            lo_p, hi_p = float(np.percentile(pv, 3)), float(np.percentile(pv, 97))
            if hi_p <= lo_p + 1.0:
                hi_p = lo_p + 1000.0
            ranges["pressure"] = (lo_p, hi_p)
        else:
            ranges["pressure"] = (-5000.0, 5000.0)

        if rho_list:
            rv = np.concatenate(rho_list)
            lo_r, hi_r = float(np.percentile(rv, 3)), float(np.percentile(rv, 97))
            if hi_r <= lo_r + 1e-4:
                hi_r = lo_r + 0.1
            ranges["density"] = (lo_r, hi_r)
        else:
            ranges["density"] = (0.7, 1.4)

        ranges["mach"] = (0.0, 2.0)

    return {
        "stem": stem,
        "cas_path": cas_path,
        "dat_path": dat_path,
        "x_min": x_min,
        "x_max": x_max,
        "r_max": r_max,
        "n_passages": n_passages,
        "rocket_zones": rocket_zone_names,
        "ranges": ranges,
    }


def _build_cfdpost_sweep_cse(
    info: dict,
    variables: tuple[str, ...],
    frames_root: Path,
    *,
    n_frames: int,
    width: int,
    height: int,
) -> str:
    """Build a self-contained CFD-Post batch .cse script rendering all requested sweep variables."""
    dat_posix = info["dat_path"].resolve().as_posix()
    x_min = info["x_min"]
    x_max = info["x_max"]
    length = max(x_max - x_min, 0.5)
    x_start = x_min - 0.08 * length
    x_end = x_max + 0.22 * length
    x_mid = 0.5 * (x_start + x_end)
    bound_radius = max(0.38, info["r_max"] * 2.2)
    n_pass = int(info["n_passages"])
    rot_angle = 360.0 / n_pass if n_pass > 1 else 0.0
    apply_rot = "On" if n_pass > 1 else "Off"

    lines: list[str] = [
        "# COMMAND FILE:",
        "#   CFX Post Version = 25.2",
        "# END",
        "",
        "DATA READER:",
        "  Clear All Objects = false",
        "  Append Results = false",
        "  Edit Case Names = false",
        "  Multi Configuration File Load Option = Last Case",
        "  Open in New View = true",
        "  Keep Camera Position = false",
        "END",
        "",
        f">load filename={dat_posix}, force_reload=true",
        "",
        # Configure 360-degree instancing transform for sector domains
        "DEFAULT INSTANCE TRANSFORM:Default Transform",
        "  Angle Definition Method = Value",
        "  Apply Reflection = Off",
        f"  Apply Rotation = {apply_rot}",
        "  Apply Translation = Off",
        "  Full Circle = Off",
        "  Instancing Info From Domain = Off",
        f"  Number of Copies = {n_pass}",
        "  Principal Axis = X",
        "  Rotation Axis Type = Principal Axis",
        f"  Rotation Angle = {rot_angle:.4f} [degree]",
        "END",
        "",
        # Hide wireframe for clean 3D rendering
        ">hide /WIREFRAME:Wireframe, view=/VIEW:View 1",
        "",
    ]

    # Show all rocket_* walls in clean blue metallic finish (CFD-Post replaces '-' with space)
    for zname in info["rocket_zones"]:
        cfd_name = zname.replace("-", " ")
        lines.extend(
            [
                f"BOUNDARY:{cfd_name}",
                "  Apply Instancing Transform = On",
                "  Colour = 0.20, 0.45, 0.82",
                "  Colour Mode = Constant",
                "  Draw Faces = On",
                "  Draw Lines = Off",
                "  Lighting = On",
                "  Specular Lighting = On",
                "  Surface Drawing = Smooth Shading",
                "END",
                f">show /BOUNDARY:{cfd_name}, view=/VIEW:View 1",
                "",
            ]
        )

    # Frame camera tightly at an isometric angle viewing the full rocket + wake
    cam_scale = max(0.28, 2.50 / max(length, 1.0))
    lines.extend(
        [
            "VIEW:View 1",
            "  Camera Mode = User Specified",
            "  CAMERA:",
            "    Option = Pivot Point and Quaternion",
            f"    Pivot Point = {x_mid:.4f}, 0, 0",
            f"    Scale = {cam_scale:.5f}",
            "    Pan = 0, 0",
            "    Rotation Quaternion = 0.279848, -0.364705, -0.115917, 0.880476",
            "    Send To Viewer = True",
            "  END",
            "END",
            "",
        ]
    )

    # Create SweepPlane once
    lines.extend(
        [
            "PLANE:SweepPlane",
            "  Apply Instancing Transform = On",
            f"  Bound Radius = {bound_radius:.4f} [m]",
            "  Colour Map = Default Colour Map",
            "  Colour Mode = Variable",
            "  Colour Scale = Linear",
            "  Colour Variable = Velocity",
            "  Colour Variable Boundary Values = Conservative",
            "  Culling Mode = No Culling",
            "  Domain List = /DOMAIN GROUP:All Domains",
            "  Draw Faces = On",
            "  Draw Lines = Off",
            "  Instancing Transform = /DEFAULT INSTANCE TRANSFORM:Default Transform",
            "  Invert Plane Bound = Off",
            "  Lighting = Off",
            "  Option = YZ Plane",
            "  Plane Bound = Circular",
            "  Plane Type = Slice",
            "  Range = User Specified",
            "  Specular Lighting = Off",
            "  Surface Drawing = Smooth Shading",
            f"  X = {x_start:.5f} [m]",
            "END",
            ">show /PLANE:SweepPlane, view=/VIEW:View 1",
            "",
            "DEFAULT LEGEND:Default Legend View 1",
            "  Legend Orientation = Vertical",
            "  Legend Plot = /PLANE:SweepPlane",
            "  Legend Position = 0.02, 0.15",
            "  Legend Size = 0.65",
            "  Show Legend Units = On",
            "END",
            ">show /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1",
            "",
        ]
    )

    # Sweep each requested variable in a single CFD-Post session
    for var_key in variables:
        cfd_var, _h5_key, _label = _VAR_SPECS[var_key]
        vmin, vmax = info["ranges"].get(var_key, (0.0, 1.0))
        vdir = (frames_root / var_key).resolve()
        vdir.mkdir(parents=True, exist_ok=True)
        vdir_posix = vdir.as_posix()

        lines.extend(
            [
                f"# --- Sweep: {var_key} ({cfd_var}) [{vmin:.4g} .. {vmax:.4g}] ---",
                "PLANE:SweepPlane",
                f"  Colour Variable = {cfd_var}",
                f"  Min = {vmin:.6g}",
                f"  Max = {vmax:.6g}",
                "  Range = User Specified",
                "END",
                f"! for (my $i = 0; $i < {n_frames}; $i++) {{",
                f"!   my $frac = ({n_frames} > 1) ? ($i / ({n_frames} - 1)) : 0.0;",
                f"!   my $xpos = {x_start:.6f} + $frac * ({x_end - x_start:.6f});",
                f'!   my $fname = sprintf("{vdir_posix}/frame_%04d.png", $i);',
                "PLANE:SweepPlane",
                "  X = $xpos [m]",
                "END",
                "HARDCOPY:",
                "  Antialiasing = On",
                "  Hardcopy Filename = $fname",
                "  Hardcopy Format = png",
                "  Hardcopy Tolerance = 0.0001",
                f"  Image Height = {height}",
                "  Image Scale = 100",
                f"  Image Width = {width}",
                "  Use Screen Size = Off",
                "  White Background = Off",
                "END",
                ">print",
                "! }",
                "",
            ]
        )

    lines.append(">quit")
    return "\n".join(lines) + "\n"


def _encode_frames_to_mp4(frames_dir: Path, out_mp4: Path, fps: int = 30) -> Path:
    """Encode numbered PNG frames in `frames_dir` into an MP4 video via ffmpeg or OpenCV."""
    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        raise AnsysError(f"CFD-Post did not export any frames in '{frames_dir}'.")

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
            return out_mp4

    # Pure-Python fallback via OpenCV (cv2)
    import cv2

    first = cv2.imread(str(frames[0]))
    if first is None:
        raise AnsysError(f"Could not read exported frame '{frames[0]}'.")
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, float(fps), (w, h))
    if not writer.isOpened():
        raise AnsysError(f"OpenCV VideoWriter failed to open '{out_mp4}'.")
    try:
        for fpath in frames:
            img = cv2.imread(str(fpath))
            if img is not None:
                if img.shape[0] != h or img.shape[1] != w:
                    img = cv2.resize(img, (w, h))
                writer.write(img)
    finally:
        writer.release()

    if not out_mp4.exists() or out_mp4.stat().st_size == 0:
        raise AnsysError(f"Video encoding produced an empty file at '{out_mp4}'.")
    return out_mp4


def find_sweep_videos(output_dir: Path) -> dict[str, Path]:
    """Discover existing axial sweep MP4 videos in `output_dir`, keyed by variable."""
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return {}
    found: dict[str, Path] = {}
    for var_key in ("velocity", "pressure", "density", "mach"):
        matches = sorted(
            out_dir.glob(f"*_sweep_{var_key}.mp4"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            found[var_key] = matches[0]
    return found


def generate_sweep_videos(
    output_dir: Path,
    *,
    variables: tuple[str, ...] = DEFAULT_SWEEP_VARIABLES,
    n_frames: int = DEFAULT_SWEEP_FRAMES,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    ansys_install: AnsysInstallation | None = None,
    keep_frames: bool = False,
    log_callback: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Generate 3D axial sweep MP4 videos for Velocity, Pressure, and Density via CFD-Post batch."""
    out_dir = Path(output_dir).resolve()
    inst = ansys_install or select_best_installation()
    if inst is None or inst.cfdpost_exe is None or not inst.cfdpost_exe.exists():
        raise AnsysError(
            "Local ANSYS CFD-Post (`cfdpost.exe`) was not detected; cannot render 3D sweep videos."
        )

    valid_vars = tuple(v.strip().lower() for v in variables if v.strip().lower() in _VAR_SPECS)
    if not valid_vars:
        raise AnsysError(
            f"No valid sweep variables requested ({variables}). "
            f"Choose from: {', '.join(_VAR_SPECS.keys())}."
        )

    def _log(msg: str) -> None:
        if log_callback is not None:
            log_callback(msg)

    _log(f"Inspecting solved HDF5 mesh & field ranges in {out_dir.name}...")
    info = _inspect_case_for_sweep(out_dir)

    frames_root = out_dir / "_sweep_frames_tmp"
    if frames_root.exists():
        shutil.rmtree(frames_root, ignore_errors=True)
    frames_root.mkdir(parents=True, exist_ok=True)

    cse_path = out_dir / "auto_sweep_videos.cse"
    cse_text = _build_cfdpost_sweep_cse(
        info,
        valid_vars,
        frames_root,
        n_frames=max(10, int(n_frames)),
        width=max(640, int(width)),
        height=max(360, int(height)),
    )
    cse_path.write_text(cse_text, encoding="utf-8")

    _log(
        f"Rendering {len(valid_vars)} axial sweep(s) ({', '.join(valid_vars)}) "
        f"x {n_frames} frames ({width}x{height}) via ANSYS CFD-Post batch..."
    )
    cmd = [
        str(inst.cfdpost_exe),
        "-batch-software-rendering",
        str(cse_path),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(out_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    combined_out = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    if (
        proc.returncode != 0
        or "-- ERROR --" in combined_out
        or "failed due to the following errors" in combined_out
    ):
        err_tail = combined_out[-800:]
        raise AnsysError(
            f"ANSYS CFD-Post batch sweep failed (exit code {proc.returncode}).\n{err_tail}"
        )

    videos: dict[str, Path] = {}
    stem = info["stem"]
    for var_key in valid_vars:
        vdir = frames_root / var_key
        mp4_path = out_dir / f"{stem}_sweep_{var_key}.mp4"
        _log(f"Encoding {mp4_path.name} ({fps} fps)...")
        videos[var_key] = _encode_frames_to_mp4(vdir, mp4_path, fps=fps)

    if not keep_frames:
        shutil.rmtree(frames_root, ignore_errors=True)

    _log(f"Generated {len(videos)} sweep video(s): {', '.join(p.name for p in videos.values())}")
    return videos
