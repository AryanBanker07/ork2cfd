"""High-resolution ANSYS CFD-Post batch renderer for Pressure and Velocity Gradients."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from ..exceptions import AnsysError
from .detector import AnsysInstallation, select_best_installation
from .sweep_video import _inspect_case_for_sweep

DEFAULT_GRADIENT_WIDTH: int = 3840
DEFAULT_GRADIENT_HEIGHT: int = 2160


def _build_cfdpost_gradient_cse(
    info: dict,
    out_dir: Path,
    *,
    width: int = DEFAULT_GRADIENT_WIDTH,
    height: int = DEFAULT_GRADIENT_HEIGHT,
) -> str:
    """Build a self-contained CFD-Post batch .cse script for 4K Pressure/Velocity Gradients."""
    dat_posix = info["dat_path"].resolve().as_posix()
    stem = info["stem"]
    x_min = info["x_min"]
    x_max = info["x_max"]
    length = max(x_max - x_min, 0.5)
    x_mid = 0.5 * (x_min + x_max) + 0.06 * length
    n_pass = int(info["n_passages"])
    rot_angle = 360.0 / n_pass if n_pass > 1 else 0.0
    apply_rot = "On" if n_pass > 1 else "Off"
    apply_mirror = "On" if n_pass > 1 else "Off"

    p_png = (out_dir / f"{stem}_ansys_pressure_gradient.png").resolve().as_posix()
    v_png = (out_dir / f"{stem}_ansys_velocity_gradient.png").resolve().as_posix()

    vel_grad_expr = (
        "sqrt("
        "(VelUGrad X)^2 + (VelUGrad Y)^2 + (VelUGrad Z)^2 + "
        "(VelVGrad X)^2 + (VelVGrad Y)^2 + (VelVGrad Z)^2 + "
        "(VelWGrad X)^2 + (VelWGrad Y)^2 + (VelWGrad Z)^2"
        ")"
    )

    cam_scale = max(0.32, 2.15 / max(length, 1.0))

    # Physics-scaled logarithmic gradient ranges (5 decades) so freestream sits in deep blue
    # while shocks, fin compression waves, boundary layers, and wake shear span cyan..red.
    p_lo, p_hi = info["ranges"].get("pressure", (-5000.0, 5000.0))
    v_lo, v_hi = info["ranges"].get("velocity", (0.0, 300.0))
    dp_ref = max(2000.0, abs(p_hi - p_lo))
    v_ref = max(50.0, abs(v_hi))
    l_ref = max(0.05, float(info["r_max"]))
    pg_max = max(5.0e5, 8.0 * dp_ref / l_ref)
    pg_min = max(1.0, pg_max * 1.0e-5)
    vg_max = max(2.5e4, 20.0 * v_ref / l_ref)
    vg_min = max(0.5, vg_max * 2.0e-5)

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
        "INSTANCE TRANSFORM:Mirror180",
        "  Angle Definition Method = Value",
        "  Apply Reflection = Off",
        f"  Apply Rotation = {apply_mirror}",
        "  Apply Translation = Off",
        "  Full Circle = Off",
        "  Instancing Info From Domain = Off",
        "  Number of Copies = 2",
        "  Principal Axis = X",
        "  Rotation Angle = 180.0 [degree]",
        "  Rotation Axis Type = Principal Axis",
        "END",
        "",
        ">hide /WIREFRAME:Wireframe, view=/VIEW:View 1",
        "",
        "USER VECTOR VARIABLE:Pressure Gradient",
        "  Boundary Values = Conservative",
        "  Calculate Global Range = On",
        "  Recipe = Gradient",
        "  Variable to Gradient = Pressure",
        "END",
        "",
        "USER VECTOR VARIABLE:VelUGrad",
        "  Boundary Values = Conservative",
        "  Calculate Global Range = Off",
        "  Recipe = Gradient",
        "  Variable to Gradient = Velocity u",
        "END",
        "",
        "USER VECTOR VARIABLE:VelVGrad",
        "  Boundary Values = Conservative",
        "  Calculate Global Range = Off",
        "  Recipe = Gradient",
        "  Variable to Gradient = Velocity v",
        "END",
        "",
        "USER VECTOR VARIABLE:VelWGrad",
        "  Boundary Values = Conservative",
        "  Calculate Global Range = Off",
        "  Recipe = Gradient",
        "  Variable to Gradient = Velocity w",
        "END",
        "",
        "LIBRARY:",
        "  CEL:",
        "    EXPRESSIONS:",
        f"      VelGradMag = {vel_grad_expr}",
        "    END",
        "  END",
        "END",
        "",
        "USER SCALAR VARIABLE:Velocity Gradient",
        "  Boundary Values = Conservative",
        "  Calculate Global Range = On",
        "  Expression = VelGradMag",
        "  Recipe = Expression",
        "END",
        "",
    ]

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

    lines.extend(
        [
            "VIEW:View 1",
            "  Camera Mode = User Specified",
            "  CAMERA:",
            "    Option = Pivot Point and Quaternion",
            f"    Pivot Point = {x_mid:.4f}, 0, 0",
            f"    Scale = {cam_scale:.5f}",
            "    Pan = 0, 0",
            "    Rotation Quaternion = 0, 0, 0, 1",
            "    Send To Viewer = True",
            "  END",
            "END",
            "",
            "PLANE:GradPlane",
            "  Apply Instancing Transform = On",
            "  Colour Map = Rainbow",
            "  Colour Mode = Variable",
            "  Colour Scale = Logarithmic",
            "  Colour Variable = Pressure Gradient",
            "  Colour Variable Boundary Values = Conservative",
            "  Culling Mode = No Culling",
            "  Domain List = /DOMAIN GROUP:All Domains",
            "  Draw Faces = On",
            "  Draw Lines = Off",
            "  Instancing Transform = /INSTANCE TRANSFORM:Mirror180",
            "  Lighting = Off",
            "  Option = XY Plane",
            "  Plane Bound = None",
            "  Plane Type = Slice",
            "  Range = User Specified",
            f"  Min = {pg_min:.4g}",
            f"  Max = {pg_max:.4g}",
            "  Specular Lighting = Off",
            "  Surface Drawing = Smooth Shading",
            "  Z = 0 [m]",
            "END",
            ">show /PLANE:GradPlane, view=/VIEW:View 1",
            "",
            "DEFAULT LEGEND:Default Legend View 1",
            "  Legend Orientation = Vertical",
            "  Legend Plot = /PLANE:GradPlane",
            "  Legend Position = 0.02, 0.15",
            "  Legend Size = 0.65",
            "  Show Legend Units = On",
            "END",
            ">show /DEFAULT LEGEND:Default Legend View 1, view=/VIEW:View 1",
            "",
            "HARDCOPY:",
            "  Antialiasing = On",
            f"  Hardcopy Filename = {p_png}",
            "  Hardcopy Format = png",
            "  Hardcopy Tolerance = 0.0001",
            f"  Image Height = {height}",
            "  Image Scale = 100",
            f"  Image Width = {width}",
            "  Use Screen Size = Off",
            "  White Background = Off",
            "END",
            ">print",
            "",
            "PLANE:GradPlane",
            "  Colour Variable = Velocity Gradient",
            "  Colour Scale = Logarithmic",
            "  Range = User Specified",
            f"  Min = {vg_min:.4g}",
            f"  Max = {vg_max:.4g}",
            "END",
            "",
            "HARDCOPY:",
            "  Antialiasing = On",
            f"  Hardcopy Filename = {v_png}",
            "  Hardcopy Format = png",
            "  Hardcopy Tolerance = 0.0001",
            f"  Image Height = {height}",
            "  Image Scale = 100",
            f"  Image Width = {width}",
            "  Use Screen Size = Off",
            "  White Background = Off",
            "END",
            ">print",
            "",
            ">quit",
        ]
    )
    return "\n".join(lines) + "\n"


def find_ansys_gradient_images(output_dir: Path) -> dict[str, Path]:
    """Discover existing 4K ANSYS gradient PNGs in `output_dir`, keyed by plot type."""
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return {}
    found: dict[str, Path] = {}
    patterns = (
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


def generate_ansys_gradient_images(
    output_dir: Path,
    *,
    width: int = DEFAULT_GRADIENT_WIDTH,
    height: int = DEFAULT_GRADIENT_HEIGHT,
    ansys_install: AnsysInstallation | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Render high-res ANSYS CFD-Post Pressure Gradient & Velocity Gradient PNGs."""
    out_dir = Path(output_dir).resolve()
    inst = ansys_install or select_best_installation()
    if inst is None or inst.cfdpost_exe is None or not inst.cfdpost_exe.exists():
        raise AnsysError(
            "Local ANSYS CFD-Post (`cfdpost.exe`) was not detected; "
            "cannot render gradient images."
        )

    def _log(msg: str) -> None:
        if log_callback is not None:
            log_callback(msg)

    _log(f"Inspecting solved HDF5 case in {out_dir.name} for ANSYS gradient rendering...")
    info = _inspect_case_for_sweep(out_dir)
    stem = info["stem"]

    cse_path = out_dir / "auto_gradients.cse"
    cse_text = _build_cfdpost_gradient_cse(
        info,
        out_dir,
        width=max(640, int(width)),
        height=max(360, int(height)),
    )
    cse_path.write_text(cse_text, encoding="utf-8")

    _log(
        f"Rendering 4K ({width}x{height}) Pressure Gradient & Velocity Gradient PNGs "
        "via ANSYS CFD-Post..."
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
            f"ANSYS CFD-Post gradient export failed (exit code {proc.returncode}).\n{err_tail}"
        )

    p_png = out_dir / f"{stem}_ansys_pressure_gradient.png"
    v_png = out_dir / f"{stem}_ansys_velocity_gradient.png"
    for label, p in (("Pressure Gradient", p_png), ("Velocity Gradient", v_png)):
        if not p.exists() or p.stat().st_size == 0:
            raise AnsysError(f"ANSYS CFD-Post did not produce {label} image at '{p}'.")

    for stale in out_dir.glob("*.cst.bak"):
        if stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
        else:
            stale.unlink(missing_ok=True)

    _log(f"Generated ANSYS gradient images: {p_png.name}, {v_png.name}")
    return {
        "ansys_pressure_gradient": p_png,
        "ansys_velocity_gradient": v_png,
    }
