"""Fin parameter resolution, immutable rocket mutation, and .ork XML export."""

from __future__ import annotations

import io
import math
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path

from ..exceptions import Ork2CfdError
from ..models.rocket import BodyComponent, FinCrossSection, FinSet, RocketModel, Stage
from ..parser.ork_parser import _BODY_TAGS, _FIN_TAGS, _clean_float, _load_xml_root
from ..physics.atmosphere import compute_atmosphere
from .constraints import compute_fin_flutter_speed
from .models import FinCandidate, FinDesignBounds, FinOptimizationConfig

_XML_CROSS_SECTION_NAMES: dict[FinCrossSection, str] = {
    FinCrossSection.SQUARE: "square",
    FinCrossSection.ROUNDED: "rounded",
    FinCrossSection.AIRFOIL: "airfoil",
    FinCrossSection.DOUBLE_WEDGE: "hexagonal",
}


def resolve_target_fin(
    rocket: RocketModel,
    target_fin_stage: str = "booster",
) -> tuple[tuple[int, int, int], Stage, BodyComponent, FinSet]:
    """
    Locate the target trapezoidal fin set in `rocket` for optimization.

    `target_fin_stage` supports:
    - `"booster"` (default): aft-most stage that contains fins (leaves sustainer fins fixed)
    - `"sustainer"`: first stage that contains fins
    - `"stage_1"`, `"stage_2"`, ... or exact stage name match
    """
    finned_stages = [
        (s_idx, st)
        for s_idx, st in enumerate(rocket.stages)
        if any(comp.fins for comp in st.components)
    ]
    if not finned_stages:
        raise Ork2CfdError(f"Rocket '{rocket.name}' has no aerodynamic fin sets to optimize.")

    sel = target_fin_stage.strip().lower()
    chosen_s_idx: int | None = None
    if sel in {"", "booster", "aft"}:
        chosen_s_idx = finned_stages[-1][0]
    elif sel in {"sustainer", "forward", "fore"}:
        chosen_s_idx = finned_stages[0][0]
    elif sel.startswith("stage_") and sel[6:].isdigit():
        k = int(sel[6:]) - 1
        if 0 <= k < len(rocket.stages):
            chosen_s_idx = k
    elif sel.isdigit():
        k = int(sel) - 1
        if 0 <= k < len(rocket.stages):
            chosen_s_idx = k
    else:
        for s_idx, st in enumerate(rocket.stages):
            if st.name.strip().lower() == sel:
                chosen_s_idx = s_idx
                break

    if chosen_s_idx is None:
        names = [st.name for st in rocket.stages]
        raise Ork2CfdError(
            f"Unknown target fin stage '{target_fin_stage}'. Available stages: {names}."
        )

    stage = rocket.stages[chosen_s_idx]
    first_non_trap: tuple[FinSet, str] | None = None
    for c_idx, comp in enumerate(stage.components):
        for f_idx, fin in enumerate(comp.fins):
            if fin.fin_type == "trapezoid":
                return (chosen_s_idx, c_idx, f_idx), stage, comp, fin
            if first_non_trap is None:
                first_non_trap = (fin, fin.fin_type)

    if first_non_trap is not None:
        fin_bad, kind_bad = first_non_trap
        raise Ork2CfdError(
            f"Target fin '{fin_bad.name}' on stage '{stage.name}' is '{kind_bad}'; "
            "only 'trapezoid' fin sets support parametric OpenRocket optimization."
        )
    raise Ork2CfdError(f"Selected stage '{stage.name}' contains no fin sets.")


def candidate_from_fin(fin: FinSet) -> FinCandidate:
    """Convert an OpenRocket FinSet to a FinCandidate with thickness preserved."""
    span = max(fin.span, 1e-4)
    sweep_angle_deg = math.degrees(math.atan2(fin.sweep_length, span))
    return FinCandidate(
        cross_section=fin.cross_section,
        root_chord=fin.root_chord,
        tip_chord=fin.tip_chord,
        span=fin.span,
        sweep_angle_deg=sweep_angle_deg,
        thickness=fin.thickness,
    )


def _apply_manual_bound_pair(
    label: str,
    auto_lo: float,
    auto_hi: float,
    manual_lo: float | None,
    manual_hi: float | None,
    *,
    hard_min: float,
    hard_max: float,
    min_gap: float,
    unit: str,
    scale: float = 1.0,
) -> tuple[float, float]:
    """Validate and apply optional user min/max bounds for one continuous parameter."""
    lo = float(auto_lo)
    hi = float(auto_hi)
    if manual_lo is not None:
        if not math.isfinite(manual_lo):
            raise Ork2CfdError(f"Minimum {label} must be finite.")
        lo = float(manual_lo)
    if manual_hi is not None:
        if not math.isfinite(manual_hi):
            raise Ork2CfdError(f"Maximum {label} must be finite.")
        hi = float(manual_hi)
        if manual_lo is None and lo >= hi - min_gap:
            lo = max(hard_min, min(lo, 0.5 * hi if unit == "mm" else hi - min_gap * 2.0))
    elif manual_lo is not None and hi <= lo + min_gap:
        hi = min(hard_max, max(hi, lo + min_gap))

    if lo < hard_min - 1e-9:
        raise Ork2CfdError(
            f"Minimum {label} must be >= {hard_min * scale:.2f} {unit} "
            f"(got {lo * scale:.2f} {unit})."
        )
    if hi > hard_max + 1e-9:
        raise Ork2CfdError(
            f"Maximum {label} must be <= {hard_max * scale:.2f} {unit} "
            f"(got {hi * scale:.2f} {unit})."
        )
    if hi <= lo + 1e-9:
        raise Ork2CfdError(
            f"Invalid {label} bounds: min ({lo * scale:.2f} {unit}) >= "
            f"max ({hi * scale:.2f} {unit})."
        )
    return lo, hi


def default_bounds_for_fin(
    fin: FinSet,
    parent_comp: BodyComponent,
    config: FinOptimizationConfig | None = None,
) -> FinDesignBounds:
    """Construct automatic design bounds around a FinSet and apply manual overrides."""
    base = candidate_from_fin(fin)
    c_r = max(fin.root_chord, 0.03)
    c_t = max(fin.tip_chord, 0.02)
    span = max(fin.span, 0.03)

    # Keep root LE from protruding forward ahead of the parent tube mount
    max_root_on_tube = max(c_r, fin.root_te_x + 0.004)
    auto_root_lo = max(0.04, 0.65 * c_r)
    auto_root_hi = min(max_root_on_tube, 1.80 * c_r)
    if auto_root_hi <= auto_root_lo + 0.005:
        auto_root_hi = auto_root_lo + 0.02
    root_lo, root_hi = _apply_manual_bound_pair(
        "root chord",
        auto_root_lo,
        auto_root_hi,
        config.min_root_chord_m if config is not None else None,
        config.max_root_chord_m if config is not None else None,
        hard_min=0.021,
        hard_max=2.5,
        min_gap=0.005,
        unit="mm",
        scale=1000.0,
    )
    if (
        config is not None
        and config.min_root_chord_m is not None
        and fin.root_te_x - root_lo < -0.005 - 1e-9
    ):
        raise Ork2CfdError(
            f"Minimum root chord ({root_lo * 1000:.2f} mm) overhangs the fore end of "
            f"'{parent_comp.name}' (max feasible {(fin.root_te_x + 0.005) * 1000:.2f} mm)."
        )

    auto_tip_lo = max(0.015, 0.25 * c_t)
    auto_tip_hi = max(auto_tip_lo + 0.02, min(1.25 * c_t, root_hi))
    tip_lo, tip_hi = _apply_manual_bound_pair(
        "tip chord",
        auto_tip_lo,
        auto_tip_hi,
        config.min_tip_chord_m if config is not None else None,
        config.max_tip_chord_m if config is not None else None,
        hard_min=0.015,
        hard_max=2.5,
        min_gap=0.003,
        unit="mm",
        scale=1000.0,
    )
    if config is not None and config.max_tip_chord_m is None and tip_hi > root_hi:
        tip_hi = root_hi
        if config.min_tip_chord_m is None and tip_lo >= tip_hi - 0.002:
            tip_lo = max(0.015, min(tip_lo, 0.5 * tip_hi))
    if tip_lo > root_hi + 1e-9:
        raise Ork2CfdError(
            f"Minimum tip chord ({tip_lo * 1000:.2f} mm) cannot exceed "
            f"maximum root chord ({root_hi * 1000:.2f} mm)."
        )

    auto_span_lo = max(0.03, 0.65 * span)
    auto_span_hi = max(auto_span_lo + 0.02, 1.15 * span)
    span_lo, span_hi = _apply_manual_bound_pair(
        "fin span",
        auto_span_lo,
        auto_span_hi,
        config.min_span_m if config is not None else None,
        config.max_span_m if config is not None else None,
        hard_min=0.021,
        hard_max=2.0,
        min_gap=0.005,
        unit="mm",
        scale=1000.0,
    )

    auto_sweep_lo = max(10.0, base.sweep_angle_deg - 25.0)
    auto_sweep_hi = min(68.0, base.sweep_angle_deg + 12.0)
    if auto_sweep_hi <= auto_sweep_lo + 5.0:
        auto_sweep_lo, auto_sweep_hi = 15.0, 65.0
    sweep_lo, sweep_hi = _apply_manual_bound_pair(
        "sweep angle",
        auto_sweep_lo,
        auto_sweep_hi,
        config.min_sweep_angle_deg if config is not None else None,
        config.max_sweep_angle_deg if config is not None else None,
        hard_min=-15.0,
        hard_max=75.0,
        min_gap=2.0,
        unit="deg",
        scale=1.0,
    )

    t0 = max(fin.thickness, 0.0008)
    auto_thick_lo = max(0.0005, round(min(fin.thickness, max(0.001, 0.5 * t0)), 6))
    mach = config.mach if config is not None else 0.80
    alt = config.altitude_m if config is not None else 500.0
    shear_mod = config.fin_shear_modulus_pa if config is not None else 15.0e9
    min_sf = config.min_flutter_sf if config is not None else 2.0
    eps_mode = config.flutter_epsilon_mode if config is not None else "swept_centroid"
    t_flut = t0
    if min_sf > 0.0:
        v_base = compute_fin_flutter_speed(
            base,
            altitude_m=alt,
            shear_modulus_pa=shear_mod,
            epsilon_mode=eps_mode,
        )
        v_req = min_sf * mach * compute_atmosphere(alt).speed_of_sound_m_s
        t_ref = max(base.thickness, 1e-5)
        t_flut = t_ref * ((v_req / max(v_base, 1e-6)) ** (2.0 / 3.0))

    max_phys_thick = min(0.025, 0.25 * root_hi)
    auto_thick_hi = min(max_phys_thick, max(0.008, 2.2 * t0, 1.30 * t_flut))
    if (
        (config is None or config.max_thickness_m is None)
        and auto_thick_hi <= auto_thick_lo + 0.0005
    ):
        auto_thick_hi = min(0.05, 0.25 * root_hi, max(auto_thick_hi, auto_thick_lo * 1.5 + 0.002))

    thick_lo, thick_hi = _apply_manual_bound_pair(
        "fin thickness",
        auto_thick_lo,
        auto_thick_hi,
        config.min_thickness_m if config is not None else None,
        config.max_thickness_m if config is not None else None,
        hard_min=0.0005,
        hard_max=0.05,
        min_gap=(
            0.0002
            if (config is not None and config.max_thickness_m is not None)
            else 0.0005
        ),
        unit="mm",
        scale=1000.0,
    )

    return FinDesignBounds(
        root_chord=(root_lo, root_hi),
        tip_chord=(tip_lo, tip_hi),
        span=(span_lo, span_hi),
        sweep_angle_deg=(sweep_lo, sweep_hi),
        thickness=(thick_lo, thick_hi),
    )


def apply_candidate_to_rocket(
    rocket: RocketModel,
    target_ids: tuple[int, int, int],
    candidate: FinCandidate,
) -> RocketModel:
    """Immutably replace only the targeted FinSet while keeping all other stages fixed."""
    t_s, t_c, t_f = target_ids
    stages = list(rocket.stages)
    target_stage = stages[t_s]
    comps = list(target_stage.components)
    target_comp = comps[t_c]
    fins = list(target_comp.fins)
    orig = fins[t_f]

    # Anchor trailing edge (orig.root_te_x / orig.global_root_te_x) so fin stays aft at stage base
    new_local_le = orig.root_te_x - candidate.root_chord
    new_global_le = orig.global_root_te_x - candidate.root_chord
    new_fin = replace(
        orig,
        root_chord=candidate.root_chord,
        tip_chord=candidate.tip_chord,
        span=candidate.span,
        sweep_length=candidate.sweep_length,
        thickness=candidate.thickness,
        cross_section=candidate.cross_section,
        root_le_x=new_local_le,
        global_root_le_x=new_global_le,
    )
    fins[t_f] = new_fin
    comps[t_c] = replace(target_comp, fins=tuple(fins))
    stages[t_s] = replace(target_stage, components=tuple(comps))
    return replace(rocket, stages=tuple(stages))


def _set_or_create_text(parent: ET.Element, tag: str, value: str) -> None:
    child = parent.find(tag)
    if child is None:
        child = ET.SubElement(parent, tag)
    child.text = value


def _shift_fore_anchored_position(fin_el: ET.Element, delta_chord: float) -> None:
    """Keep fin trailing edge fixed when an .ork file uses top/absolute positioning."""
    for tag, attr in (("position", "type"), ("axialoffset", "method")):
        el = fin_el.find(tag)
        if el is None:
            continue
        mode = (el.attrib.get(attr) or "bottom").strip().lower()
        if mode in {"top", "absolute"}:
            cur = _clean_float(el.text, 0.0)
            el.text = f"{cur + delta_chord:.8g}"
        elif mode == "middle":
            cur = _clean_float(el.text, 0.0)
            el.text = f"{cur + 0.5 * delta_chord:.8g}"


def write_modified_ork(
    source_ork: Path,
    dest_ork: Path,
    target_ids: tuple[int, int, int],
    candidate: FinCandidate,
) -> Path:
    """
    Write an updated OpenRocket (.ork) file preserving format and all other stages.

    Updates `<thickness>` only when modified relative to the baseline fin element.
    Supports both plain XML and ZIP-packaged `.ork` containers identically.
    """
    src = Path(source_ork)
    dst = Path(dest_ork)
    dst.parent.mkdir(parents=True, exist_ok=True)
    root = _load_xml_root(src)

    rocket_el = root.find("rocket")
    if rocket_el is None:
        raise Ork2CfdError(f"Missing <rocket> root element in '{src}'.")
    r_subs = rocket_el.find("subcomponents")
    if r_subs is None:
        raise Ork2CfdError(f"Missing <subcomponents> under <rocket> in '{src}'.")

    def _stage_body_elems(st_el: ET.Element) -> list[ET.Element]:
        st_sub = st_el.find("subcomponents")
        if st_sub is None:
            return []
        return [
            el
            for el in st_sub
            if el.tag.lower() in _BODY_TAGS and _clean_float(el.findtext("length"), 0.0) > 0.0
        ]

    stages = [st for st in r_subs.findall("stage") if _stage_body_elems(st)]
    if not stages:
        stages = r_subs.findall("stage")
    t_s, t_c, t_f = target_ids
    if not (0 <= t_s < len(stages)):
        raise Ork2CfdError(f"Target stage index {t_s} out of range for '{src}'.")

    body_elems = _stage_body_elems(stages[t_s])
    if not (0 <= t_c < len(body_elems)):
        raise Ork2CfdError(f"Target component index {t_c} out of range in stage {t_s}.")

    comp_subs = body_elems[t_c].find("subcomponents")
    if comp_subs is None:
        raise Ork2CfdError(f"Component {t_c} has no <subcomponents>.")
    fin_elems = [el for el in comp_subs if el.tag.lower() in _FIN_TAGS]
    if not (0 <= t_f < len(fin_elems)):
        raise Ork2CfdError(f"Target fin index {t_f} out of range in component {t_c}.")

    fin_el = fin_elems[t_f]
    orig_root = _clean_float(fin_el.findtext("rootchord"), candidate.root_chord)
    delta_chord = orig_root - candidate.root_chord
    if abs(delta_chord) > 1e-9:
        _shift_fore_anchored_position(fin_el, delta_chord)

    _set_or_create_text(fin_el, "rootchord", f"{candidate.root_chord:.8g}")
    _set_or_create_text(fin_el, "tipchord", f"{candidate.tip_chord:.8g}")
    _set_or_create_text(fin_el, "height", f"{candidate.span:.8g}")
    _set_or_create_text(fin_el, "sweeplength", f"{candidate.sweep_length:.8g}")
    _set_or_create_text(
        fin_el,
        "crosssection",
        _XML_CROSS_SECTION_NAMES[candidate.cross_section],
    )
    thick_text = fin_el.findtext("thickness")
    if thick_text is not None:
        orig_thick = _clean_float(thick_text, candidate.thickness)
        if abs(candidate.thickness - orig_thick) > 1e-9:
            _set_or_create_text(fin_el, "thickness", f"{candidate.thickness:.8g}")
    elif abs(candidate.thickness - 0.003) > 1e-9:
        _set_or_create_text(fin_el, "thickness", f"{candidate.thickness:.8g}")

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    raw = src.read_bytes()
    if raw.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(raw), "r") as z_in:
            file_names = [
                n
                for n in z_in.namelist()
                if not n.endswith("/")
                and not any(part.startswith("__MACOSX") for part in n.split("/"))
            ]
            target_name = next(
                (n for n in file_names if Path(n).name.lower() == "rocket.ork"),
                None,
            )
            if target_name is None:
                target_name = next(
                    (
                        n
                        for n in file_names
                        if n.lower().endswith(".ork") or n.lower().endswith(".xml")
                    ),
                    file_names[0],
                )
            with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as z_out:
                for info in z_in.infolist():
                    data = xml_bytes if info.filename == target_name else z_in.read(info.filename)
                    z_out.writestr(info, data)
    else:
        dst.write_bytes(xml_bytes)

    return dst
