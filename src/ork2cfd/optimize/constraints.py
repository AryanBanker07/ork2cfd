"""Analytical aerodynamic stability (Barrowman CP) and structural fin constraints."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from ..models.rocket import BodyComponent, FinSet, RocketModel
from ..parser.ork_parser import _clean_float, _load_xml_root, _resolve_axial_span
from ..physics.atmosphere import compute_atmosphere
from .models import FinCandidate, FinOptimizationConfig, StabilityReport

_TYPICAL_PROPELLANT_DENSITY_KG_M3 = 1550.0
_SHELL_AREAL_DENSITY_KG_M2 = 0.0025 * 1600.0


def compute_barrowman_cp(rocket: RocketModel) -> tuple[float, float]:
    """Compute subsonic Barrowman center of pressure X_cp (m) and total C_Na (/rad)."""
    s_ref = max(rocket.reference_area, 1e-9)
    d_ref = max(rocket.max_diameter, 1e-6)
    cna_total = 0.0
    moment_total = 0.0

    for comp in rocket.all_components:
        if comp.component_type in {"nosecone", "transition"} and comp.length > 0.0:
            a1 = math.pi * comp.fore_radius**2
            a2 = math.pi * comp.aft_radius**2
            da = a2 - a1
            if abs(da) > 1e-12:
                n_steps = 200
                dx = comp.length / n_steps
                vol = sum(
                    math.pi * (comp.radius_at_local_x((i + 0.5) * dx) ** 2) * dx
                    for i in range(n_steps)
                )
                cna_comp = 2.0 * da / s_ref
                xcp_comp = comp.axial_start + (comp.length * a2 - vol) / da
                cna_total += cna_comp
                moment_total += cna_comp * xcp_comp

        for fin in comp.fins:
            if fin.fin_count <= 0 or fin.span <= 0.0 or fin.root_chord <= 0.0:
                continue
            x_mid = 0.5 * (max(0.0, fin.root_le_x) + min(comp.length, fin.root_te_x))
            r_body = comp.radius_at_local_x(x_mid)
            k_fb = 1.0 + r_body / max(fin.span + r_body, 1e-9)
            chord_sum = max(fin.root_chord + fin.tip_chord, 1e-9)
            mid_chord_offset = fin.sweep_length + 0.5 * (fin.tip_chord - fin.root_chord)
            l_fin = math.hypot(fin.span, mid_chord_offset)
            denom = 1.0 + math.sqrt(1.0 + (2.0 * l_fin / chord_sum) ** 2)
            cna_fin = k_fb * (4.0 * fin.fin_count * (fin.span / d_ref) ** 2) / denom
            xcp_fin = (
                fin.global_root_le_x
                + (fin.sweep_length / 3.0) * (fin.root_chord + 2.0 * fin.tip_chord) / chord_sum
                + (1.0 / 6.0)
                * (fin.root_chord + fin.tip_chord - (fin.root_chord * fin.tip_chord) / chord_sum)
            )
            cna_total += cna_fin
            moment_total += cna_fin * xcp_fin

    if abs(cna_total) < 1e-9:
        return 0.5 * rocket.total_length, 0.0
    return moment_total / cna_total, cna_total


def _local_component_centroid(
    elem: ET.Element,
    parent_length: float,
    parent_start_x: float,
    default_len: float,
) -> float:
    """Resolve global axial centroid of an internal OpenRocket subcomponent."""
    pos_el = elem.find("position")
    if pos_el is None:
        pos_el = elem.find("axialoffset")
    method = "top"
    offset = 0.0
    if pos_el is not None:
        method = (pos_el.attrib.get("type") or pos_el.attrib.get("method") or "top").strip().lower()
        offset = _clean_float(pos_el.text, 0.0)
    sub_len = max(0.0, _clean_float(elem.findtext("length"), default_len))
    le_x, te_x = _resolve_axial_span(method, offset, sub_len, parent_length, parent_start_x)
    return parent_start_x + 0.5 * (le_x + te_x)


def estimate_cg_from_ork(ork_path: Path, stage_selection: str = "all") -> tuple[float, str]:
    """
    Estimate loaded center of gravity X_cg (m from nose tip) from .ork mass & motor tags.

    Uses explicit `<overridemass>`, `<mass>`, and loaded motor cylinder volume approximations
    when exact OpenRocket simulation CG data is absent from the XML.
    """
    root = _load_xml_root(ork_path)
    rocket_el = root.find("rocket")
    if rocket_el is None:
        return 0.0, "heuristic_fallback"
    subs = rocket_el.find("subcomponents")
    if subs is None:
        return 0.0, "heuristic_fallback"

    def _stage_has_body(st_el: ET.Element) -> bool:
        st_sub = st_el.find("subcomponents")
        if st_sub is None:
            return False
        return any(
            el.tag.lower() in {"nosecone", "bodytube", "transition"}
            and _clean_float(el.findtext("length"), 0.0) > 0.0
            for el in st_sub
        )

    stage_elems = [s for s in subs.findall("stage") if _stage_has_body(s)]
    if not stage_elems:
        stage_elems = subs.findall("stage")
    sel = stage_selection.strip().lower()
    if sel in {"", "all"} or len(stage_elems) <= 1:
        active_stages = stage_elems
    elif sel == "sustainer":
        active_stages = [stage_elems[0]]
    elif sel == "booster":
        active_stages = [stage_elems[-1]]
    elif sel.startswith("stage_") and sel[6:].isdigit():
        idx = int(sel[6:]) - 1
        active_stages = [stage_elems[idx]] if 0 <= idx < len(stage_elems) else stage_elems
    elif sel.isdigit():
        idx = int(sel) - 1
        active_stages = [stage_elems[idx]] if 0 <= idx < len(stage_elems) else stage_elems
    elif sel.startswith("up_to_") and sel[6:].isdigit():
        k = int(sel[6:])
        active_stages = stage_elems[:k] if 1 <= k <= len(stage_elems) else stage_elems
    else:
        matched = [s for s in stage_elems if (s.findtext("name") or "").strip().lower() == sel]
        active_stages = [matched[0]] if matched else stage_elems

    total_mass = 0.0
    moment_x = 0.0
    cursor_x = 0.0
    seen_mmounts: set[int] = set()

    def _accum_motormount(mm_el: ET.Element, p_len: float, p_start: float) -> None:
        nonlocal total_mass, moment_x
        if id(mm_el) in seen_mmounts:
            return
        seen_mmounts.add(id(mm_el))
        overhang = _clean_float(mm_el.findtext("overhang"), 0.0)
        for mot in mm_el.findall("motor"):
            m_dia = _clean_float(mot.findtext("diameter"), 0.075)
            m_len = _clean_float(mot.findtext("length"), 0.5)
            m_mass = 0.25 * math.pi * (m_dia**2) * m_len * _TYPICAL_PROPELLANT_DENSITY_KG_M3
            m_cg = p_start + p_len + overhang - 0.5 * m_len
            total_mass += m_mass
            moment_x += m_mass * m_cg

    def _accum_subcomponents(sub_el: ET.Element, p_len: float, p_start: float) -> None:
        nonlocal total_mass, moment_x
        for sc in sub_el:
            sc_tag = sc.tag.lower()
            if sc_tag == "motormount":
                _accum_motormount(sc, p_len, p_start)
            elif sc_tag == "innertube":
                t_len = max(0.0, _clean_float(sc.findtext("length"), p_len))
                pos_el = sc.find("position")
                if pos_el is None:
                    pos_el = sc.find("axialoffset")
                method = "bottom"
                offset = 0.0
                if pos_el is not None:
                    method = (
                        (pos_el.attrib.get("type") or pos_el.attrib.get("method") or "bottom")
                        .strip()
                        .lower()
                    )
                    offset = _clean_float(pos_el.text, 0.0)
                le_x, _te_x = _resolve_axial_span(method, offset, t_len, p_len, p_start)
                t_start = p_start + le_x
                mm_inner = sc.find("motormount")
                if mm_inner is not None:
                    _accum_motormount(mm_inner, t_len, t_start)
                inner_sub = sc.find("subcomponents")
                if inner_sub is not None:
                    _accum_subcomponents(inner_sub, t_len, t_start)
            elif sc_tag == "masscomponent":
                sc_mass = _clean_float(sc.findtext("mass"), 0.0)
                if sc_mass > 0.0:
                    cx = _local_component_centroid(sc, p_len, p_start, 0.1)
                    total_mass += sc_mass
                    moment_x += sc_mass * cx
            elif sc_tag in {"bulkhead", "centeringring"}:
                sc_mass = _clean_float(sc.findtext("overridemass"), 0.0)
                if sc_mass > 0.0:
                    cx = _local_component_centroid(sc, p_len, p_start, 0.02)
                    total_mass += sc_mass
                    moment_x += sc_mass * cx
            else:
                nested_sub = sc.find("subcomponents")
                if nested_sub is not None:
                    _accum_subcomponents(nested_sub, p_len, p_start)

    for st_el in active_stages:
        st_sub = st_el.find("subcomponents")
        if st_sub is None:
            continue
        for comp in st_sub:
            tag = comp.tag.lower()
            if tag not in {"nosecone", "bodytube", "transition"}:
                continue
            comp_len = max(0.0, _clean_float(comp.findtext("length"), 0.0))
            if comp_len <= 0.0:
                continue
            override_m = comp.findtext("overridemass")
            if override_m is not None:
                c_mass = _clean_float(override_m, 0.0)
            else:
                r = max(
                    _clean_float(comp.findtext("radius"), 0.0),
                    _clean_float(comp.findtext("aftradius"), 0.0),
                    _clean_float(comp.findtext("foreradius"), 0.0),
                )
                c_mass = 2.0 * math.pi * max(r, 0.02) * comp_len * _SHELL_AREAL_DENSITY_KG_M2
            if c_mass > 0.0:
                total_mass += c_mass
                moment_x += c_mass * (cursor_x + 0.5 * comp_len)

            mmount = comp.find("motormount")
            if mmount is not None:
                _accum_motormount(mmount, comp_len, cursor_x)

            c_sub = comp.find("subcomponents")
            if c_sub is not None:
                _accum_subcomponents(c_sub, comp_len, cursor_x)

            cursor_x += comp_len

    if total_mass <= 1e-6:
        return 0.55 * max(cursor_x, 0.1), "heuristic_fallback"
    return moment_x / total_mass, "ork_xml_mass_estimate"


_SEA_LEVEL_PRESSURE_PA = 101325.0
_GAMMA_AIR = 1.4
_MIN_EFFECTIVE_EPSILON = 0.01

FLUTTER_FORMULA_DISPLAY = (
    "V_f = a * sqrt(G_E / [(Y * A^3 / ((t/c_r)^3 * (A + 2))) * ((λ + 1) / 2) * (P / P_o)]), "
    "Y = 24 * ε * k * P_o / π"
)


def normalize_flutter_epsilon_mode(mode: str | None) -> str:
    """Validate and normalize the fin flutter epsilon calculation mode."""
    norm = (mode or "swept_centroid").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in {"symmetric", "fixed", "fixed_0.25", "0.25", "constant"}:
        return "symmetric"
    if norm in {"swept_centroid", "swept", "centroid", "bennett", "trapezoid"}:
        return "swept_centroid"
    raise ValueError(
        f"Unsupported flutter_epsilon_mode {mode!r}. "
        "Expected 'swept_centroid' or 'symmetric'."
    )


def compute_fin_flutter_terms(
    fin: FinSet | FinCandidate,
    epsilon_mode: str = "swept_centroid",
) -> tuple[float, float, float]:
    """
    Compute chordwise fin centroid C_x (m), offset epsilon, and pressure constant Y (Pa).

    Follows NACA TN 4197 / John K. Bennett (Peak of Flight #615 & #617):
        C_x = (c_r^2 + c_r*c_t + c_t^2 + m*(c_r + 2*c_t)) / (3 * (c_r + c_t))
        epsilon = C_x / c_r - 0.25   (swept_centroid)  |  0.25   (symmetric)
        Y = 24 * epsilon_eff * k * P_o / pi   (k = 1.4, P_o = 101325 Pa)
    """
    mode = normalize_flutter_epsilon_mode(epsilon_mode)
    c_r = max(fin.root_chord, 1e-4)
    c_t = max(fin.tip_chord, 0.0)
    m = float(fin.sweep_length)
    cx_m = (c_r * c_r + c_r * c_t + c_t * c_t + m * (c_r + 2.0 * c_t)) / max(
        3.0 * (c_r + c_t), 1e-12
    )
    epsilon = 0.25 if mode == "symmetric" else (cx_m / c_r - 0.25)
    eps_eff = max(epsilon, _MIN_EFFECTIVE_EPSILON)
    y_pa = (24.0 * eps_eff * _GAMMA_AIR * _SEA_LEVEL_PRESSURE_PA) / math.pi
    return cx_m, epsilon, y_pa


def compute_fin_flutter_speed(
    fin: FinSet | FinCandidate,
    altitude_m: float,
    shear_modulus_pa: float = 15.0e9,
    epsilon_mode: str = "swept_centroid",
) -> float:
    """
    Compute updated NACA TN 4197 / Bennett (PoF #615 & #617) fin flutter speed (m/s).

    Formula:
        V_f = a * sqrt(G_E / [(Y * A^3 / ((t / c_r)^3 * (A + 2))) * ((lambda + 1) / 2) * (P / P_o)])
        Y   = 24 * epsilon * k * P_o / pi

    This corrects the sqrt(2) double-division error in Peak of Flight #291 (1.337 / 2)
    and accounts for swept trapezoidal fin centroid shift via epsilon = C_x / c_r - 0.25
    when epsilon_mode='swept_centroid' (or fixed epsilon = 0.25 when 'symmetric').
    """
    atmo = compute_atmosphere(altitude_m)
    c_r = max(fin.root_chord, 1e-4)
    c_t = max(fin.tip_chord, 0.0)
    span = max(fin.span, 1e-4)
    thick = max(fin.thickness, 1e-5)

    area = 0.5 * (c_r + c_t) * span
    aspect_ratio = (span * span) / max(area, 1e-9)
    taper = c_t / c_r
    t_over_c = thick / c_r
    _cx_m, _epsilon, y_pa = compute_fin_flutter_terms(fin, epsilon_mode=epsilon_mode)
    p_ratio = atmo.pressure_pa / _SEA_LEVEL_PRESSURE_PA

    denom = (
        (y_pa * (aspect_ratio**3)) / max((t_over_c**3) * (aspect_ratio + 2.0), 1e-18)
    ) * (0.5 * (taper + 1.0)) * p_ratio
    ratio = max(shear_modulus_pa, 1.0) / max(denom, 1e-9)
    return atmo.speed_of_sound_m_s * math.sqrt(ratio)


_DEFAULT_SHEAR_LABELS: dict[float, str] = {
    15.0: "High-Mod +-45 deg CF",
    12.0: "Std +-45 deg CF",
    8.0: "Quasi-Iso CF",
    5.3: "G10 / 0-90 deg CF",
}


@dataclass(frozen=True)
class FlutterThicknessSensitivity:
    """Required constant-plate fin thickness for target flutter FOS at a given shear modulus."""

    shear_modulus_gpa: float
    label: str
    required_thickness_mm: float


@dataclass(frozen=True)
class MachConeDiagnostics:
    """Supersonic/transonic leading-edge Mach-cone wave drag regime diagnostics."""

    mach: float
    mach_cone_sweep_deg: float
    sweep_angle_deg: float
    normal_mach: float
    is_subsonic_leading_edge: bool


def compute_flutter_thickness_sensitivity(
    fin: FinSet | FinCandidate,
    *,
    mach: float,
    altitude_m: float,
    target_fos: float = 2.0,
    shear_moduli_gpa: tuple[float, ...] = (15.0, 12.0, 8.0, 5.3),
    epsilon_mode: str = "swept_centroid",
) -> tuple[FlutterThicknessSensitivity, ...]:
    """Compute required flat-plate fin thickness (mm) vs laminate shear modulus G_E."""
    atmo = compute_atmosphere(altitude_m)
    v_flight = max(float(mach) * atmo.speed_of_sound_m_s, 1e-6)
    t_ref_m = max(float(fin.thickness), 1e-5)
    fos_req = max(float(target_fos), 0.1)
    rows: list[FlutterThicknessSensitivity] = []
    for g_gpa in shear_moduli_gpa:
        vf_ref = compute_fin_flutter_speed(
            fin,
            altitude_m=altitude_m,
            shear_modulus_pa=float(g_gpa) * 1e9,
            epsilon_mode=epsilon_mode,
        )
        fos_ref = max(vf_ref / v_flight, 1e-9)
        t_req_mm = t_ref_m * ((fos_req / fos_ref) ** (2.0 / 3.0)) * 1000.0
        lbl = _DEFAULT_SHEAR_LABELS.get(round(float(g_gpa), 2), f"{g_gpa:g} GPa")
        rows.append(
            FlutterThicknessSensitivity(
                shear_modulus_gpa=float(g_gpa),
                label=lbl,
                required_thickness_mm=round(t_req_mm, 2),
            )
        )
    return tuple(rows)


def compute_mach_cone_diagnostics(
    mach: float,
    sweep_angle_deg: float,
) -> MachConeDiagnostics:
    """Evaluate leading-edge normal Mach number relative to the freestream Mach cone."""
    m = float(mach)
    sw = float(sweep_angle_deg)
    cone_sweep = math.degrees(math.acos(1.0 / m)) if m > 1.0 else 0.0
    m_normal = m * math.cos(math.radians(sw))
    return MachConeDiagnostics(
        mach=round(m, 4),
        mach_cone_sweep_deg=round(cone_sweep, 2),
        sweep_angle_deg=round(sw, 2),
        normal_mach=round(m_normal, 3),
        is_subsonic_leading_edge=(m_normal < 1.0),
    )


def evaluate_constraints(
    rocket: RocketModel,
    target_fin: FinSet,
    parent_comp: BodyComponent,
    candidate: FinCandidate,
    cg_x_m: float,
    cg_source: str,
    config: FinOptimizationConfig,
) -> StabilityReport:
    """Evaluate geometry, optional fixed thickness, Barrowman >= min SM, and flutter."""
    violations: list[str] = []

    if (
        "thickness" not in config.active_params
        and abs(candidate.thickness - target_fin.thickness) > 1e-9
    ):
        violations.append(
            f"thickness_changed ({candidate.thickness*1000:.2f} != "
            f"{target_fin.thickness*1000:.2f} mm)"
        )
    if candidate.thickness < 0.0005 - 1e-9:
        violations.append(f"thickness_too_small ({candidate.thickness*1000:.2f} mm < 0.50 mm)")
    if candidate.thickness > 0.25 * max(candidate.root_chord, 1e-4) + 1e-9:
        violations.append(
            f"thickness_exceeds_chord_ratio ({candidate.thickness*1000:.2f} mm > "
            f"0.25 * root_chord)"
        )
    if candidate.root_chord <= 0.02:
        violations.append(f"root_chord_too_small ({candidate.root_chord*1000:.1f} mm)")
    if candidate.tip_chord < 0.015:
        violations.append(f"tip_chord_too_small ({candidate.tip_chord*1000:.1f} mm < 15 mm)")
    max_taper = max(0.01, min(1.0, float(config.max_taper_ratio)))
    if candidate.tip_chord > max_taper * candidate.root_chord + 1e-6:
        if max_taper >= 1.0 - 1e-9:
            violations.append("tip_chord_exceeds_root_chord")
        else:
            taper_val = candidate.tip_chord / max(candidate.root_chord, 1e-6)
            violations.append(
                f"taper_ratio_exceeds_max ({taper_val:.3f} > {max_taper:.3f})"
            )
    if candidate.span <= 0.02:
        violations.append(f"span_too_small ({candidate.span*1000:.1f} mm)")
    if not (-15.0 <= candidate.sweep_angle_deg <= 75.0):
        violations.append(f"sweep_angle_out_of_range ({candidate.sweep_angle_deg:.1f} deg)")

    new_local_le = target_fin.root_te_x - candidate.root_chord
    if new_local_le < -0.005:
        violations.append(
            f"root_chord_overhangs_fore_tube (local LE={new_local_le:.3f} m "
            f"on '{parent_comp.name}')"
        )
    if config.max_aft_overhang_m is not None:
        overhang = candidate.sweep_length + candidate.tip_chord - candidate.root_chord
        if overhang > config.max_aft_overhang_m + 1e-6:
            violations.append(
                f"aft_overhang_exceeds_max ({overhang * 1000:.1f} mm > "
                f"{config.max_aft_overhang_m * 1000:.1f} mm)"
            )

    x_cp_m, cna_total = compute_barrowman_cp(rocket)
    d_ref = max(rocket.max_diameter, 1e-6)
    static_margin_cal = (x_cp_m - cg_x_m) / d_ref
    if static_margin_cal < config.min_static_margin_cal:
        violations.append(
            f"static_margin {static_margin_cal:.2f} cal < {config.min_static_margin_cal:.2f} cal"
        )

    _cx_m, flutter_eps, flutter_y_pa = compute_fin_flutter_terms(
        candidate,
        epsilon_mode=config.flutter_epsilon_mode,
    )
    v_flutter = compute_fin_flutter_speed(
        candidate,
        altitude_m=config.altitude_m,
        shear_modulus_pa=config.fin_shear_modulus_pa,
        epsilon_mode=config.flutter_epsilon_mode,
    )
    atmo = compute_atmosphere(config.altitude_m)
    v_flight = max(config.mach * atmo.speed_of_sound_m_s, 1e-6)
    flutter_fos = v_flutter / v_flight
    if config.min_flutter_sf > 0.0:
        v_req = config.min_flutter_sf * v_flight
        if v_flutter < v_req:
            violations.append(
                f"flutter_speed {v_flutter:.1f} < {v_req:.1f} m/s "
                f"(FOS {flutter_fos:.2f} < {config.min_flutter_sf:.2f})"
            )

    return StabilityReport(
        x_cp_m=x_cp_m,
        x_cg_m=cg_x_m,
        cg_source=cg_source,
        cna_total=cna_total,
        static_margin_cal=static_margin_cal,
        v_flutter_m_s=v_flutter,
        feasible=(len(violations) == 0),
        violations=tuple(violations),
        flutter_fos=flutter_fos,
        flutter_epsilon=flutter_eps,
        flutter_y_pa=flutter_y_pa,
    )
