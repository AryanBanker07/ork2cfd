"""Headless OpenRocket Java simulation bridge for pre-CFD multi-variable fin optimization."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..models.rocket import BodyComponent, FinCrossSection, FinSet, RocketModel
from ..parser import parse_ork_file
from ..physics.atmosphere import compute_atmosphere
from .constraints import evaluate_constraints
from .models import (
    ACTIVE_CONTINUOUS_PARAMS,
    AnalyticPreoptSummary,
    FinCandidate,
    FinDesignBounds,
    FinOptimizationConfig,
    StabilityReport,
)
from .parameterizer import (
    apply_candidate_to_rocket,
    candidate_from_fin,
    default_bounds_for_fin,
    resolve_target_fin,
)
from .surrogate import find_analytic_optimal_candidate, search_constrained_optimum

_OR_INSTALL_DIRS: tuple[Path, ...] = (
    Path(r"C:\Program Files\OpenRocket"),
    Path(r"C:\Program Files (x86)\OpenRocket"),
    Path.home() / "AppData" / "Local" / "OpenRocket",
)


def detect_openrocket_installation() -> tuple[Path | None, Path | None]:
    """Locate an installed OpenRocket JAR and compatible JVM shared library."""
    env_jar = os.environ.get("OPENROCKET_JAR")
    jar_candidates: list[Path] = []
    if env_jar:
        jar_candidates.append(Path(env_jar))
    for root in _OR_INSTALL_DIRS:
        jar_candidates.append(root / "jar" / "OpenRocket-24.12.jar")
        jar_dir = root / "jar"
        if jar_dir.is_dir():
            jar_candidates.extend(sorted(jar_dir.glob("OpenRocket-*.jar")))
        jar_candidates.append(root / "OpenRocket.jar")

    jar_path = next((p for p in jar_candidates if p.is_file()), None)

    env_jvm = os.environ.get("OPENROCKET_JVM") or os.environ.get("JAVA_HOME")
    jvm_candidates: list[Path] = []
    if env_jvm:
        p_jvm = Path(env_jvm)
        if p_jvm.is_file():
            jvm_candidates.append(p_jvm)
        else:
            jvm_candidates.extend(
                [
                    p_jvm / "bin" / "server" / "jvm.dll",
                    p_jvm / "bin" / "client" / "jvm.dll",
                    p_jvm / "lib" / "server" / "libjvm.so",
                ]
            )
    for root in _OR_INSTALL_DIRS:
        jvm_candidates.extend(
            [
                root / "jre" / "bin" / "server" / "jvm.dll",
                root / "jre" / "bin" / "client" / "jvm.dll",
                root / "jre" / "lib" / "server" / "libjvm.so",
            ]
        )

    jvm_path = next((p for p in jvm_candidates if p.is_file()), None)
    return jar_path, jvm_path


def _find_descendant_finset(node: Any, parent_name: str, fin_name: str, tfs_cls: Any) -> Any | None:
    """Recursively locate a Java TrapezoidFinSet matching (parent_name, fin_name)."""
    n_children = int(node.getChildCount())
    node_name = str(node.getName() or "").strip().lower()
    for i in range(n_children):
        child = node.getChild(i)
        if isinstance(child, tfs_cls):
            c_name = str(child.getName() or "").strip().lower()
            if c_name == fin_name.strip().lower() and node_name == parent_name.strip().lower():
                return child
        hit = _find_descendant_finset(child, parent_name, fin_name, tfs_cls)
        if hit is not None:
            return hit
    return None


def _collect_all_finsets(node: Any, tfs_cls: Any, out: list[Any]) -> None:
    """Collect all Java TrapezoidFinSet instances below `node` in document order."""
    n_children = int(node.getChildCount())
    for i in range(n_children):
        child = node.getChild(i)
        if isinstance(child, tfs_cls):
            out.append(child)
        _collect_all_finsets(child, tfs_cls, out)


def _locate_java_target_fin(
    rocket_java: Any,
    full_stage_idx: int,
    parent_name: str,
    fin_name: str,
    tfs_cls: Any,
) -> Any:
    """Locate the target Java TrapezoidFinSet on the requested stage."""
    n_stages = int(rocket_java.getChildCount())
    if 0 <= full_stage_idx < n_stages:
        stage_node = rocket_java.getChild(full_stage_idx)
        exact = _find_descendant_finset(stage_node, parent_name, fin_name, tfs_cls)
        if exact is not None:
            return exact
        all_stage_fins: list[Any] = []
        _collect_all_finsets(stage_node, tfs_cls, all_stage_fins)
        for fin_obj in all_stage_fins:
            if str(fin_obj.getName() or "").strip().lower() == fin_name.strip().lower():
                return fin_obj
        if all_stage_fins:
            return all_stage_fins[0]

    for s_idx in range(n_stages):
        stage_node = rocket_java.getChild(s_idx)
        hit = _find_descendant_finset(stage_node, parent_name, fin_name, tfs_cls)
        if hit is not None:
            return hit
    raise RuntimeError(
        f"Could not locate Java TrapezoidFinSet '{fin_name}' under '{parent_name}'."
    )


def _boot_openrocket_classes(jar_path: Path, jvm_path: Path) -> dict[str, Any]:
    """Start JVM inside isolated worker process and resolve OpenRocket Java classes."""
    import jpype
    import jpype.imports  # noqa: F401

    if not jpype.isJVMStarted():
        jpype.startJVM(
            str(jvm_path),
            "-Djava.awt.headless=true",
            classpath=[str(jar_path)],
        )

    from com.google.inject import Guice, Module

    try:
        from info.openrocket.core.plugin import PluginModule
        from info.openrocket.core.startup import Application
        from info.openrocket.swing.startup import GuiModule

        gui_mod = GuiModule()
        injector = Guice.createInjector(jpype.JArray(Module)([gui_mod, PluginModule()]))
        Application.setInjector(injector)
        if hasattr(gui_mod, "startLoader"):
            gui_mod.startLoader()

        from info.openrocket.core.aerodynamics import (
            BarrowmanCalculator,
            FlightConditions,
        )
        from info.openrocket.core.document import OpenRocketDocument
        from info.openrocket.core.file import GeneralRocketLoader
        from info.openrocket.core.logging import WarningSet
        from info.openrocket.core.models.atmosphere import AtmosphericConditions
        from info.openrocket.core.rocketcomponent import FinSet, TrapezoidFinSet

        flavor = "openrocket_24"
    except Exception:
        from net.sf.openrocket.plugin import PluginModule
        from net.sf.openrocket.startup import Application, GuiModule

        gui_mod = GuiModule()
        injector = Guice.createInjector(jpype.JArray(Module)([gui_mod, PluginModule()]))
        Application.setInjector(injector)
        if hasattr(gui_mod, "startLoader"):
            gui_mod.startLoader()

        from net.sf.openrocket.aerodynamics import (
            BarrowmanCalculator,
            FlightConditions,
        )
        from net.sf.openrocket.document import OpenRocketDocument
        from net.sf.openrocket.file import GeneralRocketLoader
        from net.sf.openrocket.logging import WarningSet
        from net.sf.openrocket.models.atmosphere import AtmosphericConditions
        from net.sf.openrocket.rocketcomponent import FinSet, TrapezoidFinSet

        flavor = "openrocket_legacy"

    return {
        "flavor": flavor,
        "BarrowmanCalculator": BarrowmanCalculator,
        "FlightConditions": FlightConditions,
        "OpenRocketDocument": OpenRocketDocument,
        "GeneralRocketLoader": GeneralRocketLoader,
        "WarningSet": WarningSet,
        "AtmosphericConditions": AtmosphericConditions,
        "FinSet": FinSet,
        "TrapezoidFinSet": TrapezoidFinSet,
    }


def _apply_stage_activation(flight_cfg: Any, active_indices: list[int], total_stages: int) -> None:
    """Match Python stage_selection inside Java FlightConfiguration."""
    if not active_indices or len(active_indices) >= total_stages:
        flight_cfg.setAllStages()
    elif len(active_indices) == 1:
        flight_cfg.setOnlyStage(int(active_indices[0]))
    elif hasattr(flight_cfg, "clearAllStages") and hasattr(flight_cfg, "_setStageActive"):
        flight_cfg.clearAllStages()
        for idx in active_indices:
            flight_cfg._setStageActive(int(idx), True)
    else:
        flight_cfg.setOnlyStage(int(active_indices[-1]))


def _map_cross_section_enum(fin_set_cls: Any, cs: FinCrossSection) -> Any:
    """Map ork2cfd FinCrossSection onto OpenRocket FinSet.CrossSection enum."""
    enum_cls = fin_set_cls.CrossSection
    if cs == FinCrossSection.SQUARE:
        return enum_cls.SQUARE
    if cs == FinCrossSection.ROUNDED:
        return enum_cls.ROUNDED
    # OpenRocket Java CrossSection defines SQUARE, ROUNDED, AIRFOIL (no double_wedge).
    return enum_cls.AIRFOIL


def _run_worker_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute OpenRocket multi-variable Barrowman search inside the worker process."""
    t0 = time.perf_counter()
    ork_path = Path(str(payload["ork_path"]))
    jar_path = Path(str(payload["jar_path"]))
    jvm_path = Path(str(payload["jvm_path"]))

    cfg_dict = dict(payload["config"])
    cs_raw = [FinCrossSection(v) for v in cfg_dict.get("screen_cross_sections", ())]
    config = FinOptimizationConfig(
        stage_selection=str(cfg_dict["stage_selection"]),
        target_fin_stage=str(cfg_dict["target_fin_stage"]),
        active_params=tuple(cfg_dict["active_params"]),
        screen_cross_sections=tuple(cs_raw),
        mach=float(cfg_dict["mach"]),
        altitude_m=float(cfg_dict["altitude_m"]),
        aoa_deg=float(cfg_dict["aoa_deg"]),
        min_static_margin_cal=float(cfg_dict["min_static_margin_cal"]),
        cg_x_m=cfg_dict.get("cg_x_m"),
        fin_shear_modulus_pa=float(cfg_dict["fin_shear_modulus_pa"]),
        min_flutter_sf=float(cfg_dict["min_flutter_sf"]),
        flutter_epsilon_mode=str(cfg_dict.get("flutter_epsilon_mode", "swept_centroid")),
        max_taper_ratio=float(cfg_dict.get("max_taper_ratio", 1.0)),
        max_aft_overhang_m=cfg_dict.get("max_aft_overhang_m"),
        min_root_chord_m=cfg_dict.get("min_root_chord_m"),
        max_root_chord_m=cfg_dict.get("max_root_chord_m"),
        min_tip_chord_m=cfg_dict.get("min_tip_chord_m"),
        max_tip_chord_m=cfg_dict.get("max_tip_chord_m"),
        min_span_m=cfg_dict.get("min_span_m"),
        max_span_m=cfg_dict.get("max_span_m"),
        min_sweep_angle_deg=cfg_dict.get("min_sweep_angle_deg"),
        max_sweep_angle_deg=cfg_dict.get("max_sweep_angle_deg"),
        min_thickness_m=cfg_dict.get("min_thickness_m"),
        max_thickness_m=cfg_dict.get("max_thickness_m"),
        seed=int(cfg_dict["seed"]),
    )

    rocket_full = parse_ork_file(ork_path)
    full_stage_indices = rocket_full.resolve_stage_indices(config.stage_selection)
    rocket_eval = rocket_full.select_stages(config.stage_selection)
    target_ids, _stage, parent_comp, target_fin = resolve_target_fin(
        rocket_eval, config.target_fin_stage
    )
    full_stage_idx = full_stage_indices[target_ids[0]]

    bounds = default_bounds_for_fin(target_fin, parent_comp, config)
    baseline_cand = candidate_from_fin(target_fin)
    active_params = tuple(p for p in ACTIVE_CONTINUOUS_PARAMS if p in config.active_params)

    cg_x_m = float(payload["cg_x_m"])
    cg_source = str(payload["cg_source"])
    baseline_cg = cg_x_m

    def _stability(cand: FinCandidate) -> StabilityReport:
        mutated = apply_candidate_to_rocket(rocket_eval, target_ids, cand)
        return evaluate_constraints(
            mutated,
            target_fin,
            parent_comp,
            cand,
            cg_x_m=baseline_cg,
            cg_source=cg_source,
            config=config,
        )

    import jpype

    classes = _boot_openrocket_classes(jar_path, jvm_path)
    java_file = jpype.JClass("java.io.File")(str(ork_path.resolve()))
    loader = classes["GeneralRocketLoader"](java_file)
    doc = loader.load()
    rocket_java = doc.getRocket()
    flight_cfg = rocket_java.getSelectedConfiguration()
    total_stages = int(rocket_java.getChildCount())
    _apply_stage_activation(flight_cfg, full_stage_indices, total_stages)

    tfs = _locate_java_target_fin(
        rocket_java,
        full_stage_idx=full_stage_idx,
        parent_name=parent_comp.name,
        fin_name=target_fin.name,
        tfs_cls=classes["TrapezoidFinSet"],
    )
    orig_axial_method = str(tfs.getAxialMethod().name())
    orig_axial_offset = float(tfs.getAxialOffset())
    orig_root_chord = float(tfs.getRootChord())

    atmo = compute_atmosphere(config.altitude_m)
    ac = classes["AtmosphericConditions"]()
    ac.setPressure(float(atmo.pressure_pa))
    ac.setTemperature(float(atmo.temperature_k))
    cond = classes["FlightConditions"](flight_cfg)
    cond.setAtmosphericConditions(ac)
    cond.setMach(float(config.mach))
    cond.setAOA(math.radians(float(config.aoa_deg)))
    cond.setRollRate(0.0)
    calc = classes["BarrowmanCalculator"]()
    warn_cls = classes["WarningSet"]
    finset_cls = classes["FinSet"]

    eval_count = 0

    def _eval_openrocket_cd(cand: FinCandidate) -> float:
        nonlocal eval_count
        tfs.setRootChord(float(cand.root_chord))
        tfs.setTipChord(float(cand.tip_chord))
        tfs.setHeight(float(cand.span))
        tfs.setSweep(float(cand.sweep_length))
        tfs.setThickness(float(cand.thickness))
        tfs.setCrossSection(_map_cross_section_enum(finset_cls, cand.cross_section))

        if orig_axial_method in {"TOP", "AFTER", "ABSOLUTE"}:
            tfs.setAxialOffset(orig_axial_offset + (orig_root_chord - cand.root_chord))
        elif orig_axial_method == "MIDDLE":
            tfs.setAxialOffset(orig_axial_offset + 0.5 * (orig_root_chord - cand.root_chord))
        else:
            tfs.setAxialOffset(orig_axial_offset)

        forces = calc.getAerodynamicForces(flight_cfg, cond, warn_cls())
        eval_count += 1
        return float(forces.getCD())

    baseline_cd = _eval_openrocket_cd(baseline_cand)

    cross_sections: list[FinCrossSection] = [baseline_cand.cross_section]
    if config.screen_cross_sections:
        seen_or_enums: set[str] = set()
        filtered_cs: list[FinCrossSection] = []
        for cs in config.screen_cross_sections:
            or_key = (
                "AIRFOIL"
                if cs in {FinCrossSection.AIRFOIL, FinCrossSection.DOUBLE_WEDGE}
                else cs.value.upper()
            )
            if or_key not in seen_or_enums:
                seen_or_enums.add(or_key)
                filtered_cs.append(cs)
        cross_sections = filtered_cs or [baseline_cand.cross_section]

    (
        best_feasible_cand,
        best_feasible_cd,
        total_feasible,
        found_feasible,
    ) = search_constrained_optimum(
        bounds=bounds,
        active_params=active_params,
        cross_sections=cross_sections,
        baseline_candidate=baseline_cand,
        feasibility_fn=_stability,
        drag_fn=_eval_openrocket_cd,
        seed=config.seed,
    )
    if not found_feasible:
        best_feasible_cd = baseline_cd
        notes = "No strictly feasible fin geometry found inside current bounds."
    else:
        notes = (
            f"Multi-variable LHS + Nelder-Mead over OpenRocket {classes['flavor']} "
            "BarrowmanCalculator"
        )

    elapsed = time.perf_counter() - t0
    return {
        "engine": str(classes["flavor"]),
        "evaluations": int(eval_count),
        "feasible_count": int(total_feasible),
        "best_cd": round(float(best_feasible_cd), 6),
        "baseline_cd": round(float(baseline_cd), 6),
        "elapsed_sec": round(float(elapsed), 3),
        "best_candidate": best_feasible_cand.to_dict(),
        "openrocket_jar": str(jar_path),
        "fallback_reason": None,
        "notes": notes,
    }


def run_openrocket_preopt(
    ork_path: str | Path,
    rocket_eval: RocketModel,
    target_fin: FinSet,
    parent_comp: BodyComponent,
    bounds: FinDesignBounds,
    feasibility_fn: Callable[[FinCandidate], StabilityReport],
    config: FinOptimizationConfig,
    cg_x_m: float,
    cg_source: str,
    timeout_sec: float = 45.0,
) -> AnalyticPreoptSummary:
    """
    Find a strong multi-variable starting fin candidate before CFD starts.

    Runs headless OpenRocket `BarrowmanCalculator` global LHS + multi-start Nelder-Mead
    in an isolated subprocess when OpenRocket + JPype are available; otherwise falls back
    seamlessly to the built-in pure-Python `find_analytic_optimal_candidate` solver.
    """
    fallback_reason: str | None = None
    src_path = Path(ork_path)

    if not config.use_openrocket_sim:
        fallback_reason = "OpenRocket solver disabled by configuration (using pure-Python model)."
    elif not src_path.is_file():
        fallback_reason = f"Source .ork file missing: {src_path}"
    else:
        jar_path, jvm_path = detect_openrocket_installation()
        if jar_path is None or jvm_path is None:
            fallback_reason = "OpenRocket JAR/JRE not detected on this system."
        else:
            with tempfile.TemporaryDirectory(prefix="ork2cfd_or_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                req_path = tmp_root / "request.json"
                res_path = tmp_root / "response.json"
                req_payload = {
                    "ork_path": str(src_path.resolve()),
                    "jar_path": str(jar_path.resolve()),
                    "jvm_path": str(jvm_path.resolve()),
                    "cg_x_m": float(cg_x_m),
                    "cg_source": str(cg_source),
                    "config": {
                        "stage_selection": config.stage_selection,
                        "target_fin_stage": config.target_fin_stage,
                        "active_params": list(config.active_params),
                        "screen_cross_sections": [cs.value for cs in config.screen_cross_sections],
                        "mach": float(config.mach),
                        "altitude_m": float(config.altitude_m),
                        "aoa_deg": float(config.aoa_deg),
                        "min_static_margin_cal": float(config.min_static_margin_cal),
                        "cg_x_m": config.cg_x_m,
                        "fin_shear_modulus_pa": float(config.fin_shear_modulus_pa),
                        "min_flutter_sf": float(config.min_flutter_sf),
                        "flutter_epsilon_mode": str(config.flutter_epsilon_mode),
                        "max_taper_ratio": float(config.max_taper_ratio),
                        "max_aft_overhang_m": config.max_aft_overhang_m,
                        "min_root_chord_m": config.min_root_chord_m,
                        "max_root_chord_m": config.max_root_chord_m,
                        "min_tip_chord_m": config.min_tip_chord_m,
                        "max_tip_chord_m": config.max_tip_chord_m,
                        "min_span_m": config.min_span_m,
                        "max_span_m": config.max_span_m,
                        "min_sweep_angle_deg": config.min_sweep_angle_deg,
                        "max_sweep_angle_deg": config.max_sweep_angle_deg,
                        "min_thickness_m": config.min_thickness_m,
                        "max_thickness_m": config.max_thickness_m,
                        "seed": int(config.seed),
                    },
                }
                req_path.write_text(json.dumps(req_payload), encoding="utf-8")
                try:
                    env = os.environ.copy()
                    env.setdefault("JAVA_TOOL_OPTIONS", "-Djava.awt.headless=true")
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "ork2cfd.optimize.openrocket_bridge",
                            str(req_path),
                            str(res_path),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                        env=env,
                        check=False,
                    )
                    if proc.returncode == 0 and res_path.is_file():
                        summary = AnalyticPreoptSummary.from_dict(
                            json.loads(res_path.read_text(encoding="utf-8"))
                        )
                        cand = summary.best_candidate
                        # Clamp/preserve cross-section if fixed, and re-verify strict constraints.
                        if not config.screen_cross_sections:
                            cand = FinCandidate(
                                cross_section=target_fin.cross_section,
                                root_chord=cand.root_chord,
                                tip_chord=cand.tip_chord,
                                span=cand.span,
                                sweep_angle_deg=cand.sweep_angle_deg,
                                thickness=cand.thickness,
                            )
                        if feasibility_fn(cand).feasible:
                            return AnalyticPreoptSummary(
                                engine=summary.engine,
                                evaluations=summary.evaluations,
                                feasible_count=summary.feasible_count,
                                best_cd=summary.best_cd,
                                baseline_cd=summary.baseline_cd,
                                elapsed_sec=summary.elapsed_sec,
                                best_candidate=cand,
                                openrocket_jar=summary.openrocket_jar,
                                fallback_reason=None,
                                notes=summary.notes,
                            )
                        fallback_reason = (
                            "OpenRocket best candidate failed Python feasibility check."
                        )
                    else:
                        detail = (
                            proc.stderr or proc.stdout or f"exit {proc.returncode}"
                        ).strip()
                        last_ln = detail.splitlines()[-1][:160]
                        fallback_reason = f"OpenRocket subprocess failed: {last_ln}"
                except Exception as exc:
                    fallback_reason = f"OpenRocket subprocess exception: {exc}"

    return find_analytic_optimal_candidate(
        rocket=rocket_eval,
        target_fin=target_fin,
        target_ids=_find_target_ids(rocket_eval, parent_comp, target_fin),
        bounds=bounds,
        feasibility_fn=feasibility_fn,
        config=config,
        apply_fn=apply_candidate_to_rocket,
        fallback_reason=fallback_reason,
    )


def _find_target_ids(
    rocket: RocketModel,
    parent_comp: BodyComponent,
    target_fin: FinSet,
) -> tuple[int, int, int]:
    """Resolve exact `(stage_idx, comp_idx, fin_idx)` inside `rocket`."""
    for s_idx, st in enumerate(rocket.stages):
        for c_idx, comp in enumerate(st.components):
            if comp is parent_comp or (
                comp.name == parent_comp.name and abs(comp.start_x - parent_comp.start_x) < 1e-6
            ):
                for f_idx, fin in enumerate(comp.fins):
                    if fin is target_fin or fin.name == target_fin.name:
                        return (s_idx, c_idx, f_idx)
    raise RuntimeError(f"Unable to map target fin '{target_fin.name}' inside stage selection.")


def _main(argv: list[str] | None = None) -> int:
    """Subprocess CLI entry point for `ork2cfd.optimize.openrocket_bridge`."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print(
            "Usage: python -m ork2cfd.optimize.openrocket_bridge <req.json> <res.json>",
            file=sys.stderr,
        )
        return 2
    req_path, res_path = Path(args[0]), Path(args[1])
    payload = json.loads(req_path.read_text(encoding="utf-8"))
    result = _run_worker_payload(payload)
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
