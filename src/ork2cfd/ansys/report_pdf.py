"""Consolidated engineering PDF report generator for single and multi-run ork2cfd results."""

from __future__ import annotations

import io
import json
import xml.sax.saxutils as saxutils
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image as PilImage

from .ansys_gradients import find_ansys_gradient_images
from .post_plots import find_post_images
from .sweep_video import find_sweep_videos


def classify_aerodynamic_regime(mach: float) -> str:
    """Classify flight Mach number into standard aerodynamic speed regime."""
    m = float(mach)
    if m < 0.75:
        return "Subsonic"
    if m <= 1.25:
        return "Transonic"
    if m < 5.0:
        return "Supersonic"
    return "Hypersonic"


@dataclass(frozen=True)
class RunReportRecord:
    """Normalized achievement, configuration, and visual record for one ork2cfd run."""

    run_dir: Path
    run_name: str
    run_type: str
    rocket_name: str
    stage_label: str
    mach_values: tuple[float, ...]
    altitude_m: float | None
    aoa_deg: float | None
    regimes: tuple[str, ...]
    s_ref_m2: float | None
    sym_factor: float | None
    mesh_cells: int | None
    min_orth_quality: float | None
    wall_yplus_avg: float | None
    cfd_runs: tuple[dict[str, Any], ...] = ()
    mesh_convergence: dict[str, Any] | None = None
    fin_opt_summary: dict[str, Any] | None = None
    images: dict[str, Path] = field(default_factory=dict)
    sweep_videos: dict[str, Path] = field(default_factory=dict)
    verification_status: str | None = None


def _esc(text: object) -> str:
    """Escape plain text cleanly for ReportLab XML Paragraphs."""
    return saxutils.escape(str(text))


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _infer_stage_label(
    run_dir: Path,
    cfd_data: dict[str, Any] | None,
    opt_data: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
) -> str:
    if opt_data is not None:
        cfg_sig = opt_data.get("config_signature") or {}
        stage_sel = str(cfg_sig.get("stage_selection") or "")
        target_name = str(opt_data.get("target_stage_name") or "Target Stage")
        if stage_sel == "stage_1":
            return f"Upper Stage Only ({target_name})"
        if stage_sel == "all":
            return f"Full Multi-Stage Vehicle (Target Fins: {target_name})"
        return f"Target Stage: {target_name}"

    if manifest:
        stages = manifest.get("stages") or []
        names = [
            str(s.get("name") or f"Stage {s.get('index', i + 1)}")
            for i, s in enumerate(stages)
        ]
        if len(names) == 1:
            return f"Upper Stage Only ({names[0]})"
        if len(names) > 1:
            return f"Full Rocket ({len(names)} Stages: {' + '.join(names)})"

    stem = str((cfd_data or {}).get("stem") or "")
    if "stage_1" in stem or "upper" in run_dir.name.lower():
        return "Upper Stage (Stage 1)"
    if "full" in run_dir.name.lower():
        return "Full Multi-Stage Rocket"
    return "Complete Vehicle Configuration"


def _collect_dir_images(
    primary_dir: Path,
    extra_dirs: tuple[Path, ...] = (),
) -> dict[str, Path]:
    """Discover all post-processing, 4K gradient, CAD, and optimization PNGs."""
    imgs: dict[str, Path] = {}
    search_dirs = (primary_dir, *extra_dirs)
    for d in search_dirs:
        if not d.exists():
            continue
        for k, p in find_post_images(d).items():
            imgs.setdefault(k, p)
        for k, p in find_ansys_gradient_images(d).items():
            imgs.setdefault(k, p)
        for key, pat in (
            ("opt_cd_plot", "optimization_cd_plot.png"),
            ("mesh_convergence_plot", "mesh_convergence_plot.png"),
            ("cad_views", "*_cad_views.png"),
        ):
            if key not in imgs:
                matches = sorted(d.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
                if matches:
                    imgs[key] = matches[0]
    best_cad = primary_dir / "best_cad"
    if "cad_views" not in imgs and best_cad.exists():
        matches = sorted(
            best_cad.glob("*_cad_views.png"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if matches:
            imgs["cad_views"] = matches[0]
    return imgs


def collect_run_record(run_dir: Path) -> RunReportRecord | None:
    """Collect structured metadata, metrics, and plots for a solved CFD or fin-opt folder."""
    rdir = Path(run_dir)
    if not rdir.is_dir():
        return None

    cfd_data = _read_json_safe(rdir / "cfd_summary.json")
    opt_data = _read_json_safe(rdir / "optimization_history.json")
    if cfd_data is None and opt_data is None:
        return None

    manifests = sorted(rdir.glob("*_manifest.json"))
    manifest = _read_json_safe(manifests[0]) if manifests else None
    if manifest is None:
        rock_manifests = sorted(rdir.glob("*_rocket_manifest.json"))
        manifest = _read_json_safe(rock_manifests[0]) if rock_manifests else None

    verifs = sorted(rdir.glob("*_verification.json"))
    verif_data = _read_json_safe(verifs[0]) if verifs else None
    if verif_data is None and (rdir / "best_cad").exists():
        b_verifs = sorted((rdir / "best_cad").glob("*_verification.json"))
        verif_data = _read_json_safe(b_verifs[0]) if b_verifs else None
    verif_status = str(verif_data.get("overall_status")) if verif_data else None

    stage_label = _infer_stage_label(rdir, cfd_data, opt_data, manifest)

    if cfd_data is not None:
        raw_runs = list(cfd_data.get("runs") or [])
        machs = tuple(float(r["mach"]) for r in raw_runs if r.get("mach") is not None)
        regimes = tuple(dict.fromkeys(classify_aerodynamic_regime(m) for m in machs))
        yplus_vals = [
            float(r["wall_yplus_avg"])
            for r in raw_runs
            if r.get("wall_yplus_avg") is not None
        ]
        images = _collect_dir_images(rdir)
        videos = find_sweep_videos(rdir)
        alt_val = (
            float(cfd_data["altitude_m"])
            if cfd_data.get("altitude_m") is not None
            else None
        )
        aoa_val = float(cfd_data["aoa_deg"]) if cfd_data.get("aoa_deg") is not None else None
        s_ref_val = (
            float(cfd_data["s_ref_m2"]) if cfd_data.get("s_ref_m2") is not None else None
        )
        sym_val = (
            float(cfd_data["sym_factor"])
            if cfd_data.get("sym_factor") is not None
            else None
        )
        cells_val = (
            int(cfd_data["mesh_cells"])
            if cfd_data.get("mesh_cells") is not None
            else None
        )
        return RunReportRecord(
            run_dir=rdir,
            run_name=rdir.name,
            run_type="CFD Analysis",
            rocket_name=str(cfd_data.get("rocket_name") or cfd_data.get("stem") or rdir.name),
            stage_label=stage_label,
            mach_values=machs,
            altitude_m=alt_val,
            aoa_deg=aoa_val,
            regimes=regimes,
            s_ref_m2=s_ref_val,
            sym_factor=sym_val,
            mesh_cells=cells_val,
            min_orth_quality=(
                float(cfd_data["min_orth_quality"])
                if cfd_data.get("min_orth_quality") is not None
                else None
            ),
            wall_yplus_avg=sum(yplus_vals) / len(yplus_vals) if yplus_vals else None,
            cfd_runs=tuple(raw_runs),
            mesh_convergence=cfd_data.get("mesh_convergence"),
            fin_opt_summary=None,
            images=images,
            sweep_videos=videos,
            verification_status=verif_status,
        )

    # Fin Optimization Run
    assert opt_data is not None
    evals = list(opt_data.get("evaluations") or [])
    mach_val = float(opt_data["mach"]) if opt_data.get("mach") is not None else 0.0
    machs = (mach_val,) if opt_data.get("mach") is not None else ()
    regimes = tuple(dict.fromkeys(classify_aerodynamic_regime(m) for m in machs))
    alt_val = float(opt_data["altitude_m"]) if opt_data.get("altitude_m") is not None else None
    aoa_val = float(opt_data["aoa_deg"]) if opt_data.get("aoa_deg") is not None else None

    base_ev = evals[0] if evals else {}
    non_div = [e for e in evals if not e.get("diverged")]
    feas = [e for e in non_div if (e.get("stability") or {}).get("feasible")]
    verif_ev = next(
        (e for e in evals if e.get("phase") == "verification" and not e.get("diverged")),
        None,
    )
    if verif_ev and (verif_ev.get("stability") or {}).get("feasible"):
        best_ev = verif_ev
    else:
        pool = feas or non_div or evals
        best_ev = min(pool, key=lambda e: float(e.get("cd_total", 1e9))) if pool else {}

    best_sim_dirs: list[Path] = []
    for ev in (best_ev, base_ev):
        raw_rd = ev.get("run_dir")
        if raw_rd:
            cand_p = Path(str(raw_rd))
            if not cand_p.exists():
                cand_p = rdir / cand_p.name
            if cand_p.exists():
                best_sim_dirs.append(cand_p)

    images = _collect_dir_images(rdir, tuple(best_sim_dirs))
    videos = find_sweep_videos(rdir)
    for bdir in best_sim_dirs:
        if not videos:
            videos = find_sweep_videos(bdir)

    best_cfd_sum = _read_json_safe(best_sim_dirs[0] / "cfd_summary.json") if best_sim_dirs else None
    s_ref = (
        float(best_cfd_sum["s_ref_m2"])
        if best_cfd_sum and best_cfd_sum.get("s_ref_m2") is not None
        else None
    )
    sym_f = (
        float(best_cfd_sum["sym_factor"])
        if best_cfd_sum and best_cfd_sum.get("sym_factor") is not None
        else None
    )

    base_cd = float(base_ev["cd_total"]) if base_ev.get("cd_total") is not None else None
    best_cd = float(best_ev["cd_total"]) if best_ev.get("cd_total") is not None else None
    delta_cd = (best_cd - base_cd) if (base_cd is not None and best_cd is not None) else None
    delta_pct = (delta_cd / base_cd * 100.0) if (delta_cd is not None and base_cd) else None

    fin_opt_summary = {
        "evals": evals,
        "baseline_eval": base_ev,
        "best_eval": best_ev,
        "base_cd": base_cd,
        "best_cd": best_cd,
        "delta_cd": delta_cd,
        "delta_pct": delta_pct,
        "analytic_preopt": opt_data.get("analytic_preopt"),
        "min_static_margin_cal": opt_data.get("min_static_margin_cal"),
        "min_flutter_sf": opt_data.get("min_flutter_sf"),
        "flutter_epsilon_mode": opt_data.get("flutter_epsilon_mode"),
        "flutter_formula": opt_data.get("flutter_formula"),
        "max_taper_ratio": opt_data.get("max_taper_ratio"),
        "max_aft_overhang_m": opt_data.get("max_aft_overhang_m"),
        "coupled_full_stack_sm": opt_data.get("coupled_full_stack_sm"),
        "active_params": opt_data.get("active_params") or [],
        "best_sim_dir": str(best_sim_dirs[0]) if best_sim_dirs else None,
    }

    best_cells = (
        int(best_ev["mesh_cells"])
        if best_ev.get("mesh_cells") is not None
        else None
    )
    best_yp = (
        float(best_ev["wall_yplus_avg"])
        if best_ev.get("wall_yplus_avg") is not None
        else None
    )

    return RunReportRecord(
        run_dir=rdir,
        run_name=rdir.name,
        run_type="Fin Optimization",
        rocket_name=str(opt_data.get("stem") or rdir.name),
        stage_label=stage_label,
        mach_values=machs,
        altitude_m=alt_val,
        aoa_deg=aoa_val,
        regimes=regimes,
        s_ref_m2=s_ref,
        sym_factor=sym_f,
        mesh_cells=best_cells,
        min_orth_quality=(
            float(best_cfd_sum["min_orth_quality"])
            if best_cfd_sum and best_cfd_sum.get("min_orth_quality") is not None
            else None
        ),
        wall_yplus_avg=best_yp,
        cfd_runs=tuple(best_cfd_sum.get("runs") or []) if best_cfd_sum else (),
        mesh_convergence=best_cfd_sum.get("mesh_convergence") if best_cfd_sum else None,
        fin_opt_summary=fin_opt_summary,
        images=images,
        sweep_videos=videos,
        verification_status=verif_status,
    )


def discover_all_runs(outputs_root: Path) -> list[RunReportRecord]:
    """Discover all solved CFD and fin-optimization runs directly under `outputs_root`."""
    root = Path(outputs_root)
    if not root.is_dir():
        return []
    records: list[RunReportRecord] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if child.name.startswith((".", "_")) or child.name.endswith("_report"):
            continue
        rec = collect_run_record(child)
        if rec is not None:
            records.append(rec)
    return records


def find_run_pdf_report(output_dir: Path) -> Path | None:
    """Find an existing single-run PDF report inside `output_dir`."""
    out_dir = Path(output_dir)
    if not out_dir.is_dir():
        return None
    matches = sorted(
        out_dir.glob("*_cfd_report.pdf"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return matches[0]
    fallback = sorted(out_dir.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    return fallback[0] if fallback else None


def find_all_runs_pdf_report(outputs_root: Path) -> Path | None:
    """Find the consolidated all-runs PDF report inside `outputs_root`."""
    root = Path(outputs_root)
    candidate = root / "ork2cfd_all_runs_report.pdf"
    return candidate if candidate.is_file() else None


def _require_reportlab():
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (
            Image as RLImage,
        )
        from reportlab.platypus import (
            KeepTogether,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PDF generation requires `reportlab` (pip install reportlab)."
        ) from exc
    return {
        "colors": colors,
        "letter": letter,
        "ParagraphStyle": ParagraphStyle,
        "getSampleStyleSheet": getSampleStyleSheet,
        "inch": inch,
        "RLImage": RLImage,
        "KeepTogether": KeepTogether,
        "PageBreak": PageBreak,
        "Paragraph": Paragraph,
        "SimpleDocTemplate": SimpleDocTemplate,
        "Spacer": Spacer,
        "Table": Table,
        "TableStyle": TableStyle,
    }


def _scaled_rl_image(rl: dict[str, Any], path: Path, max_w: float, max_h: float) -> Any:
    """Load `path` via PIL, resize cleanly if >2000px wide, and wrap in ReportLab Image."""
    with PilImage.open(path) as im:
        w, h = im.size
        if max(w, h) > 2000:
            scale = 2000.0 / max(w, h)
            im_res = im.convert("RGB").resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                PilImage.Resampling.LANCZOS,
            )
            buf = io.BytesIO()
            im_res.save(buf, format="PNG", optimize=True)
            buf.seek(0)
            src: Any = buf
            w, h = im_res.size
        else:
            src = str(path)
    ratio = min(max_w / max(w, 1), max_h / max(h, 1))
    return rl["RLImage"](src, width=w * ratio, height=h * ratio)


def _achievement_headline(rec: RunReportRecord) -> str:
    """Produce a concise achievement summary string for a run."""
    if rec.run_type == "Fin Optimization" and rec.fin_opt_summary:
        s = rec.fin_opt_summary
        b_cd = s.get("base_cd")
        o_cd = s.get("best_cd")
        dpct = s.get("delta_pct")
        n_ev = len(s.get("evals") or [])
        best_stab = (s.get("best_eval") or {}).get("stability") or {}
        base_stab = (s.get("baseline_eval") or {}).get("stability") or {}
        parts = []
        if b_cd is not None and o_cd is not None and dpct is not None:
            parts.append(f"Cd {b_cd:.4f} -> {o_cd:.4f} ({dpct:+.1f}%) across {n_ev} CFD sims")
        if not base_stab.get("feasible", True) and best_stab.get("feasible", False):
            parts.append(
                f"Resolved SM {base_stab.get('static_margin_cal', 0):.2f}->"
                f"{best_stab.get('static_margin_cal', 0):.2f} cal & "
                f"Flutter FOS {base_stab.get('flutter_fos', 0):.2f}->"
                f"{best_stab.get('flutter_fos', 0):.2f}"
            )
        elif best_stab:
            parts.append(
                f"SM={best_stab.get('static_margin_cal', 0):.2f} cal, "
                f"FOS={best_stab.get('flutter_fos', 0):.2f}"
            )
        return "; ".join(parts) or f"Completed {n_ev}-sim fin optimization"

    if rec.cfd_runs:
        items = [
            f"M={r['mach']:.2f}: Cd={r['total_cd']:.4f} ({r.get('total_drag_n', 0):.1f} N)"
            for r in rec.cfd_runs
            if r.get("mach") is not None and r.get("total_cd") is not None
        ]
        if rec.mesh_convergence and rec.mesh_convergence.get("gci_fine_pct") is not None:
            items.append(f"GCI={rec.mesh_convergence['gci_fine_pct']:.1f}%")
        return " | ".join(items)
    return "CFD simulation completed"


def _build_styles(rl: dict[str, Any]) -> dict[str, Any]:
    c = rl["colors"]
    base = rl["getSampleStyleSheet"]()
    PS = rl["ParagraphStyle"]
    return {
        "title": PS(
            "OrkTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=c.HexColor("#0f172a"),
            spaceAfter=4,
        ),
        "subtitle": PS(
            "OrkSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            textColor=c.HexColor("#475569"),
            spaceAfter=10,
        ),
        "h1": PS(
            "OrkH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=c.HexColor("#0f172a"),
            spaceBefore=6,
            spaceAfter=6,
        ),
        "h2": PS(
            "OrkH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=c.HexColor("#1e3a8a"),
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": PS(
            "OrkBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12.5,
            textColor=c.HexColor("#1e293b"),
            spaceAfter=4,
        ),
        "cell": PS(
            "OrkCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=c.HexColor("#0f172a"),
        ),
        "cell_bold": PS(
            "OrkCellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10,
            textColor=c.white,
        ),
        "caption": PS(
            "OrkCaption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            alignment=1,
            textColor=c.HexColor("#475569"),
        ),
    }


def _styled_table(
    rl: dict[str, Any],
    data: list[list[Any]],
    col_widths: list[float],
    header_bg: str = "#1e3a8a",
) -> Any:
    c = rl["colors"]
    tbl = rl["Table"](data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        rl["TableStyle"](
            [
                ("BACKGROUND", (0, 0), (-1, 0), c.HexColor(header_bg)),
                ("TEXTCOLOR", (0, 0), (-1, 0), c.white),
                ("GRID", (0, 0), (-1, -1), 0.4, c.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [c.white, c.HexColor("#f8fafc")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _append_run_dossier(
    story: list[Any],
    rec: RunReportRecord,
    rl: dict[str, Any],
    styles: dict[str, Any],
    page_w: float,
    index_num: int | None = None,
) -> None:
    P = rl["Paragraph"]
    Sp = rl["Spacer"]
    c = rl["colors"]

    regime_str = " / ".join(rec.regimes) if rec.regimes else "Unspecified Regime"
    prefix = f"Run {index_num}: " if index_num is not None else ""
    story.append(
        P(
            f"{_esc(prefix)}{_esc(rec.run_name)} &mdash; {_esc(rec.run_type)} "
            f"[{_esc(regime_str)}]",
            styles["h1"],
        )
    )

    mach_txt = ", ".join(f"M {m:.2f}" for m in rec.mach_values) or "N/A"
    alt_txt = f"{rec.altitude_m:,.0f} m" if rec.altitude_m is not None else "N/A"
    aoa_txt = f"{rec.aoa_deg:.1f} deg" if rec.aoa_deg is not None else "0.0 deg"
    mesh_txt = f"{rec.mesh_cells:,}" if rec.mesh_cells is not None else "N/A"
    yp_txt = f"{rec.wall_yplus_avg:.2f}" if rec.wall_yplus_avg is not None else "N/A"
    sref_txt = f"{rec.s_ref_m2:.6f} m^2" if rec.s_ref_m2 is not None else "N/A"
    sym_txt = f"{rec.sym_factor:.0f}x sector" if rec.sym_factor is not None else "N/A"

    # Structured 3-point overview: What Was Achieved / For What / In What Regime
    meta_rows = [
        [
            P("<b>What Was Achieved</b>", styles["cell"]),
            P(_esc(_achievement_headline(rec)), styles["cell"]),
        ],
        [
            P("<b>For What (Vehicle &amp; Stage)</b>", styles["cell"]),
            P(
                f"Rocket: <b>{_esc(rec.rocket_name)}</b> | "
                f"Config: <b>{_esc(rec.stage_label)}</b> | "
                f"S_ref={_esc(sref_txt)} | Domain={_esc(sym_txt)} | "
                f"Mesh={_esc(mesh_txt)} cells | Avg y+={_esc(yp_txt)}"
                + (
                    f" | CAD Check: {_esc(rec.verification_status)}"
                    if rec.verification_status
                    else ""
                ),
                styles["cell"],
            ),
        ],
        [
            P("<b>In What Regime &amp; Conditions</b>", styles["cell"]),
            P(
                f"Regime: <b>{_esc(regime_str)}</b> | "
                f"Mach={_esc(mach_txt)} | Altitude={_esc(alt_txt)} | AoA={_esc(aoa_txt)}",
                styles["cell"],
            ),
        ],
    ]
    if rec.sweep_videos:
        vid_list = ", ".join(f"{k} ({p.name})" for k, p in sorted(rec.sweep_videos.items()))
        meta_rows.append(
            [
                P("<b>3D Sweep Videos</b>", styles["cell"]),
                P(_esc(vid_list), styles["cell"]),
            ]
        )

    overview_tbl = rl["Table"](meta_rows, colWidths=[page_w * 0.27, page_w * 0.73])
    overview_tbl.setStyle(
        rl["TableStyle"](
            [
                ("BACKGROUND", (0, 0), (0, -1), c.HexColor("#eff6ff")),
                ("BACKGROUND", (1, 0), (1, -1), c.HexColor("#f8fafc")),
                ("GRID", (0, 0), (-1, -1), 0.5, c.HexColor("#bfdbfe")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(overview_tbl)
    story.append(Sp(1, 8))

    # Quantitative Details: Fin Optimization Table OR Component Drag Breakdown
    if rec.run_type == "Fin Optimization" and rec.fin_opt_summary:
        s = rec.fin_opt_summary
        story.append(P("Optimization Trajectory &amp; Best Fin Planform", styles["h2"]))
        eval_rows = [
            [
                P("Sim", styles["cell_bold"]),
                P("Phase", styles["cell_bold"]),
                P("Profile", styles["cell_bold"]),
                P("Root/Tip/Span (mm)", styles["cell_bold"]),
                P("Sweep / t", styles["cell_bold"]),
                P("SM (cal)", styles["cell_bold"]),
                P("Flutter FOS", styles["cell_bold"]),
                P("Total Cd (Fin Cd)", styles["cell_bold"]),
                P("Feasible", styles["cell_bold"]),
            ]
        ]
        for ev in s.get("evals") or []:
            cand = ev.get("candidate") or {}
            stab = ev.get("stability") or {}
            geom = (
                f"{cand.get('root_chord', 0)*1000:.1f} / "
                f"{cand.get('tip_chord', 0)*1000:.1f} / "
                f"{cand.get('span', 0)*1000:.1f}"
            )
            sw_t = (
                f"{cand.get('sweep_angle_deg', 0):.1f} deg / "
                f"{cand.get('thickness', 0)*1000:.2f} mm"
            )
            eval_rows.append(
                [
                    P(str(ev.get("sim_index", "")), styles["cell"]),
                    P(_esc(ev.get("phase", "")), styles["cell"]),
                    P(_esc(cand.get("cross_section", "")), styles["cell"]),
                    P(_esc(geom), styles["cell"]),
                    P(_esc(sw_t), styles["cell"]),
                    P(f"{stab.get('static_margin_cal', 0):.2f}", styles["cell"]),
                    P(f"{stab.get('flutter_fos', 0):.2f}", styles["cell"]),
                    P(
                        f"{ev.get('cd_total', 0):.4f} ({ev.get('cd_fins', 0):.4f})",
                        styles["cell"],
                    ),
                    P("PASS" if stab.get("feasible") else "FAIL", styles["cell"]),
                ]
            )
        widths = [
            page_w * f
            for f in (0.05, 0.12, 0.09, 0.17, 0.15, 0.09, 0.09, 0.16, 0.08)
        ]
        story.append(_styled_table(rl, eval_rows, widths))
        flut_formula = s.get("flutter_formula")
        flut_mode = s.get("flutter_epsilon_mode")
        if flut_formula or flut_mode:
            if flut_mode == "swept_centroid":
                mode_label = "swept_centroid (eps = Cx/cr - 0.25)"
            elif flut_mode == "symmetric":
                mode_label = "symmetric (eps = 0.25)"
            else:
                mode_label = str(flut_mode or "")
            story.append(Sp(1, 4))
            story.append(
                P(
                    f"<b>Fin Flutter Model (Updated NACA TN 4197 / Bennett PoF #615):</b> "
                    f"{_esc(flut_formula or '')}"
                    + (f" | Mode: {_esc(mode_label)}" if mode_label else ""),
                    styles["body"],
                )
            )
        pre = s.get("analytic_preopt")
        if pre:
            story.append(Sp(1, 4))
            story.append(
                P(
                    f"Pre-CFD Proxy Search ({_esc(pre.get('engine', ''))}): "
                    f"baseline proxy Cd={pre.get('baseline_cd', 0):.4f} -> "
                    f"best proxy Cd={pre.get('best_cd', 0):.4f} across "
                    f"{pre.get('evaluations', 0)} evaluations in "
                    f"{pre.get('elapsed_sec', 0):.1f} s.",
                    styles["body"],
                )
            )
        story.append(Sp(1, 6))

    elif rec.cfd_runs:
        story.append(P("Aerodynamic Force &amp; Component Drag Breakdown", styles["h2"]))
        rows = [
            [
                P("Mach", styles["cell_bold"]),
                P("Regime", styles["cell_bold"]),
                P("V_inf (m/s)", styles["cell_bold"]),
                P("Total Cd", styles["cell_bold"]),
                P("Drag (N)", styles["cell_bold"]),
                P("Avg y+", styles["cell_bold"]),
                P("Top Zone Contributions (Cd)", styles["cell_bold"]),
            ]
        ]
        for cr in rec.cfd_runs:
            m = float(cr.get("mach", 0.0))
            zones = cr.get("zones") or []
            z_txt = ", ".join(
                f"{z.get('zone', '').replace('rocket_', '')}={float(z.get('cd', 0)):.4f}"
                for z in zones
            )
            rows.append(
                [
                    P(f"{m:.2f}", styles["cell"]),
                    P(_esc(classify_aerodynamic_regime(m)), styles["cell"]),
                    P(f"{float(cr.get('velocity_m_s', 0)):.1f}", styles["cell"]),
                    P(f"<b>{float(cr.get('total_cd', 0)):.4f}</b>", styles["cell"]),
                    P(f"{float(cr.get('total_drag_n', 0)):.1f}", styles["cell"]),
                    P(
                        f"{float(cr['wall_yplus_avg']):.2f}"
                        if cr.get("wall_yplus_avg") is not None
                        else "N/A",
                        styles["cell"],
                    ),
                    P(_esc(z_txt), styles["cell"]),
                ]
            )
        widths = [page_w * f for f in (0.07, 0.11, 0.11, 0.09, 0.10, 0.09, 0.43)]
        story.append(_styled_table(rl, rows, widths))
        if rec.mesh_convergence:
            mc = rec.mesh_convergence
            story.append(Sp(1, 4))
            story.append(
                P(
                    f"Mesh Convergence Study: GCI_fine = {mc.get('gci_fine_pct', 0):.2f}%, "
                    f"Richardson extrapolated Cd = {mc.get('richardson_cd', 0):.5f} "
                    f"(stop reason: {_esc(mc.get('stop_reason', 'converged'))}).",
                    styles["body"],
                )
            )
        story.append(Sp(1, 6))

    # Visuals Section: 4K ANSYS Pressure & Velocity Gradient Pair + Summary Sheet
    imgs = rec.images
    pg_path = imgs.get("ansys_pressure_gradient")
    vg_path = imgs.get("ansys_velocity_gradient")
    if pg_path is not None and vg_path is not None:
        story.append(P("High-Resolution ANSYS CFD-Post Gradient Contours", styles["h2"]))
        img_w = page_w * 0.485
        img_h = 2.1 * rl["inch"]
        pair_tbl = rl["Table"](
            [
                [
                    _scaled_rl_image(rl, pg_path, img_w, img_h),
                    _scaled_rl_image(rl, vg_path, img_w, img_h),
                ],
                [
                    P("ANSYS Pressure Gradient Magnitude (Log Scale)", styles["caption"]),
                    P("ANSYS Velocity Gradient Magnitude (Log Scale)", styles["caption"]),
                ],
            ],
            colWidths=[page_w * 0.5, page_w * 0.5],
        )
        pair_tbl.setStyle(
            rl["TableStyle"](
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        story.append(rl["KeepTogether"]([pair_tbl]))
        story.append(Sp(1, 6))

    # Secondary flowfield / optimization figure
    if rec.run_type == "Fin Optimization":
        sec_key = "opt_cd_plot" if "opt_cd_plot" in imgs else "post_sheet"
    else:
        sec_key = "post_sheet" if "post_sheet" in imgs else "mach"
    sec_path = imgs.get(sec_key) or imgs.get("cad_views")
    if sec_path is not None and sec_path.exists():
        label = (
            "Fin Shape Optimization Convergence History"
            if sec_key == "opt_cd_plot"
            else (
                "CFD Post-Processing 2x2 Summary Sheet"
                if sec_key == "post_sheet"
                else "CAD & Flowfield Verification View"
            )
        )
        story.append(
            rl["KeepTogether"](
                [
                    _scaled_rl_image(rl, sec_path, page_w * 0.96, 3.0 * rl["inch"]),
                    Sp(1, 2),
                    P(_esc(label), styles["caption"]),
                ]
            )
        )
        story.append(Sp(1, 4))


def generate_run_pdf_report(run_dir: Path, out_pdf: Path | None = None) -> Path:
    """Generate a single-run PDF engineering report inside `run_dir`."""
    rdir = Path(run_dir).resolve()
    rec = collect_run_record(rdir)
    if rec is None:
        raise FileNotFoundError(
            f"No cfd_summary.json or optimization_history.json found in '{rdir}'."
        )

    rl = _require_reportlab()
    styles = _build_styles(rl)
    target_pdf = (
        Path(out_pdf).resolve()
        if out_pdf
        else (rdir / f"{rec.rocket_name}_cfd_report.pdf")
    )
    target_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = rl["SimpleDocTemplate"](
        str(target_pdf),
        pagesize=rl["letter"],
        leftMargin=0.5 * rl["inch"],
        rightMargin=0.5 * rl["inch"],
        topMargin=0.5 * rl["inch"],
        bottomMargin=0.5 * rl["inch"],
        title=f"ork2cfd Report — {rec.run_name}",
    )
    page_w = rl["letter"][0] - 1.0 * rl["inch"]
    story: list[Any] = [
        rl["Paragraph"]("ork2cfd Single-Run Aerodynamic Report", styles["title"]),
        rl["Paragraph"](
            f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | "
            f"Run Folder: {_esc(rdir.name)}",
            styles["subtitle"],
        ),
    ]
    _append_run_dossier(story, rec, rl, styles, page_w, index_num=None)
    doc.build(story)
    return target_pdf


def generate_all_runs_pdf_report(outputs_root: Path, out_pdf: Path | None = None) -> Path:
    """Generate one consolidated PDF summarizing achievements, vehicles, and regimes."""
    root = Path(outputs_root).resolve()
    records = discover_all_runs(root)
    if not records:
        raise FileNotFoundError(
            f"No solved CFD or fin-optimization runs found in '{root}'."
        )

    rl = _require_reportlab()
    styles = _build_styles(rl)
    target_pdf = Path(out_pdf).resolve() if out_pdf else (root / "ork2cfd_all_runs_report.pdf")
    target_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = rl["SimpleDocTemplate"](
        str(target_pdf),
        pagesize=rl["letter"],
        leftMargin=0.5 * rl["inch"],
        rightMargin=0.5 * rl["inch"],
        topMargin=0.5 * rl["inch"],
        bottomMargin=0.5 * rl["inch"],
        title="ork2cfd Consolidated All-Runs Aerodynamic & Optimization Report",
    )
    page_w = rl["letter"][0] - 1.0 * rl["inch"]
    P = rl["Paragraph"]
    Sp = rl["Spacer"]

    all_regimes = sorted({reg for rec in records for reg in rec.regimes})
    all_rockets = sorted({rec.rocket_name for rec in records})

    story: list[Any] = [
        P("ork2cfd Consolidated All-Runs Report", styles["title"]),
        P(
            f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | "
            f"Runs Included: {len(records)} | "
            f"Vehicles: {_esc(', '.join(all_rockets))} | "
            f"Regimes Covered: {_esc(', '.join(all_regimes) or 'N/A')}",
            styles["subtitle"],
        ),
        P(
            "This single consolidated report summarizes every solved ANSYS Fluent CFD campaign "
            "and Bayesian Fin Shape Optimization run recorded under the workspace outputs "
            "directory—detailing what was achieved, for which vehicle/stage configuration, and "
            "under which aerodynamic flow regime (Subsonic, Transonic, or Supersonic).",
            styles["body"],
        ),
        Sp(1, 6),
        P("Executive Summary: Achievements by Run, Vehicle &amp; Regime", styles["h1"]),
    ]

    summary_rows = [
        [
            P("#", styles["cell_bold"]),
            P("Run Directory", styles["cell_bold"]),
            P("Vehicle / Stage", styles["cell_bold"]),
            P("Regime", styles["cell_bold"]),
            P("Mach / Alt", styles["cell_bold"]),
            P("Mesh / y+", styles["cell_bold"]),
            P("What Was Achieved", styles["cell_bold"]),
        ]
    ]
    for idx, rec in enumerate(records, start=1):
        mach_s = ", ".join(f"{m:.2f}" for m in rec.mach_values) or "N/A"
        alt_s = f"{rec.altitude_m:,.0f}m" if rec.altitude_m is not None else "N/A"
        mesh_s = (
            f"{rec.mesh_cells // 1000}k" if rec.mesh_cells is not None else "N/A"
        )
        yp_s = f"{rec.wall_yplus_avg:.1f}" if rec.wall_yplus_avg is not None else "N/A"
        reg_s = " / ".join(rec.regimes) or "N/A"
        summary_rows.append(
            [
                P(str(idx), styles["cell"]),
                P(_esc(rec.run_name), styles["cell"]),
                P(
                    f"<b>{_esc(rec.rocket_name)}</b><br/>{_esc(rec.stage_label)}",
                    styles["cell"],
                ),
                P(_esc(reg_s), styles["cell"]),
                P(f"M {mach_s}<br/>{alt_s}", styles["cell"]),
                P(f"{mesh_s}<br/>y+ {yp_s}", styles["cell"]),
                P(_esc(_achievement_headline(rec)), styles["cell"]),
            ]
        )

    sum_widths = [
        page_w * f
        for f in (0.04, 0.21, 0.19, 0.11, 0.10, 0.08, 0.27)
    ]
    story.append(_styled_table(rl, summary_rows, sum_widths))

    for idx, rec in enumerate(records, start=1):
        story.append(rl["PageBreak"]())
        _append_run_dossier(story, rec, rl, styles, page_w, index_num=idx)

    doc.build(story)
    return target_pdf
