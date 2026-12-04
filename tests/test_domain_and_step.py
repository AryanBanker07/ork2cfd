"""Tests for fluid enclosure subtraction, symmetry modes, BOIs, and XCAF STEP export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ork2cfd.geometry import (
    build_cfd_domain,
    build_rocket_component_domain,
    export_step_with_names,
    export_stl_with_regions,
    load_step_for_verification,
    tessellate_domain_zones,
    verify_cad_model,
)
from ork2cfd.models import (
    BoiConfig,
    CadConfig,
    DomainConfig,
    DomainMode,
    EnclosureShape,
    FlightCondition,
)
from ork2cfd.parser import parse_ork_file
from ork2cfd.physics import recommend_solver


@pytest.mark.parametrize(
    "mode",
    [
        DomainMode.OML_ONLY,
        DomainMode.FLUID_DOMAIN,
        DomainMode.SYMMETRY_HALF,
        DomainMode.SYMMETRY_SECTOR,
        DomainMode.SYMMETRY_HALF_SECTOR,
        DomainMode.AXISYMMETRIC_2D,
    ],
)
def test_all_domain_modes_and_step_export(
    synthetic_ork_file: Path,
    tmp_path: Path,
    mode: DomainMode,
) -> None:
    rocket = parse_ork_file(synthetic_ork_file)
    rec = recommend_solver(rocket, FlightCondition(mach=0.8))
    cad = CadConfig(step_schema="AP214")
    dom = DomainConfig(mode=mode, shape=EnclosureShape.BULLET, boi=BoiConfig(enabled=True))

    out = build_cfd_domain(rocket, cad, dom, rec)
    assert out.report.is_valid
    assert out.report.is_watertight
    assert out.report.free_edge_count == 0

    step_path = tmp_path / f"{mode.value}.step"
    man_path = tmp_path / f"{mode.value}_manifest.json"
    export_step_with_names(out, step_path, man_path, rocket, cad, dom)

    assert step_path.exists()
    assert man_path.exists()
    step_txt = step_path.read_text(encoding="utf-8", errors="replace")
    assert "SI_UNIT($,.METRE.)" in step_txt

    if mode != DomainMode.AXISYMMETRIC_2D:
        assert "rocket_nosecone" in step_txt
        assert "rocket_body" in step_txt
        assert "rocket_fins" in step_txt

    if mode in {
        DomainMode.FLUID_DOMAIN,
        DomainMode.SYMMETRY_HALF,
        DomainMode.SYMMETRY_SECTOR,
        DomainMode.SYMMETRY_HALF_SECTOR,
    }:
        assert "farfield" in step_txt
        assert "outlet" in step_txt
        assert "boi_nearfield" in step_txt
        assert "boi_wake" in step_txt

    if mode in {
        DomainMode.SYMMETRY_HALF,
        DomainMode.SYMMETRY_SECTOR,
        DomainMode.SYMMETRY_HALF_SECTOR,
    }:
        assert "symmetry" in step_txt

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    assert manifest["units"] == "m"
    assert manifest["validation"]["is_watertight"] is True


@pytest.mark.parametrize(
    "shape,expected_inlet",
    [
        (EnclosureShape.CYLINDER, True),
        (EnclosureShape.BOX, True),
    ],
)
def test_cylinder_and_box_enclosures(
    synthetic_ork_file: Path,
    shape: EnclosureShape,
    expected_inlet: bool,
) -> None:
    rocket = parse_ork_file(synthetic_ork_file)
    rec = recommend_solver(rocket, FlightCondition(mach=0.2))
    out = build_cfd_domain(
        rocket,
        CadConfig(),
        DomainConfig(mode=DomainMode.FLUID_DOMAIN, shape=shape, boi=BoiConfig(enabled=False)),
        rec,
    )
    assert out.report.is_watertight
    assert ("inlet" in out.report.named_selections) is expected_inlet
    assert "outlet" in out.report.named_selections
    assert "farfield" in out.report.named_selections


@pytest.mark.parametrize("mode", [DomainMode.OML_ONLY, DomainMode.FLUID_DOMAIN])
def test_stl_multi_region_export(
    synthetic_ork_file: Path,
    tmp_path: Path,
    mode: DomainMode,
) -> None:
    rocket = parse_ork_file(synthetic_ork_file)
    rec = recommend_solver(rocket, FlightCondition(mach=0.8))
    cad = CadConfig()
    dom = DomainConfig(mode=mode, shape=EnclosureShape.BULLET, boi=BoiConfig(enabled=False))

    out = build_cfd_domain(rocket, cad, dom, rec)
    stl_out, tri_count = export_stl_with_regions(out, tmp_path / f"{mode.value}.stl", cad)

    assert stl_out.exists()
    assert tri_count > 100
    text = stl_out.read_text(encoding="utf-8")
    assert text.count("facet normal ") == tri_count
    for region in ("rocket_nosecone", "rocket_body", "rocket_fins"):
        assert f"solid {region}\n" in text
        assert f"endsolid {region}\n" in text

    if mode == DomainMode.FLUID_DOMAIN:
        for boundary in ("outlet", "farfield"):
            assert f"solid {boundary}\n" in text
            assert f"endsolid {boundary}\n" in text

    xs = [float(line.split()[1]) for line in text.splitlines() if "vertex " in line]
    assert xs
    assert min(xs) >= out.bbox_domain_min_m[0] - 0.01
    assert max(xs) <= out.bbox_domain_max_m[0] + 0.01


def _write_two_stage_ork(
    path: Path,
    fin_count_s1: int = 4,
    fin_count_s2: int = 4,
) -> Path:
    """Write a two-stage OpenRocket XML document with configurable stage fin counts."""
    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<openrocket version="1.10" creator="OpenRocket 24.12">
  <rocket>
    <name>TwoStageTest</name>
    <subcomponents>
      <stage>
        <name>Sustainer</name>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <length>0.40</length>
            <shape>ogive</shape>
            <shapeparameter>1.0</shapeparameter>
            <aftradius>0.05</aftradius>
          </nosecone>
          <bodytube>
            <name>Sustainer Tube</name>
            <length>0.80</length>
            <radius>0.05</radius>
            <subcomponents>
              <trapezoidfinset>
                <name>Sustainer Fins</name>
                <fincount>{fin_count_s1}</fincount>
                <position type="bottom">0.0</position>
                <thickness>0.004</thickness>
                <crosssection>square</crosssection>
                <rotation>0.0</rotation>
                <rootchord>0.20</rootchord>
                <tipchord>0.08</tipchord>
                <sweeplength>0.08</sweeplength>
                <height>0.10</height>
              </trapezoidfinset>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
      <stage>
        <name>Booster</name>
        <subcomponents>
          <bodytube>
            <name>Booster Tube</name>
            <length>0.70</length>
            <radius>0.05</radius>
            <subcomponents>
              <trapezoidfinset>
                <name>Booster Fins</name>
                <fincount>{fin_count_s2}</fincount>
                <position type="bottom">0.0</position>
                <thickness>0.004</thickness>
                <crosssection>square</crosssection>
                <rotation>0.0</rotation>
                <rootchord>0.24</rootchord>
                <tipchord>0.10</tipchord>
                <sweeplength>0.08</sweeplength>
                <height>0.12</height>
              </trapezoidfinset>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
</openrocket>
"""
    path.write_text(xml, encoding="utf-8")
    return path


def test_multistage_symmetry_quadrant_vs_half_sector_and_stage_selection(tmp_path: Path) -> None:
    from ork2cfd.ansys.script_generator import _symmetry_multiplier

    ork_4x4 = _write_two_stage_ork(tmp_path / "two_stage_4x4.ork", 4, 4)
    rocket = parse_ork_file(ork_4x4)
    assert rocket.is_multistage is True
    assert rocket.stage_count == 2
    assert rocket.rotational_symmetry_order == 4
    assert rocket.has_sector_mirror_symmetry is True

    rec = recommend_solver(rocket, FlightCondition(mach=0.8))
    cad = CadConfig()

    out_full = build_cfd_domain(
        rocket, cad, DomainConfig(mode=DomainMode.FLUID_DOMAIN, boi=BoiConfig(enabled=False)), rec
    )
    out_quad = build_cfd_domain(
        rocket,
        cad,
        DomainConfig(mode=DomainMode.SYMMETRY_SECTOR, boi=BoiConfig(enabled=False)),
        rec,
    )
    out_half_sec = build_cfd_domain(
        rocket,
        cad,
        DomainConfig(mode=DomainMode.SYMMETRY_HALF_SECTOR, boi=BoiConfig(enabled=False)),
        rec,
    )

    assert out_quad.report.is_watertight
    assert out_half_sec.report.is_watertight
    full_vol = out_full.report.domain_volume_m3
    assert out_quad.report.domain_volume_m3 == pytest.approx(full_vol / 4.0, rel=0.01)
    assert out_half_sec.report.domain_volume_m3 == pytest.approx(full_vol / 8.0, rel=0.01)
    assert _symmetry_multiplier(rocket, DomainMode.SYMMETRY_SECTOR) == 4.0
    assert _symmetry_multiplier(rocket, DomainMode.SYMMETRY_HALF_SECTOR) == 8.0

    # Per-stage selection & re-zeroed axial coordinates
    s1 = rocket.select_stages("stage_1")
    assert s1.stage_count == 1
    assert s1.total_length == pytest.approx(1.20)
    out_s1 = build_cfd_domain(
        s1, cad, DomainConfig(mode=DomainMode.OML_ONLY, boi=BoiConfig(enabled=False)), rec
    )
    assert out_s1.report.is_watertight

    s2 = rocket.select_stages("stage_2")
    assert s2.stage_count == 1
    assert s2.stages[0].axial_start == pytest.approx(0.0)
    assert s2.total_length == pytest.approx(0.70)
    out_s2 = build_cfd_domain(
        s2, cad, DomainConfig(mode=DomainMode.OML_ONLY, boi=BoiConfig(enabled=False)), rec
    )
    assert out_s2.report.is_watertight

    # Coprime 3-fin Sustainer + 4-fin Booster -> GCD = 1 -> safe 360° fallback + warning
    ork_3x4 = _write_two_stage_ork(tmp_path / "two_stage_3x4.ork", 3, 4)
    rkt_coprime = parse_ork_file(ork_3x4)
    assert rkt_coprime.rotational_symmetry_order == 1
    assert rkt_coprime.has_sector_mirror_symmetry is False
    out_coprime = build_cfd_domain(
        rkt_coprime,
        cad,
        DomainConfig(mode=DomainMode.SYMMETRY_SECTOR, boi=BoiConfig(enabled=False)),
        rec,
    )
    assert out_coprime.report.is_watertight
    assert any("rotational symmetry order = 1" in w for w in out_coprime.report.warnings)
    assert "symmetry" not in out_coprime.report.named_selections


def _write_duplicate_tubes_ork(path: Path) -> Path:
    """Write a single-stage .ork with identically named body tubes to test disambiguation."""
    xml = """<?xml version="1.0" encoding="utf-8"?>
<openrocket version="1.10" creator="OpenRocket 24.12">
  <rocket>
    <name>DupTubes</name>
    <subcomponents>
      <stage>
        <name>Sustainer</name>
        <subcomponents>
          <nosecone>
            <name>Nose</name>
            <length>0.30</length>
            <shape>ogive</shape>
            <shapeparameter>1.0</shapeparameter>
            <aftradius>0.04</aftradius>
          </nosecone>
          <bodytube>
            <name>Body Tube</name>
            <length>0.40</length>
            <radius>0.04</radius>
          </bodytube>
          <bodytube>
            <name>Body Tube</name>
            <length>0.50</length>
            <radius>0.04</radius>
            <subcomponents>
              <trapezoidfinset>
                <name>Stabilizers</name>
                <fincount>4</fincount>
                <position type="bottom">0.0</position>
                <thickness>0.003</thickness>
                <crosssection>square</crosssection>
                <rotation>0.0</rotation>
                <rootchord>0.12</rootchord>
                <tipchord>0.06</tipchord>
                <sweeplength>0.04</sweeplength>
                <height>0.08</height>
              </trapezoidfinset>
            </subcomponents>
          </bodytube>
        </subcomponents>
      </stage>
    </subcomponents>
  </rocket>
</openrocket>
"""
    path.write_text(xml, encoding="utf-8")
    return path


def test_rocket_only_step_component_named_selections(tmp_path: Path) -> None:
    # 1. Synthetic 2-stage rocket: keeps distinct body & fin Named Selections per stage
    ork_2s = _write_two_stage_ork(tmp_path / "two_stage.ork", 4, 4)
    rkt_2s = parse_ork_file(ork_2s)
    cad = CadConfig(step_schema="AP214")
    dom_cfg = DomainConfig(mode=DomainMode.OML_ONLY, boi=BoiConfig(enabled=False))

    dom_2s = build_rocket_component_domain(rkt_2s, cad)
    assert dom_2s.report.is_valid
    assert dom_2s.report.is_watertight
    assert dom_2s.report.free_edge_count == 0
    assert dom_2s.report.sliver_face_count == 0

    expected_2s = {
        "nose",
        "sustainer_tube",
        "sustainer_fins",
        "booster_tube",
        "booster_fins",
        "rocket_base",
    }
    assert expected_2s.issubset(dom_2s.report.named_selections.keys())

    step_2s = tmp_path / "TwoStage_rocket.step"
    man_2s = tmp_path / "TwoStage_rocket_manifest.json"
    export_step_with_names(dom_2s, step_2s, man_2s, rkt_2s, cad, dom_cfg)

    txt_2s = step_2s.read_text(encoding="utf-8", errors="replace")
    assert "SI_UNIT($,.METRE.)" in txt_2s
    for zone in expected_2s:
        assert f"ADVANCED_FACE('{zone}'" in txt_2s

    loaded_2s = load_step_for_verification(step_2s)
    meshes_2s = tessellate_domain_zones(loaded_2s, relative=True, include_bois=False)
    vr_2s = verify_cad_model(
        domain_out=loaded_2s,
        zone_meshes=meshes_2s,
        rocket=rkt_2s,
        cad_config=cad,
        domain_config=dom_cfg,
        step_path=step_2s,
    )
    assert vr_2s.overall_status == "PASS"
    assert vr_2s.step_roundtrip_ok is True

    # 2. Duplicate body tube names + custom fin name disambiguation
    dup_ork = _write_duplicate_tubes_ork(tmp_path / "dup.ork")
    rkt_dup = parse_ork_file(dup_ork)
    dom_dup = build_rocket_component_domain(rkt_dup, cad)
    assert dom_dup.report.is_watertight
    assert {"nose", "body_tube_1", "body_tube_2", "stabilizers", "rocket_base"}.issubset(
        dom_dup.report.named_selections.keys()
    )
    step_dup = tmp_path / "Dup_rocket.step"
    man_dup = tmp_path / "Dup_rocket_manifest.json"
    export_step_with_names(dom_dup, step_dup, man_dup, rkt_dup, cad, dom_cfg)
    meshes_dup = tessellate_domain_zones(dom_dup, relative=True, include_bois=False)
    vr_dup = verify_cad_model(
        domain_out=dom_dup,
        zone_meshes=meshes_dup,
        rocket=rkt_dup,
        cad_config=cad,
        domain_config=dom_cfg,
        step_path=step_dup,
    )
    assert vr_dup.overall_status == "PASS"

    # 3. Real 2-stage Banana3.ork if available in workspace
    banana = Path("sample orks/banana3.ork")
    if banana.exists():
        rkt_b = parse_ork_file(banana)
        dom_b = build_rocket_component_domain(rkt_b, cad)
        assert dom_b.report.is_valid
        assert dom_b.report.is_watertight
        assert dom_b.report.free_edge_count == 0
        expected_b = {
            "nose_cone",
            "transition",
            "recovery_tube",
            "avionics_tube",
            "motor_tube",
            "sustainer_fins",
            "booster_tube",
            "body_tube",
            "stage2_fins",
            "rocket_base",
        }
        assert expected_b.issubset(dom_b.report.named_selections.keys())
        step_b = tmp_path / "Banana3_rocket.step"
        export_step_with_names(
            dom_b, step_b, tmp_path / "Banana3_rocket_manifest.json", rkt_b, cad, dom_cfg
        )
        loaded_b = load_step_for_verification(step_b)
        meshes_b = tessellate_domain_zones(loaded_b, relative=True, include_bois=False)
        vr_b = verify_cad_model(
            domain_out=loaded_b,
            zone_meshes=meshes_b,
            rocket=rkt_b,
            cad_config=cad,
            domain_config=dom_cfg,
            step_path=step_b,
        )
        assert vr_b.overall_status == "PASS"
        assert vr_b.step_roundtrip_ok is True


def test_symmetry_half_bois_unclipped_and_non_overlapping(synthetic_ork_file: Path) -> None:
    from ork2cfd.geometry import validate_brep_shape

    rocket = parse_ork_file(synthetic_ork_file)
    rec = recommend_solver(rocket, FlightCondition(mach=0.8))
    dom_out = build_cfd_domain(
        rocket,
        CadConfig(),
        DomainConfig(
            mode=DomainMode.SYMMETRY_HALF,
            shape=EnclosureShape.CYLINDER,
            boi=BoiConfig(enabled=True),
        ),
        rec,
    )
    bois = dict(dom_out.boi_solids)
    assert set(bois.keys()) == {"boi_nearfield", "boi_wake"}

    nf_stats = validate_brep_shape(bois["boi_nearfield"])
    wk_stats = validate_brep_shape(bois["boi_wake"])
    assert nf_stats.is_watertight and wk_stats.is_watertight
    # Unclipped BOIs span symmetrically across z=0 so zero coplanar faces lie on symmetry plane
    assert nf_stats.bbox_min_m[2] < -0.05 and nf_stats.bbox_max_m[2] > 0.05
    assert wk_stats.bbox_min_m[2] < -0.05 and wk_stats.bbox_max_m[2] > 0.05
    # Nearfield and wake BOIs remain strictly disjoint along X
    assert nf_stats.bbox_max_m[0] < wk_stats.bbox_min_m[0]


def test_box_symmetry_half_classifies_outer_walls_as_farfield(
    synthetic_ork_file: Path,
) -> None:
    rocket = parse_ork_file(synthetic_ork_file)
    rec = recommend_solver(rocket, FlightCondition(mach=0.8, altitude_m=500.0))
    dom_out = build_cfd_domain(
        rocket,
        CadConfig(tip_blunt_radius_m=0.001),
        DomainConfig(
            mode=DomainMode.SYMMETRY_HALF,
            shape=EnclosureShape.BOX,
            boi=BoiConfig(enabled=False),
        ),
        rec,
    )
    sym_faces = [e for e in dom_out.face_zones if e.zone_name == "symmetry"]
    ff_faces = [e for e in dom_out.face_zones if e.zone_name == "farfield"]
    assert len(sym_faces) == 1
    assert len(ff_faces) >= 3
    for sf in sym_faces:
        # Symmetry cut plane must sit at z = 0, not at y = +/-r_far or z = +r_far
        assert abs(sf.centroid_m[2]) < 1e-3


def test_wave2_bullet_analytic_stepped_body_box_sector_and_2d(tmp_path: Path) -> None:
    """Verify analytic BULLET sector edges, stepped tubes, BOX sector corners, and 2D."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_BSplineCurve, GeomAbs_Circle, GeomAbs_Ellipse
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    from ork2cfd.geometry import build_cfd_domain
    from ork2cfd.models import BodyComponent, FinCrossSection, FinSet, RocketModel, Stage

    stepped_rkt = RocketModel(
        name="Stepped",
        stages=(
            Stage(
                name="S1",
                components=(
                    BodyComponent(
                        "Nose",
                        "conical",
                        0.30,
                        0.0,
                        0.04,
                        "conical",
                        0.0,
                        axial_start=0.0,
                        axial_end=0.30,
                    ),
                    BodyComponent(
                        "Upper",
                        "bodytube",
                        0.40,
                        0.04,
                        0.04,
                        axial_start=0.30,
                        axial_end=0.70,
                    ),
                    BodyComponent(
                        "Lower",
                        "bodytube",
                        0.60,
                        0.06,
                        0.06,
                        axial_start=0.70,
                        axial_end=1.30,
                        fins=(
                            FinSet(
                                "Fins",
                                "trapezoid",
                                4,
                                0.16,
                                0.08,
                                0.08,
                                0.04,
                                0.004,
                                FinCrossSection.SQUARE,
                                global_root_le_x=1.10,
                                global_root_te_x=1.26,
                            ),
                        ),
                    ),
                ),
                axial_start=0.0,
                axial_end=1.30,
            ),
        ),
    )
    rec = recommend_solver(stepped_rkt, FlightCondition(mach=0.80, altitude_m=500.0))
    cad = CadConfig(tip_blunt_radius_m=0.002)

    # 1. BULLET + SYMMETRY_SECTOR uses exact analytic ellipse/circle farfield edges
    dom_bul = build_cfd_domain(
        stepped_rkt,
        cad,
        DomainConfig(mode=DomainMode.SYMMETRY_SECTOR, shape=EnclosureShape.BULLET),
        rec,
    )
    assert dom_bul.report.is_watertight
    ff_curve_types = set()
    for entry in dom_bul.face_zones:
        if entry.zone_name == "farfield":
            ex = TopExp_Explorer(entry.face, TopAbs_EDGE)
            while ex.More():
                ct = BRepAdaptor_Curve(TopoDS.Edge_s(ex.Current())).GetType()
                ff_curve_types.add(ct)
                ex.Next()
    assert GeomAbs_BSplineCurve not in ff_curve_types
    assert bool(ff_curve_types & {GeomAbs_Ellipse, GeomAbs_Circle})

    # 2. Stepped lower body tube is classified as rocket_body (not rocket_fins)
    body_area = sum(e.area_m2 for e in dom_bul.face_zones if e.zone_name == "rocket_body")
    assert body_area > 0.05

    # 3. BOX + SYMMETRY_SECTOR keeps planar farfield walls (no clipped cylinder corners)
    dom_box = build_cfd_domain(
        stepped_rkt,
        cad,
        DomainConfig(
            mode=DomainMode.SYMMETRY_SECTOR,
            shape=EnclosureShape.BOX,
            boi=BoiConfig(enabled=False),
        ),
        rec,
    )
    assert dom_box.report.is_watertight
    assert dom_box.report.named_selections.get("farfield", 0) <= 2

    # 4. 2D axisymmetric domain has real centroid & single watertight face
    dom_2d = build_cfd_domain(
        stepped_rkt,
        cad,
        DomainConfig(mode=DomainMode.AXISYMMETRIC_2D),
        rec,
    )
    assert dom_2d.report.is_watertight
    assert len(dom_2d.face_zones) == 1
    assert dom_2d.face_zones[0].centroid_m[0] > 1.0


def test_banana29_main_rocket_cad_watertight() -> None:
    """Verify BANANA_29_11_26 .ork builds cleanly for sustainer (stage_1) and 2-stage stack."""
    from tests.conftest import MAIN_TEST_ORK

    if not MAIN_TEST_ORK.exists():
        pytest.skip(f"Primary test .ork not found: {MAIN_TEST_ORK}")

    full_rkt = parse_ork_file(MAIN_TEST_ORK)
    assert full_rkt.name == "banana_29_11_26"
    cad = CadConfig(step_schema="AP214")
    dom_cfg = DomainConfig(
        mode=DomainMode.SYMMETRY_SECTOR,
        shape=EnclosureShape.CYLINDER,
        boi=BoiConfig(enabled=True),
    )

    for stage_sel in ("stage_1", "all"):
        sub = full_rkt.select_stages(stage_sel)
        rec = recommend_solver(sub, FlightCondition(mach=0.80, altitude_m=500.0))
        out = build_cfd_domain(sub, cad, dom_cfg, rec)
        assert out.report.is_valid
        assert out.report.is_watertight
        assert out.report.free_edge_count == 0
        assert out.report.named_selections.get("rocket_fins", 0) >= 1


def test_rail_buttons_and_launch_lugs_properties_and_domain(tmp_path: Path) -> None:
    """Verify RocketModel.all_rail_buttons / all_launch_lugs work with enabled CAD flags."""
    from ork2cfd.geometry import verify_cad_model
    from tests.conftest import MAIN_TEST_ORK, make_synthetic_ork_xml

    # 1. Rocket with both rail buttons and launch lugs
    xml = make_synthetic_ork_xml(name="AppendageRkt", include_rail_button=True)
    # Inject a launchlug alongside railbutton on the body tube
    xml = xml.replace(
        "</railbutton>",
        "</railbutton>\n"
        "              <launchlug><name>LL</name><radius>0.008</radius>"
        "<length>0.05</length><position type='middle'>0.05</position></launchlug>",
    )
    app_ork = tmp_path / "appendage.ork"
    app_ork.write_text(xml, encoding="utf-8")
    rkt = parse_ork_file(app_ork)
    assert len(rkt.all_rail_buttons) == 1
    assert len(rkt.all_launch_lugs) == 1

    rec = recommend_solver(rkt, FlightCondition(mach=0.80, altitude_m=500.0))
    cad = CadConfig(include_rail_buttons=True, include_launch_lugs=True)
    dom_cfg = DomainConfig(mode=DomainMode.SYMMETRY_HALF, shape=EnclosureShape.CYLINDER)
    out = build_cfd_domain(rkt, cad, dom_cfg, rec)
    assert out.report.is_watertight
    zones = tessellate_domain_zones(out)
    ver = verify_cad_model(out, zones, rkt, cad, dom_cfg)
    assert ver.overall_status != "FAIL"

    # 2. BANANA_29_11_26 .ork stage_1 has 1 rail button and 0 launch lugs
    if MAIN_TEST_ORK.exists():
        b_s1 = parse_ork_file(MAIN_TEST_ORK).select_stages("stage_1")
        assert len(b_s1.all_rail_buttons) == 1
        assert b_s1.all_launch_lugs == ()
        rec_b = recommend_solver(b_s1, FlightCondition(mach=0.8))
        out_b = build_cfd_domain(b_s1, cad, dom_cfg, rec_b)
        assert out_b.report.is_watertight
