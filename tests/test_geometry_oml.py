"""Geometry kernel tests: watertight B-Rep OML across fin profiles, cant, and real ORK files."""

from __future__ import annotations

from pathlib import Path

import pytest

from ork2cfd.geometry import build_rocket_oml
from ork2cfd.models import CadConfig
from ork2cfd.parser import parse_ork_file
from tests.conftest import REAL_ORK_CANDIDATES, make_synthetic_ork_xml


@pytest.mark.parametrize("cross_section", ["square", "rounded", "airfoil", "hexagonal"])
def test_oml_watertight_across_fin_cross_sections(tmp_path: Path, cross_section: str) -> None:
    p = tmp_path / f"cs_{cross_section}.ork"
    p.write_text(
        make_synthetic_ork_xml(fin_tag="trapezoidfinset", cross_section=cross_section),
        encoding="utf-8",
    )
    rocket = parse_ork_file(p)
    out = build_rocket_oml(rocket, CadConfig())

    assert out.oml_stats.is_valid
    assert out.oml_stats.is_watertight
    assert out.oml_stats.free_edge_count == 0
    assert out.oml_stats.solid_count == 1
    assert out.oml_stats.volume_m3 > out.body_stats.volume_m3


@pytest.mark.parametrize("fin_tag", ["ellipticalfinset", "freeformfinset"])
def test_oml_elliptical_and_freeform_fins(tmp_path: Path, fin_tag: str) -> None:
    p = tmp_path / f"{fin_tag}.ork"
    p.write_text(make_synthetic_ork_xml(fin_tag=fin_tag), encoding="utf-8")
    rocket = parse_ork_file(p)
    out = build_rocket_oml(rocket, CadConfig())

    assert out.oml_stats.is_watertight
    assert out.oml_stats.free_edge_count == 0
    assert out.oml_stats.volume_m3 > out.body_stats.volume_m3


def test_oml_canted_fins_and_rail_buttons(tmp_path: Path) -> None:
    p = tmp_path / "canted_rail.ork"
    p.write_text(
        make_synthetic_ork_xml(cant_deg=1.5, include_rail_button=True),
        encoding="utf-8",
    )
    rocket = parse_ork_file(p)
    out = build_rocket_oml(rocket, CadConfig(include_rail_buttons=True))

    assert out.oml_stats.is_watertight
    assert out.oml_stats.free_edge_count == 0
    assert out.oml_stats.volume_m3 > out.body_stats.volume_m3


@pytest.mark.parametrize("ork_path", [p for p in REAL_ORK_CANDIDATES if p.exists()])
def test_oml_real_team_ork_files(ork_path: Path) -> None:
    rocket = parse_ork_file(ork_path)
    out = build_rocket_oml(rocket, CadConfig())
    assert out.oml_stats.is_valid
    assert out.oml_stats.is_watertight
    assert out.oml_stats.free_edge_count == 0
    assert out.oml_stats.volume_m3 > 0.0


def test_wave2_conical_blunting_canted_sagitta_and_fillets(tmp_path: Path) -> None:
    """Verify conical tip blunting, canted fin root sagitta, and clean root fillets."""
    from ork2cfd.geometry.validator import validate_brep_shape
    from ork2cfd.models import BodyComponent, FinCrossSection, FinSet, RocketModel, Stage

    rkt = RocketModel(
        name="CantedCone",
        stages=(
            Stage(
                name="S1",
                components=(
                    BodyComponent(
                        "Cone", "nosecone", 0.25, 0.0, 0.03, shape="conical",
                        axial_start=0.0, axial_end=0.25,
                    ),
                    BodyComponent(
                        "Body", "bodytube", 0.50, 0.03, 0.03,
                        axial_start=0.25, axial_end=0.75,
                        fins=(
                            FinSet(
                                "Canted", "trapezoid", 4, 0.20, 0.08, 0.06, 0.04, 0.003,
                                FinCrossSection.SQUARE, cant_deg=10.0, fillet_radius=0.004,
                                global_root_le_x=0.50, global_root_te_x=0.70,
                            ),
                        ),
                    ),
                ),
                axial_start=0.0,
                axial_end=0.75,
            ),
        ),
    )
    out = build_rocket_oml(rkt, CadConfig(tip_blunt_radius_m=0.003, apply_fin_fillets=True))
    assert out.oml_stats.is_valid
    assert out.oml_stats.is_watertight
    assert out.oml_stats.solid_count == 1
    assert out.oml_stats.free_edge_count == 0

    # Disconnected two-solid compound must fail strict single-solid watertightness
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Trsf, gp_Vec
    from OCP.TopoDS import TopoDS_Compound

    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    builder.Add(comp, out.oml_shape)
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(0.0, 0.0, 500.0))
    builder.Add(comp, BRepBuilderAPI_Transform(out.oml_shape, trsf, True).Shape())
    st_multi = validate_brep_shape(comp)
    assert st_multi.solid_count == 2
    assert st_multi.is_watertight is False
