# SPDX-License-Identifier: MIT
"""Which bond pairs start switched on: those with atoms within their range in the crystal, but not two cations
that are only near because of the anions between them."""
from pathlib import Path

from panchromium.core.structure import load_cif
from panchromium.view.model import default_settings

HERE = Path(__file__).parent


def _defaults(name):
    return {(r.a, r.b): r.enabled for r in default_settings(load_cif(str(HERE / name))).bond_rules}


def test_same_element_pair_in_range_starts_on():
    on = _defaults("rutile.cif")
    assert on[("O", "Ti")] is True
    assert on[("Ti", "Ti")] is False     # Ti-Ti 2.96 A along c is in range, but only the O between hold it
    assert on[("O", "O")] is False       # no O-O pair is that close


def test_pair_with_nothing_in_range_starts_off():
    on = _defaults("NaCl.cif")
    assert on == {("Cl", "Cl"): False, ("Cl", "Na"): True, ("Na", "Na"): False}
    assert _defaults("Bi12Rh3Cu2I5.cif")[("Bi", "I")] is False


def test_elements_sharing_a_site_still_start_off():
    assert _defaults("occupancy_mixed.cif")[("Fe", "Mn")] is False


def test_cation_pairs_held_by_anions_start_off():
    on = _defaults("a-Na2[Y(BO3)(OH)2].cif")
    assert {p for p, v in on.items() if v} == {("B", "O"), ("H", "O"), ("Na", "O"), ("O", "Y")}
    bi = _defaults("Bi12Rh3Cu2I5.cif")              # a Bi-Rh cluster: its metal-metal bonds are real
    assert bi[("Bi", "Bi")] and bi[("Bi", "Rh")] and bi[("Cu", "I")]
    assert not bi[("Cu", "Cu")] and not bi[("Bi", "Cu")]
    assert _defaults("anthracene_cod.cif")[("C", "C")]   # C is anion-like: organic pairs are untouched
