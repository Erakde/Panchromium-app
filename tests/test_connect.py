# SPDX-License-Identifier: MIT
"""The bonds follow the Bonds table at once: which bonds exist and how they look."""
from pathlib import Path

from panchromium.core.structure import load_cif
from panchromium.view.model import build_scene, default_settings

CIF = str(Path(__file__).parent / "NaCl.cif")


def _setup():
    s = load_cif(CIF)
    st = default_settings(s)
    return s, st, next(r for r in st.bond_rules if r.a != r.b)


def test_table_edits_apply_at_once():
    s, st, rule = _setup()
    assert len(build_scene(s, st).pairs) > 0
    rule.enabled = False
    assert len(build_scene(s, st).pairs) == 0
    rule.enabled, rule.max_len = True, 0.5              # too short for any Na-Cl pair
    assert len(build_scene(s, st).pairs) == 0


def test_styles_come_from_the_live_table():
    s, st, rule = _setup()
    rule.radius, rule.color = 0.3, "#123456"
    sc = build_scene(s, st)
    assert st.bond_rules[sc.rule_idx[0]] is rule        # the renderer reads styles from the live table
