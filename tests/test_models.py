# SPDX-License-Identifier: MIT
"""Atom models: displacement ellipsoids, wireframe and space filling."""
import ast
import json
from pathlib import Path

import numpy as np
import pyvista as pv
import pytest

from panchromium.core.elements import vdw_radius
from panchromium.core.structure import _lattice_from_params, load_cif, u_cif_to_cart
from panchromium.export.blender import export_bpy_script, export_gltf
from panchromium.view import render
from panchromium.view.model import (MODELS, WIRE_RADIUS, atom_radii, atom_shapes, build_scene, default_settings,
                                    ellipsoid_scale, is_anisotropic, not_positive_definite)
from panchromium.view.pick import pick
from panchromium.view.retired_styles import RETIRED_STYLES
from panchromium.view.styles import STYLES

HERE = Path(__file__).parent
CIF = HERE / "adp_monoclinic.cif"    # made-up: Uani, Uiso, no U at all, and a shared Fe/Mn site
ALL_STYLES = {**STYLES, **RETIRED_STYLES}   # the tests still draw with retired styles


def _scene(cif=CIF, **kw):
    s = load_cif(str(cif))
    st = default_settings(s)
    for k, v in kw.items():
        setattr(st, k, v)
    return s, st, build_scene(s, st)


def _rows(s, label):
    return [i for i, x in enumerate(s.labels) if x == label]


# ---------- reading displacement parameters ----------
def test_isotropic_missing_and_anisotropic_sites():
    s = load_cif(str(CIF))
    assert s.has_adps
    for i in _rows(s, "O2"):
        assert np.allclose(s.u_cart[i], 0.025 * np.eye(3))       # Uiso: a sphere in any cell
    for i in _rows(s, "H1"):
        assert np.all(s.u_cart[i] == 0)                           # no U given
    assert not load_cif(str(HERE / "rutile.cif")).has_adps


def test_cif_u_to_cartesian_keeps_the_equivalent_isotropic_u():
    """Ueq = (1/3) Σ Uij a*_i a*_j (a_i · a_j), the standard formula, written without matrices."""
    lat = _lattice_from_params(7.0, 6.0, 8.0, 80, 105, 95)
    u = np.array([[0.011, 0.0015, 0.004], [0.0015, 0.009, -0.001], [0.004, -0.001, 0.016]])
    recip = np.linalg.norm(np.linalg.inv(lat), axis=0)
    ueq = sum(u[i, j] * recip[i] * recip[j] * lat[i] @ lat[j] for i in range(3) for j in range(3)) / 3
    assert np.trace(u_cif_to_cart(u, lat)) / 3 == pytest.approx(ueq)


def test_orthogonal_cell_keeps_u_as_written():
    lat = np.diag([4.0, 5.0, 6.0])
    u = np.array([[0.01, 0.002, 0.0], [0.002, 0.02, 0.001], [0.0, 0.001, 0.03]])
    assert np.allclose(u_cif_to_cart(u, lat), u)


def test_symmetry_copies_turn_their_ellipsoids():
    """In P2₁/c (b unique, b along y) the 2₁ axis flips the signs of Uxy and Uyz, and the inversion changes nothing."""
    s = load_cif(str(CIF))
    i, j, k, m = _rows(s, "Fe1")            # x,y,z; -x,y+½,-z+½; -x,-y,-z; x,-y+½,z+½
    u, flip = s.u_cart[i], np.diag([-1, 1, -1])
    assert np.allclose(s.u_cart[j], flip @ u @ flip)
    assert np.allclose(s.u_cart[k], u)
    assert np.allclose(s.u_cart[m], s.u_cart[j])
    assert not np.allclose(s.u_cart[j], u)          # the test means something: U has Uxy ≠ 0


def test_added_and_selected_atoms_keep_their_u():
    s = load_cif(str(CIF))
    t = s.with_atom("Cl", (0.1, 0.1, 0.9))
    assert len(t.u_cart) == len(t.frac) and np.all(t.u_cart[len(s.frac):] == 0)
    keep = np.array([x != "H1" for x in s.labels])
    assert np.array_equal(s.select(keep).u_cart, s.u_cart[keep])


def test_not_positive_definite_sites_are_named():
    s = load_cif(str(CIF))
    assert not_positive_definite(s) == []
    s.u_cart[_rows(s, "O1")] = np.diag([0.02, 0.01, -0.001])
    assert not_positive_definite(s) == ["O1"]


# ---------- shapes ----------
def test_ellipsoid_scale():
    assert ellipsoid_scale(0.5) == pytest.approx(1.5382, abs=1e-4)
    assert ellipsoid_scale(0.3) < ellipsoid_scale(0.5) < ellipsoid_scale(0.9)


def test_ellipsoid_semi_axes_follow_u():
    s, st, sc = _scene(model="ellipsoid")
    shapes = atom_shapes(sc, st)
    c = ellipsoid_scale(0.95)
    for i in range(len(sc.atoms.cart)):
        u = s.u_cart[sc.atoms.origin[i]]
        if np.any(u):
            assert np.allclose(shapes[i] @ shapes[i].T, c * c * u, atol=1e-9)   # T Tᵀ = c² U
        else:
            r = st.atom_styles[sc.atoms.symbols[i]].radius
            assert np.allclose(shapes[i], r * np.eye(3))                        # no U: a ball


def test_flat_tensor_still_has_a_volume():
    s = load_cif(str(CIF))
    s.u_cart[_rows(s, "O1")] = np.diag([0.02, 0.01, -0.001])
    st = default_settings(s)
    st.model = "ellipsoid"
    sc = build_scene(s, st)
    assert np.all(np.isfinite(atom_shapes(sc, st)))
    assert np.all(np.abs(np.linalg.det(atom_shapes(sc, st))) > 0)


def test_model_radii():
    s, st, sc = _scene()
    syms = sc.atoms.symbols
    st.model = "spacefill"
    plain = ~s.partial[sc.atoms.origin]
    assert np.allclose(atom_radii(sc, st)[plain], [vdw_radius(x) for x in syms[plain]])
    st.model = "wireframe"
    assert np.allclose(atom_radii(sc, st), WIRE_RADIUS)
    st.model = "ellipsoid"
    assert np.all(atom_radii(sc, st) > 0)


# ---------- meshes ----------
def test_ellipsoid_mesh_reaches_its_semi_axes():
    s, st, sc = _scene(model="ellipsoid")
    st.atom_styles["H"].visible = False
    mesh = render.atom_mesh(sc, st, 24)
    sphere = pv.Sphere(radius=1, theta_resolution=24, phi_resolution=24)
    plain = np.where(~s.partial[sc.atoms.origin] & (sc.atoms.symbols != "H"))[0]
    assert mesh.n_points == len(plain) * sphere.n_points
    first = mesh.points[:sphere.n_points] - sc.atoms.cart[plain[0]]
    u = s.u_cart[sc.atoms.origin[plain[0]]]
    # every surface point x satisfies xᵀ (c² U)⁻¹ x = 1
    q = np.einsum("ki,ij,kj->k", first, np.linalg.inv(ellipsoid_scale(0.95) ** 2 * u), first)
    assert np.allclose(q, 1.0)
    assert np.allclose(np.linalg.norm(mesh.point_data["Normals"], axis=1), 1.0)


def test_shared_site_is_an_ellipsoid_too():
    s, st, sc = _scene(model="ellipsoid")
    [(mesh, _)] = render.partial_meshes(sc, st, 16)
    i = np.where(s.partial[sc.atoms.origin])[0][0]
    pts = mesh.points[np.linalg.norm(mesh.points - sc.atoms.cart[i], axis=1) < 1.0] - sc.atoms.cart[i]
    u = s.u_cart[sc.atoms.origin[i]]
    q = np.einsum("ki,ij,kj->k", pts, np.linalg.inv(ellipsoid_scale(0.95) ** 2 * u), pts)
    assert np.allclose(q, 1.0)


def test_principal_ellipses_only_on_anisotropic_atoms():
    s, st, sc = _scene(model="ellipsoid")
    aniso = is_anisotropic(s.u_cart[sc.atoms.origin]).sum()
    assert 0 < aniso < len(sc.atoms.cart)                     # O2 (Uiso) and H1 (none) get none
    assert render.ellipse_mesh(sc, st).n_lines == 3 * aniso
    st.principal_ellipses = False
    assert render.ellipse_mesh(sc, st) is None
    st.model = "ball"
    st.principal_ellipses = True
    assert render.ellipse_mesh(sc, st) is None


def test_principal_ellipses_lie_on_the_drawn_surface():
    """The rings follow the faces of the sphere mesh the atoms are drawn with, not the true ellipsoid, which
    bulges out between the mesh's corners: they must not float above the drawn surface."""
    sphere = pv.Sphere(radius=1, theta_resolution=render.ATOM_RES, phi_resolution=render.ATOM_RES)
    def stand_off(pts):
        hits = [sphere.ray_trace((0, 0, 0), 2 * p, first_point=True)[0] for p in pts]
        return np.array([np.linalg.norm(p) / np.linalg.norm(h) - 1 for p, h in zip(pts, hits)])

    assert np.abs(stand_off(render._unit_rings(48, render.ATOM_RES))).max() < 1e-6   # on the faces
    assert stand_off(render._unit_rings(48, None)).max() > 0.005                      # the true ellipsoid floats


def test_principal_ellipse_thickness_reaches_the_exports():
    from panchromium.export.blender import _ELLIPSE_RADIUS, ellipse_radius
    s, st, sc = _scene(model="ellipsoid")
    assert ellipse_radius(st) == _ELLIPSE_RADIUS          # 1.4 px, the default
    st.ellipse_width = 2.8
    assert ellipse_radius(st) == round(2 * _ELLIPSE_RADIUS, 5)


def test_wireframe_draws_lines_and_lone_atoms():
    s, st, sc = _scene(model="wireframe")
    assert render.atom_mesh(sc, st) is None and render.partial_meshes(sc, st) == []
    wire = render.wire_mesh(sc, st)
    same = sum(sc.atoms.symbols[i] == sc.atoms.symbols[j] for i, j in sc.pairs)
    assert wire.n_lines == 2 * len(sc.pairs) - same           # two-tone: two halves, one line for Fe-Fe
    for r in st.bond_rules:
        r.enabled = False
    sc = build_scene(s, st)
    assert render.wire_mesh(sc, st) is None
    assert render.lone_atoms(sc, st).n_points == len(sc.atoms.cart)


def test_space_filling_has_no_bonds():
    _, st, sc = _scene(model="spacefill")
    assert len(sc.pairs) and render.bond_mesh(sc, st) is None
    st.model = "ball"
    assert render.bond_mesh(sc, st) is not None


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("style", ["Classic", "Pencil-hatched"])
def test_every_model_draws_in_every_kind_of_style(model, style):
    _, st, sc = _scene(model=model)
    pl = pv.Plotter(off_screen=True, window_size=(160, 120))
    render.apply_look(pl, ALL_STYLES[style])
    fog = render.Fog(pl, 0.5)
    actors = render.draw_scene(pl, sc, st, ALL_STYLES[style], fog=fog)
    assert ("wire" in actors) == (model == "wireframe")
    assert ("atoms" in actors) == (model != "wireframe")
    assert ("bonds" in actors) == (model in ("ball", "ellipsoid"))
    assert ("atoms_ellipses" in actors) == (model == "ellipsoid")
    pl.render()
    pl.close()


@pytest.mark.parametrize("model", MODELS)
def test_selection_and_picking_follow_the_model(model):
    _, st, sc = _scene(model=model)
    i = int(np.argmax(sc.atoms.cart[:, 2]))           # the top atom, seen from above
    o = sc.atoms.cart[i] + np.array([0, 0, 50.0])
    hit = pick(sc, st, o, np.array([0, 0, -1.0]))
    assert hit is not None and hit.kind in ("atoms", "bonds")
    sel = sc.all_items()
    assert render.selection_mesh(sc, st, sel) is not None


def test_exports_in_other_models(tmp_path):
    _, st, sc = _scene(model="ellipsoid")
    export_gltf(sc, st, tmp_path / "x.gltf")              # ellipsoids go to glTF as drawn
    export_bpy_script(sc, st, tmp_path / "x.py")
    assert st.model == "ellipsoid"
    st.model = "wireframe"
    export_gltf(sc, st, tmp_path / "y.gltf")


# ---------- ellipsoids and principal ellipses in the exports ----------
def _script_data(path):
    return json.loads(path.read_text(encoding="utf-8").split('r"""', 1)[1].split('"""', 1)[0])


def test_blender_script_builds_ellipsoids_and_their_rings(tmp_path):
    _, st, sc = _scene(model="ellipsoid")
    out = tmp_path / "x.py"
    export_bpy_script(sc, st, out)
    ast.parse(out.read_text(encoding="utf-8"))
    d = _script_data(out)
    shapes = atom_shapes(sc, st)
    for el, a in d["atoms"].items():
        m = np.asarray(a["shape"])
        assert len(m) == len(a["pos"]) and np.all(np.linalg.det(m) > 0)     # never mirrored
        for pos, shape in zip(a["pos"], m):                                # same ellipsoid as the view's
            i = int(np.argmin(np.linalg.norm(sc.atoms.cart - pos, axis=1)))
            assert np.allclose(shape @ shape.T, shapes[i] @ shapes[i].T, atol=1e-3)
    assert all("shape" in g for g in d["partial"])
    n_aniso = int((is_anisotropic(sc.structure.u_cart[sc.atoms.origin])).sum())
    assert len(d["ellipses"]["atoms"]) == n_aniso > 0
    assert d["ellipses"]["radius"] > 0

    st.principal_ellipses = False
    export_bpy_script(sc, st, out)
    assert _script_data(out)["ellipses"]["atoms"] == []


@pytest.mark.parametrize("model", ["ball", "wireframe", "spacefill"])
def test_blender_script_other_models_have_no_shapes_or_rings(tmp_path, model):
    _, st, sc = _scene(model=model)
    out = tmp_path / "x.py"
    export_bpy_script(sc, st, out)
    d = _script_data(out)
    assert d["ellipses"]["atoms"] == []
    assert all("shape" not in a for a in d["atoms"].values())
    want = vdw_radius if model == "spacefill" else (lambda el: st.atom_styles[el].radius)
    assert all(a["radius"] == pytest.approx(want(el)) for el, a in d["atoms"].items())


def test_gltf_carries_the_principal_ellipses_as_tubes(tmp_path):
    _, st, sc = _scene(model="ellipsoid")
    export_gltf(sc, st, tmp_path / "on.gltf")
    st.principal_ellipses = False
    export_gltf(sc, st, tmp_path / "off.gltf")
    on, off = (json.loads((tmp_path / f).read_text(encoding="utf-8")) for f in ("on.gltf", "off.gltf"))
    assert len(on["meshes"]) == len(off["meshes"]) + 1
    modes = {p.get("mode", 4) for m in on["meshes"] for p in m["primitives"]}
    assert modes == {4}                                                     # triangles only: Blender renders them


def test_ellipsoids_default_to_95_percent():
    assert _scene()[1].probability == 0.95
