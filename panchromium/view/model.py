# SPDX-License-Identifier: MIT
"""Display model: everything the viewer and exporters need, computed from a Structure + settings."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from ..core.bonds import BondRule, Polyhedra, auto_rules, build_polyhedra, find_bonds
from ..core.elements import covalent_radius, default_color, vdw_radius
from ..core.structure import FULL_OCCUPANCY, Structure
from ..core.supercell import AtomSet, build_supercell, subset
from .styles import Material

VACANCY_COLOR = "#ffffff"
HISTOGRAM_CUTOFF = 8.0  # Å, the longest bond the table can ask for
COMPLETE_LIMIT = 5000   # atoms; past this a fragment is treated as an extended network
# How atoms are drawn: balls and sticks, displacement ellipsoids and sticks, sticks as lines, or touching spheres.
MODELS = ("ball", "ellipsoid", "wireframe", "spacefill")
WIRE_RADIUS = 0.25      # Å, how near a click must come to an atom in the wireframe model, which draws none
MIN_U = 1e-5            # Å², the smallest axis variance drawn: a flat or non-positive-definite tensor stays visible


@dataclass
class AtomStyle:
    color: str
    radius: float            # drawn sphere radius, Å
    visible: bool = True
    material: Material | None = None   # None: the material chosen for all atoms


@dataclass(frozen=True)
class AtomLook:
    """One atom's own look, over its element's. Partial and shared sites keep their element's look."""
    color: str | None = None           # None: the element's colour
    scale: float = 1.0                 # its size, times the element's (balls and space filling)
    material: Material | None = None   # None: the element's material

    def __bool__(self) -> bool:
        return self.color is not None or self.scale != 1.0 or self.material is not None


EDGE_SHAPES = ("line", "tube")                 # screen lines of a width in px, or round bars with depth
EDGE_PATTERNS = ("solid", "dashed", "dotted")
EDGE_TINTS = ("default", "polyhedron", "own")   # DEFAULT_EDGE_COLOR, the faces' colour, or edge_color
DEFAULT_EDGE_COLOR = "#cccccc"                  # light grey, 80 % of the way to white
BACK_EDGES = ("same", "dashed", "hidden")      # edges on the far side: like the others, dashed, or not drawn


@dataclass
class PolyStyle:
    """A polyhedra rule (Settings.poly_styles): which polyhedra to build around one centre element, with which
    corner elements, and how they look; or one polyhedron with a look of its own (Settings.poly_looks).

    A polyhedron's own look uses every field except `ligands`, `whole_element` and `center`, which stay the rule's."""
    color: str | None = None      # None: the centre atom's colour, and it follows that colour when it changes
    opacity: float = 0.6
    edges: bool = True
    ligands: set[str] | None = None   # the corner elements; None: every bonded neighbour of another element
    whole_element: bool = True    # False: switched off (an all-neighbours rule still draws Settings.poly_centers)
    center: str | None = None     # the centre element; None: the rule's key in Settings.poly_styles is the element
    finish: str = "Flat"          # a name in styles.POLY_FINISHES
    edge_shape: str = "tube"      # one of EDGE_SHAPES
    edge_pattern: str = "solid"   # one of EDGE_PATTERNS
    edge_width: float = 1.5       # px, for lines
    edge_radius: float = 0.05     # Å, half the thickness of a tube
    edge_tint: str = "default"    # one of EDGE_TINTS
    edge_color: str = DEFAULT_EDGE_COLOR   # used when edge_tint is "own"
    edge_material: Material | None = None   # tubes only; None: the centre atom's (see edge_surface)
    back_edges: str = "same"      # one of BACK_EDGES
    hide_bonds: bool = False      # leave out the bonds from the centre to the corners
    show_center: bool = True      # draw the centre atom
    corner_scale: float = 1.0     # the corner atoms' size, times their own; 0 hides them
    face_tolerance: float = 1.0   # degrees: neighbouring triangles this close in direction merge into one face

    def own_look(self) -> PolyStyle:
        """This look as a single polyhedron's own: what only an element's style decides is left at its default."""
        return replace(self, ligands=None, whole_element=True)


CELL_SHAPES = ("line", "dashed", "cylinder", "square")


@dataclass
class CellStyle:
    """How the unit-cell outline is drawn."""
    color: str | None = None      # None: the view style's line colour
    shape: str = "cylinder"       # one of CELL_SHAPES: screen lines, or round or square bars with depth
    width: float | None = None    # px, for line and dashed; None: the view style's line width
    radius: float = 0.04          # Å, half the thickness of a cylinder or square bar
    material: Material | None = None   # bars only; None: the material chosen for all atoms
    shadows: bool = False         # Blender: the cell casts shadows (on itself and the crystal); off by default

    @property
    def solid(self) -> bool:
        return self.shape in ("cylinder", "square")


AXIS_HEADS = ("none", "cone", "round")     # a flat end, an arrowhead, or a rounded cap
AXIS_COLORS = ("#e04848", "#3fae4d", "#3d7be0")     # a, b, c, when they are told apart


@dataclass
class AxesStyle:
    """The a, b and c axes: a marker of its own on the screen, not part of the crystal.

    It sits at a place in the view and turns with the camera. By default the three arrows share one
    colour and one length; with `shared` off each arrow has its own. Sizes are in screen pixels (scaled
    with the display's own scaling), so the marker looks the same in a large or small window and on any
    screen; the position is a share of the window, so it stays in its corner."""
    shared: bool = True
    color: str = "#808080"
    colors: tuple[str, str, str] = AXIS_COLORS           # used when not shared
    scales: tuple[float, float, float] = (1.0, 1.0, 1.0) # arrow lengths when not shared, relative to the full size
    head: str = "round"                                  # one of AXIS_HEADS
    labels: bool = True
    size: float = 200.0                                  # px, the marker's side
    thickness: float = 8.0                               # px, an arrow's shaft diameter
    label_size: float = 38.0                             # px, the labels' height
    label_gap: float = 5.0                               # px, from an arrow's tip to its label's nearest edge
    font_family: str = "Arial"                           # a system font; Arial, Times and Courier work without more
    bold: bool = True
    italic: bool = True
    x: float = 0.10                                      # the marker's centre, as a share of the window's width, from the left
    y: float = 0.10                                      # ... and of its height, from the bottom

    @property
    def arrow_colors(self) -> tuple[str, str, str]:
        return (self.color,) * 3 if self.shared else tuple(self.colors)

    @property
    def arrow_scales(self) -> tuple[float, float, float]:
        return (1.0,) * 3 if self.shared else tuple(self.scales)


AXES_HOME = (AxesStyle.x, AxesStyle.y)      # where "Reset position" sends the marker


@dataclass
class LegendStyle:
    """The legend: one entry per element in the picture, a ball of the element's colour and its symbol.
    The entries go down in a column, or across in a row when `horizontal` is on.

    Like the axes it is a marker of its own on the screen, not part of the crystal, and it does not turn. Sizes
    are in screen pixels (scaled with the display's own scaling); the position is a share of the window."""
    ball_size: float = 36.0          # px, a ball's diameter
    label_size: float = 36.0         # px, the symbols' height
    label_gap: float = 6.0           # px, from a ball to its symbol
    spacing: float = 8.0             # px, between two entries
    horizontal: bool = False         # False: entries in a column, one under the other; True: side by side in a row
    font_family: str = "Arial"       # a system font, as for the axes labels
    bold: bool = False
    italic: bool = False
    text_color: str | None = None    # None: black on a light background, white on a dark one
    x: float = 0.80                  # the legend's top left corner, as a share of the window's width, from the left
    y: float = 0.92                  # ... and of its height, from the bottom

    @property
    def row_height(self) -> float:
        return max(self.ball_size, self.label_size) + self.spacing


LEGEND_HOME = (LegendStyle.x, LegendStyle.y)      # where "Reset position" sends the legend


@dataclass(frozen=True)
class ItemSet:
    """Atoms, bonds and polyhedra by key, for hand edits and selections.

    A key survives rebuilds, so edits hold when the grid or bond table changes. An atom's key is its
    position, a bond's is its two atoms' keys, and a polyhedron's is its centre atom's key.
    """
    atoms: frozenset = frozenset()
    bonds: frozenset = frozenset()
    polyhedra: frozenset = frozenset()

    def _combine(self, other: "ItemSet", op) -> "ItemSet":
        return ItemSet(op(self.atoms, other.atoms), op(self.bonds, other.bonds), op(self.polyhedra, other.polyhedra))

    def __or__(self, other):
        return self._combine(other, frozenset.union)

    def __and__(self, other):
        return self._combine(other, frozenset.intersection)

    def __sub__(self, other):
        return self._combine(other, frozenset.difference)

    def __xor__(self, other):
        return self._combine(other, frozenset.symmetric_difference)

    def __bool__(self):
        return bool(self.atoms or self.bonds or self.polyhedra)


def single_item(kind: str, key: tuple) -> ItemSet:
    return ItemSet(**{kind: frozenset([key])})


class EditHistory:
    """Undo and redo over hand edits. The states never change, so keeping them is safe."""

    def __init__(self):
        self._undo: list = []
        self._redo: list = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def record(self, current) -> None:
        self._undo.append(current)
        self._redo.clear()

    def undo(self, current):
        self._redo.append(current)
        return self._undo.pop()

    def redo(self, current):
        self._undo.append(current)
        return self._redo.pop()


@dataclass
class Settings:
    grid: tuple[int, int, int] = (1, 1, 1)
    boundary: bool = True          # also draw atoms on the far faces of the grid box
    complete: bool = True          # add atoms just outside the box that are bonded to atoms inside
    whole_molecules: bool = False  # filling a box draws molecules whole instead of cutting them at its walls
    show_cell: bool = True
    cell_style: CellStyle = field(default_factory=CellStyle)
    show_axes: bool = True
    axes_style: AxesStyle = field(default_factory=AxesStyle)
    show_legend: bool = True
    legend_style: LegendStyle = field(default_factory=LegendStyle)
    partial_transparent: bool = False   # unoccupied space as see-through sphere, not a white sector
    major_only: bool = False            # hide the less occupied disorder groups
    atom_styles: dict[str, AtomStyle] = field(default_factory=dict)
    bond_rules: list[BondRule] = field(default_factory=list)
    edits: ItemSet = field(default_factory=ItemSet)  # what the user deleted from the picture
    picture: frozenset | None = None   # keys of the atoms the user built; None: fill the grid instead
    inserted: frozenset = frozenset()     # bonds the user added by hand, whatever the table says
    unmade: frozenset = frozenset()       # bonds the table allows that came in with atoms added while Auto-connect was off
    poly_centers: frozenset = frozenset() # atoms the user chose as polyhedron centres
    poly_styles: dict[str, PolyStyle] = field(default_factory=dict)
    poly_looks: dict[tuple, PolyStyle] = field(default_factory=dict)  # by centre atom key: polyhedra with a look of their own
    atom_looks: dict[tuple, AtomLook] = field(default_factory=dict)   # by atom key: atoms with a look of their own
    bond_looks: dict[tuple, Material] = field(default_factory=dict)   # by bond key: bonds with a material of their own
    model: str = "ball"                  # one of MODELS
    probability: float = 0.95            # ellipsoids enclose the atom's centre with this probability
    principal_ellipses: bool = True      # draw the three principal ellipses on anisotropic atoms
    ellipse_width: float = 1.4           # px, the principal ellipses' line width (Blender's tubes scale with it)
    wire_width: float = 3.0              # px, bond lines in the wireframe model


def rule_key(el: str, ligands: set[str] | None) -> str:
    """The key in Settings.poly_styles of the polyhedra rule for centre `el` and these corner elements:
    the element alone for every neighbour ("Cu"), else with its corners ("Cu-I", "Cu-I_O")."""
    return el if not ligands else f"{el}-{'_'.join(sorted(ligands))}"


def rule_element(st: Settings, rule: str) -> str:
    """The centre element of a polyhedra rule."""
    ps = st.poly_styles.get(rule)
    return ps.center if ps is not None and ps.center else rule


def rule_label(st: Settings, rule: str) -> str:
    """A rule as the user reads it: "Cu – I, O", or "Cu – all neighbours"."""
    ps = st.poly_styles.get(rule)
    corners = ", ".join(sorted(ps.ligands)) if ps is not None and ps.ligands else "all neighbours"
    return f"{rule_element(st, rule)} – {corners}"


def poly_color(st: Settings, rule: str, ps: PolyStyle | None = None) -> str:
    """A polyhedron's colour: its own if the user chose one, otherwise its centre atom's.
    `rule` is its key in Settings.poly_styles; `ps` is the look to use, by default the rule's."""
    ps = ps or st.poly_styles.get(rule)
    if ps is not None and ps.color:
        return ps.color
    sty = st.atom_styles.get(rule_element(st, rule))
    return sty.color if sty else "#4c9be8"


def poly_style_of(st: Settings, rule: str, key: tuple) -> PolyStyle:
    """The look of the polyhedron around the centre atom `key`: its own, or its rule's."""
    return st.poly_looks.get(key) or st.poly_styles[rule]


@dataclass
class PolyGroup:
    """Polyhedra drawn together because they share a look and a colour: all of a rule's, or those of one
    own look, or those whose centre atom has a colour of its own."""
    name: str               # "Ti" (or "Ti-O") for the rule's look, "Ti.1", "Ti.2", ... for the others
    element: str            # the centre element
    style: PolyStyle
    centers: list[int]      # places in sc.polyhedra[rule].centers
    color: str = "#4c9be8"  # the faces' colour
    rule: str = ""          # the key in Settings.poly_styles and Scene.polyhedra


def center_poly_color(sc: Scene, st: Settings, rule: str, center: int, ps: PolyStyle) -> str:
    """The colour of the polyhedron around atom `center`: its own if chosen, else its centre atom's own colour
    (an atom given a colour of its own on the Atoms tab), else the centre element's."""
    if ps.color:
        return ps.color
    if not sc.structure.partial[sc.atoms.origin[center]]:
        look = st.atom_looks.get(sc.atom_key(center))
        if look is not None and look.color:
            return look.color
    return poly_color(st, rule, ps)


def poly_groups(sc: Scene, st: Settings) -> list[PolyGroup]:
    """Every drawn polyhedron, grouped by look and colour; a rule's own group comes first."""
    out = []
    for rule, ps in st.poly_styles.items():
        p = sc.polyhedra.get(rule)
        if p is None or not p.faces:
            continue
        el = rule_element(st, rule)
        keys: list[tuple] = [(None, poly_color(st, rule, ps))]     # (own look or None, colour); the rule's first
        members: dict[int, list[int]] = {}
        for n, c in enumerate(p.centers):
            own = st.poly_looks.get(sc.atom_key(c))
            key = (own, center_poly_color(sc, st, rule, c, own or ps))
            k = next((i for i, kk in enumerate(keys) if kk == key), None)
            if k is None:
                keys.append(key)
                k = len(keys) - 1
            members.setdefault(k, []).append(n)
        out += [PolyGroup(rule if k == 0 else f"{rule}.{k}", el, keys[k][0] or ps, members[k], keys[k][1], rule)
                for k in range(len(keys)) if k in members]
    return out


def poly_atom_scales(sc: Scene, st: Settings) -> np.ndarray:
    """(M,) how big polyhedra want each drawn atom, times its size: 1 untouched, 0 hidden.

    A polyhedron can hide its centre atom and shrink or hide its corner atoms. An atom at the corner of
    several polyhedra takes the smallest size any of them asks for."""
    scale = np.ones(len(sc.atoms.cart))
    for g in poly_groups(sc, st):
        ps, p = g.style, sc.polyhedra[g.rule]
        if not ps.show_center:
            scale[[p.centers[n] for n in g.centers]] = 0.0
        if ps.corner_scale != 1.0 and len(p.point_atom):
            corners = p.point_atom[np.isin(p.point_center, g.centers)]
            scale[corners] = np.minimum(scale[corners], max(ps.corner_scale, 0.0))
    return scale


def element_material(st: Settings, el: str, common: Material | None) -> Material | None:
    """The element's own material, or the one for all atoms; None for the style's finish."""
    sty = st.atom_styles.get(el)
    return sty.material if sty is not None and sty.material is not None else common


def bond_surface(rule: BondRule, atom_material: Material | None, common: Material | None) -> Material | None:
    """The material of a piece of bond: the pair's own; else a two-tone half takes its atom's (`atom_material`)
    and a bond of one colour the one for all atoms and bonds (None: the style's finish)."""
    if rule.material is not None:
        return rule.material
    return common if rule.color else atom_material


def edge_surface(st: Settings, el: str, ps: PolyStyle, common: Material | None) -> Material | None:
    """The material of a polyhedron's tube edges: their own, else the centre atom's (its element's, else the one
    for all atoms; None for the style's finish). A lamp's light stays in the atom: the edges don't shine."""
    m = ps.edge_material if ps.edge_material is not None else element_material(st, el, common)
    return replace(m, lamp=0.0) if m is not None and m.lamp else m


def atom_looks(sc: Scene, st: Settings) -> list[AtomLook | None]:
    """Each drawn atom's own look, or None. Partial and shared sites have none."""
    if not st.atom_looks:
        return [None] * len(sc.atoms.cart)
    partial = sc.structure.partial[sc.atoms.origin]
    return [None if partial[i] else st.atom_looks.get(sc.atom_key(i)) for i in range(len(sc.atoms.cart))]


def atom_colors(sc: Scene, st: Settings) -> list[str]:
    """Each drawn atom's colour: its own, or its element's."""
    looks = atom_looks(sc, st)
    return [lk.color if lk is not None and lk.color else st.atom_styles[el].color
            for el, lk in zip(sc.atoms.symbols, looks)]


def legend_entries(sc: Scene, st: Settings) -> list[tuple[str, str]]:
    """(element, colour) for the legend: each visible element drawn in the picture, in the structure's order.
    The colour is the element's own; atoms given a look of their own keep the element's row."""
    s, seen = sc.structure, {}
    for o in dict.fromkeys(sc.atoms.origin.tolist()):
        for el, _ in s.composition(int(o)):
            sty = st.atom_styles.get(el)
            if sty is not None and sty.visible:
                seen.setdefault(el, sty.color)
    order = list(dict.fromkeys(s.symbols))
    return sorted(seen.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order))


def atom_scales(sc: Scene, st: Settings) -> np.ndarray:
    """(M,) each drawn atom's size factor over its element's radius: its own size, times what polyhedra ask for."""
    own = np.array([lk.scale if lk is not None else 1.0 for lk in atom_looks(sc, st)], float)
    return own * poly_atom_scales(sc, st) if st.poly_styles else own


def atom_materials(sc: Scene, st: Settings, common: Material | None) -> list[Material | None]:
    """Each drawn atom's material: its own, its element's, or the common one (None: the style's finish)."""
    looks = atom_looks(sc, st)
    return [lk.material if lk is not None and lk.material is not None else element_material(st, el, common)
            for el, lk in zip(sc.atoms.symbols, looks)]


def material_groups(sc: Scene, st: Settings,
                    common: Material | None) -> list[tuple[Material | None, np.ndarray, str | None]]:
    """(material, atoms mask, highlight colour): the atoms drawn together because they share a material.

    A metal's highlight takes its atom's colour, and VTK has one highlight colour per mesh, so the atoms of
    a metallic material are drawn apart by colour. The group of the common material comes first."""
    mats, colors = atom_materials(sc, st, common), atom_colors(sc, st)
    groups: dict[tuple, list] = {}
    for i, (mat, col) in enumerate(zip(mats, colors)):
        groups.setdefault((mat, col if mat is not None and mat.metallic > 0 else None), []).append(i)
    if not groups:
        groups[common, None] = []
    order = sorted(groups, key=lambda k: (k[0] is not common, k[1] or ""))
    n = len(sc.atoms.cart)
    out = []
    for mat, col in order:
        mask = np.zeros(n, bool)
        mask[groups[mat, col]] = True
        out.append((mat, mask, col))
    return out


# Elements that take the anion's part next to metals and the like (Pauling electronegativity about 2.5 and up).
ANION_LIKE = frozenset({"C", "N", "O", "F", "S", "Cl", "Se", "Br", "I", "Te"})


def default_settings(s: Structure) -> Settings:
    st = Settings()
    for el in s.elements:
        st.atom_styles[el] = AtomStyle(default_color(el), round(covalent_radius(el) * 0.4, 3))
    st.bond_rules = auto_rules(s.symbols)
    # A pair starts on when the crystal has two such atoms within its range, and off when it has none.
    # Elements sharing a site stand in for each other rather than bond, so those pairs start off too.
    shortest = _shortest_in_range(s, st.bond_rules)
    sharing = {frozenset(e for e, _ in s.composition(i)) for i in range(len(s.frac))}
    cation_off = _cation_pairs_off(st.bond_rules, shortest)
    for i, r in enumerate(st.bond_rules):
        r.enabled = (i in shortest and i not in cation_off
                     and not (r.a != r.b and any({r.a, r.b} <= c for c in sharing)))
    return st


def _closeness(rule: BondRule, d: float) -> float:
    """A distance over the two covalent radii: under 1 is closer than a single bond."""
    return d / (covalent_radius(rule.a) + covalent_radius(rule.b))


def _cation_pairs_off(rules: list[BondRule], shortest: dict[int, float]) -> set[int]:
    """Pairs of two cation-like elements (neither in ANION_LIKE: metals, B, Si, P, H...) that are only near
    each other because their anions hold them there, like Ti-Ti in rutile or Na-Y in a borate. Such a pair
    stays on only when its atoms are closer (for their size) than each of them is to its nearest anion, as
    Bi-Bi and Bi-Rh in a Bi cluster. Elements with no anion near, as in an alloy, keep all their pairs."""
    best: dict[str, float] = {}      # each cation-like element: how close it comes to an anion
    for i, d in shortest.items():
        r = rules[i]
        if (r.a in ANION_LIKE) != (r.b in ANION_LIKE):
            cation = r.b if r.a in ANION_LIKE else r.a
            best[cation] = min(best.get(cation, np.inf), _closeness(r, d))
    return {i for i, d in shortest.items()
            if rules[i].a not in ANION_LIKE and rules[i].b not in ANION_LIKE
            and _closeness(rules[i], d) >= min(best.get(rules[i].a, np.inf), best.get(rules[i].b, np.inf))}


def _shortest_in_range(s: Structure, rules: list[BondRule]) -> dict[int, float]:
    """Rule index -> the shortest distance between its two elements in the crystal within the rule's
    [min_len, max_len], for the rules that have one, leaving out pairs that disorder never lets exist together."""
    full = build_supercell(s, (1, 1, 1), False, pad=_pad(s, [replace(r, enabled=True) for r in rules]))
    found = {}
    for i, r in enumerate(rules):
        home = np.where(full.core & (full.symbols == r.a))[0]
        others = np.where(full.symbols == r.b)[0]
        if not len(home) or not len(others):
            continue
        near = cKDTree(full.cart[home]).sparse_distance_matrix(cKDTree(full.cart[others]), r.max_len,
                                                                output_type="ndarray")
        keep = near["v"] >= max(r.min_len, 1e-3)
        if s.has_disorder and keep.any():
            keep &= ~s.disorder_conflict(full.origin[home[near["i"]]], full.origin[others[near["j"]]])
        if keep.any():
            found[i] = float(near["v"][keep].min())
    return found


@dataclass
class Scene:
    structure: Structure
    atoms: AtomSet           # displayed atoms only
    pairs: np.ndarray        # indices into `atoms`
    rule_idx: np.ndarray
    polyhedra: dict[str, Polyhedra]   # points are Cartesian copies; centres and ligands index `atoms`

    @cached_property
    def _atom_keys(self) -> list[tuple]:
        return list(map(tuple, _position_keys(self.atoms).tolist()))

    @cached_property
    def _bond_keys(self) -> list[tuple]:
        keys = self._atom_keys
        return [bond_key(keys[i], keys[j]) for i, j in self.pairs.tolist()]

    def atom_key(self, i: int) -> tuple:
        return self._atom_keys[i]

    def bond_key(self, b: int) -> tuple:
        return self._bond_keys[b]

    def all_items(self) -> ItemSet:
        polys = [self._atom_keys[c] for p in self.polyhedra.values() for c in p.centers]
        return ItemSet(frozenset(self._atom_keys), frozenset(self._bond_keys), frozenset(polys))


@dataclass
class PartialGroup:
    """Atoms drawn the same way: one sphere split into sectors, for partial or shared sites."""
    indices: np.ndarray                 # into scene.atoms
    name: str                           # such as site_Fe60_Mn40
    fractions: tuple[float, ...]        # of the full turn, summing to 1
    colors: tuple[str, ...]
    parts: tuple[str, ...]              # element of each sector, or "vacancy"
    radius: float
    opacity: float


def _position_keys(atoms: AtomSet) -> np.ndarray:
    return np.round(atoms.frac * 1e4).astype(np.int64)


def bond_key(a: tuple, b: tuple) -> tuple:
    return (a, b) if a <= b else (b, a)


def _key_mask(atoms: AtomSet, wanted: frozenset) -> np.ndarray:
    """True for atoms whose key is in `wanted`."""
    if not wanted:
        return np.zeros(len(atoms.frac), bool)
    return np.fromiter((tuple(k) in wanted for k in _position_keys(atoms).tolist()), bool, len(atoms.frac))


def _to_keys(frac: np.ndarray) -> frozenset:
    return frozenset(map(tuple, np.round(frac * 1e4).astype(np.int64).tolist()))


def asymmetric_keys(s: Structure) -> frozenset:
    """The sites as the CIF lists them, in the cells it places them."""
    return _to_keys(s.frac[s.asym_atoms] + s.asym_shifts)


def box_keys(s: Structure, lo, hi, boundary: bool = True, tol: float = 1e-3) -> frozenset:
    """Every atom in a box given in cell units. With `boundary`, also those on its far faces."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    rng = [np.arange(int(np.floor(a)) - 1, int(np.ceil(b)) + 1) for a, b in zip(lo, hi)]
    shifts = np.stack(np.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)
    frac = (s.frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    top = hi + (tol if boundary else -tol)
    return _to_keys(frac[np.all((frac >= lo - tol) & (frac <= top), axis=1)])


def neighbour_keys(s: Structure, st: Settings, seeds: frozenset) -> frozenset:
    """Atoms the bond table joins to `seeds`, which may include seeds joined to each other."""
    if st.picture is not None:
        st = replace(st, picture=st.picture | seeds)   # seeds may lie outside the picture, in its shell
    _, full, pairs, _ = _bonded_cloud(s, st)
    if not len(pairs):
        return frozenset()
    seed = _key_mask(full, seeds)
    found = np.unique(np.concatenate([pairs[seed[pairs[:, 0]], 1], pairs[seed[pairs[:, 1]], 0]]))
    return frozenset(map(tuple, _position_keys(full)[found].tolist()))


def _reach(s: Structure, st: Settings, seeds: frozenset, limit: int) -> tuple[frozenset, bool]:
    """The atoms reachable from `seeds` through bonds, and False if the search stopped at `limit`."""
    found, frontier = seeds, seeds
    picture = st.picture if st.picture is not None else frozenset()
    while frontier:
        frontier = neighbour_keys(s, replace(st, picture=picture | found), frontier) - found
        found = found | frontier
        if len(found) > limit:
            return found, False
    return found, True


def complete_keys(s: Structure, st: Settings, seeds: frozenset, limit: int = COMPLETE_LIMIT) -> frozenset | None:
    """All atoms reachable from `seeds` through bonds, or None if that passes `limit`."""
    found, finite = _reach(s, st, seeds, limit)
    return found if finite else None


def molecules(s: Structure, st: Settings, limit: int = COMPLETE_LIMIT) -> list[np.ndarray]:
    """One copy of every molecule (or cluster, or ion) in the crystal, as fractional positions.
    Atoms of networks, chains and layers belong to no molecule, so they are left out."""
    st = replace(st, picture=frozenset())       # molecules depend on the bond table, not on what is drawn
    seen = np.zeros(len(s.frac), bool)          # atoms of the cell already met, in any cell
    found = []
    for i in range(len(s.frac)):
        if seen[i]:
            continue
        group, finite = _reach(s, st, _to_keys(s.frac[i:i + 1]), limit)
        pos = np.array(sorted(group), float) / 1e4
        d = pos[:, None, :] - s.frac[None, :, :]
        same = np.all(np.abs(d - np.round(d)) < 3e-4, axis=2)    # keys are rounded, so match with a tolerance
        seen |= same.any(axis=0)
        if finite:
            site = same.argmax(axis=1)
            found.append(s.frac[site] + np.round(pos - s.frac[site]))   # just as box_keys places them
    return found


def whole_molecule_keys(s: Structure, st: Settings, lo, hi, boundary: bool = True, tol: float = 1e-3) -> frozenset:
    """Like `box_keys`, but molecules are never cut: every molecule with an atom in the box is drawn whole,
    and so is every molecule centred in it, even with no atom inside (such as one sitting on a corner).
    Networks are still cut at the box walls."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    top = hi + (tol if boundary else -tol)
    inside = lambda p: np.all((p >= lo - tol) & (p <= top), axis=-1)   # noqa: E731
    keys = set(box_keys(s, lo, hi, boundary, tol))
    for mol in molecules(s, st):
        centre = mol.mean(axis=0)
        rng = [np.arange(int(np.floor(a - mol[:, i].max())) - 1, int(np.ceil(b - mol[:, i].min())) + 2)
               for i, (a, b) in enumerate(zip(lo, hi))]
        shifts = np.stack(np.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3)
        moved = mol[None, :, :] + shifts[:, None, :]
        keep = inside(centre + shifts) | inside(moved).any(axis=1)
        keys |= _to_keys(moved[keep].reshape(-1, 3))
    return frozenset(keys)


def polyhedron_atom_keys(s: Structure, st: Settings, centers: frozenset) -> frozenset:
    """The vertex atoms of polyhedra around `centers`. Empty for a centre that can't have one."""
    trial = replace(st, picture=(st.picture if st.picture is not None else frozenset()) | centers,
                    poly_centers=centers, edits=replace(st.edits, polyhedra=st.edits.polyhedra - centers),
                    poly_styles={el: replace(ps, whole_element=False) for el, ps in st.poly_styles.items()})
    sc = build_scene(s, trial)
    return frozenset(sc.atom_key(i) for p in sc.polyhedra.values() for i in p.ligands.tolist())


def new_atom_keys(s: Structure, first_new: int) -> frozenset:
    """Where atoms added since index `first_new` appear: the site as typed, and its symmetry copies in the cell."""
    site = int(s.asym_atoms[-1])
    copies = [i for i in range(first_new, len(s.frac)) if i != site]
    return _to_keys(s.frac[site] + s.asym_shifts[-1:]) | _to_keys(s.frac[copies])


def add_element_styles(st: Settings, s: Structure) -> None:
    """Give elements new to the structure a style and bond rules. Existing rules keep their places."""
    for el in s.elements:
        if el not in st.atom_styles:
            st.atom_styles[el] = AtomStyle(default_color(el), round(covalent_radius(el) * 0.4, 3))
    known = {frozenset((r.a, r.b)) for r in st.bond_rules}
    for rule in auto_rules(s.symbols):
        if frozenset((rule.a, rule.b)) not in known:
            st.bond_rules.append(rule)


def pair_distances(s: Structure, a: str, b: str, cutoff: float = HISTOGRAM_CUTOFF) -> tuple[np.ndarray, np.ndarray]:
    """(distances, weights) from atoms of one cell to their a-b neighbours; weights sum to pairs per cell."""
    full = build_supercell(s, (1, 1, 1), False, pad=_pad(s, [BondRule(a, b, cutoff)]))
    home = np.where(full.core & (full.symbols == a))[0]
    others = np.where(full.symbols == b)[0]
    if not len(home) or not len(others):
        return np.zeros(0), np.zeros(0)
    found = cKDTree(full.cart[home]).sparse_distance_matrix(cKDTree(full.cart[others]), cutoff, output_type="ndarray")
    keep = found["v"] >= 1e-3
    if s.has_disorder:
        keep &= ~s.disorder_conflict(full.origin[home[found["i"]]], full.origin[others[found["j"]]])
    d = found["v"][keep]
    return d, np.full(len(d), 0.5 if a == b else 1.0)   # like pairs are seen from both ends


def add_atoms(st: Settings, keys: frozenset) -> tuple[frozenset, ItemSet]:
    """The (picture, edits) that result from adding atoms: anything deleted among them comes back."""
    edits = replace(st.edits, atoms=st.edits.atoms - keys)
    return (st.picture if st.picture is not None else frozenset()) | keys, edits


def restore_bonds(edits: ItemSet, atoms: frozenset = frozenset()) -> ItemSet:
    """Hand edits without the deleted bonds that touch `atoms`, or without any if `atoms` is empty."""
    kept = frozenset(b for b in edits.bonds if b[0] not in atoms and b[1] not in atoms) if atoms else frozenset()
    return replace(edits, bonds=kept)


def element_radius(st: Settings, el: str) -> float:
    """An element's sphere radius in the current model: van der Waals when space filling, else its style's."""
    return vdw_radius(el) if st.model == "spacefill" else st.atom_styles[el].radius


def ellipsoid_scale(probability: float) -> float:
    """How many standard deviations an ellipsoid reaches to hold the centre with this probability (1.538 at 50 %)."""
    # Solves P(chi2 with 3 degrees <= c^2) = p, whose CDF in c is erf(c/sqrt2) - sqrt(2/pi) c exp(-c^2/2).
    # Bisection with math only: scipy.stats would add about a second to the app's start-up.
    p = min(max(float(probability), 0.01), 0.99)
    lo, hi = 0.0, 6.0
    for _ in range(60):
        c = (lo + hi) / 2
        if math.erf(c / math.sqrt(2)) - math.sqrt(2 / math.pi) * c * math.exp(-c * c / 2) < p:
            lo = c
        else:
            hi = c
    return (lo + hi) / 2


def is_anisotropic(u: np.ndarray) -> np.ndarray:
    """(n,) True where a (n,3,3) tensor is not a multiple of the unit tensor."""
    iso = np.trace(u, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
    return np.abs(u - iso).max(axis=(1, 2)) > 1e-6


def not_positive_definite(s: Structure) -> list[str]:
    """Labels of sites whose displacement tensor has an axis of zero or negative variance."""
    has = np.any(s.u_cart != 0, axis=(1, 2))
    bad = np.zeros(len(s.frac), bool)
    bad[has] = np.linalg.eigvalsh(s.u_cart[has]).min(axis=1) <= 0
    return sorted({s.labels[i] for i in np.where(bad)[0]})


def atom_shapes(sc: Scene, st: Settings) -> np.ndarray:
    """(M,3,3) per atom: the matrix that turns the unit sphere into the atom as drawn, around its centre.

    A ball is its radius times the unit matrix. A displacement ellipsoid is the principal axes of U, each
    scaled by the square root of its variance and by the probability; its columns are the semi-axes.
    Atoms without displacement parameters stay balls. An atom's own size scales its ball, not its ellipsoid;
    the size polyhedra ask for their corner atoms scales both. A hidden atom gets a tiny stand-in shape."""
    own = np.array([lk.scale if lk is not None else 1.0 for lk in atom_looks(sc, st)], float)
    poly = poly_atom_scales(sc, st) if st.poly_styles else np.ones(len(own))
    radii = np.array([element_radius(st, x) for x in sc.atoms.symbols], float) * own
    for g in partial_groups(sc, st):
        radii[g.indices] = g.radius
    shapes = radii[:, None, None] * np.eye(3)
    if st.model == "ellipsoid":
        u = sc.structure.u_cart[sc.atoms.origin]
        has = np.any(u != 0, axis=(1, 2))
        if has.any():
            w, v = np.linalg.eigh(u[has])
            shapes[has] = v * (ellipsoid_scale(st.probability) * np.sqrt(np.maximum(w, MIN_U)))[:, None, :]
    return shapes * np.maximum(poly, 1e-3)[:, None, None]


def atom_radii(sc: Scene, st: Settings) -> np.ndarray:
    """Drawn radius of each atom (an ellipsoid's longest semi-axis), including partial and shared sites."""
    if st.model == "wireframe":
        return np.full(len(sc.atoms.cart), WIRE_RADIUS)
    return np.linalg.norm(atom_shapes(sc, st), axis=1).max(axis=1)


def atom_visible(sc: Scene, st: Settings) -> np.ndarray:
    """An atom is visible if any element at its position is, so hiding one keeps a mixed site."""
    s = sc.structure
    table = np.array([any(st.atom_styles[e].visible for e, _ in s.composition(i)) for i in range(len(s.frac))])
    return table[sc.atoms.origin]


def atom_drawn(sc: Scene, st: Settings) -> np.ndarray:
    """Atoms whose ball is drawn: visible, and not hidden by a polyhedron (whose bonds to it may stay)."""
    shown = atom_visible(sc, st)
    return shown & (poly_atom_scales(sc, st) > 0) if st.poly_styles else shown


def partial_groups(sc: Scene, st: Settings) -> list[PartialGroup]:
    s, origin = sc.structure, sc.atoms.origin
    found: dict[tuple, list] = {}
    for o in np.unique(origin[s.partial[origin]]):
        comp = s.composition(int(o))
        total = sum(occ for _, occ in comp)
        scale = 1 / total if total >= FULL_OCCUPANCY else 1.0   # a rounded or overfull site fills the sphere
        shown = [(e, occ * scale) for e, occ in comp if st.atom_styles[e].visible]
        filled = sum(f for _, f in shown)
        if not shown or filled <= 0:
            continue
        radius = sum(element_radius(st, e) * f for e, f in shown) / filled
        if st.partial_transparent:
            fractions = [f / filled for _, f in shown]
            colors, parts, opacity = [st.atom_styles[e].color for e, _ in shown], [e for e, _ in shown], filled
        else:
            fractions = [f for _, f in shown]
            colors, parts, opacity = [st.atom_styles[e].color for e, _ in shown], [e for e, _ in shown], 1.0
            if filled < FULL_OCCUPANCY:
                fractions.append(1 - filled)
                colors.append(VACANCY_COLOR)
                parts.append("vacancy")
        key = (tuple(round(f, 4) for f in fractions), tuple(colors), tuple(parts), round(radius, 4), round(opacity, 4))
        found.setdefault(key, []).append(np.where(origin == o)[0])
    return [PartialGroup(np.concatenate(ids), "site_" + "_".join(f"{p}{round(f * 100)}" for p, f in zip(k[2], k[0])),
                         k[0], k[1], k[2], k[3], k[4]) for k, ids in found.items()]


def bonds_left_unmade(s_old: Structure, st_old: Settings, s_new: Structure, st_new: Settings) -> frozenset:
    """Auto-connect off: the unmade bonds once the picture goes from the old state to the new one.

    Every bond the new picture would draw that the old one did not is left unmade, so atoms come in
    unbonded and the bonds already drawn stay. Hand-inserted bonds are never unmade.
    """
    before = build_scene(s_old, st_old).all_items().bonds
    after = build_scene(s_new, st_new).all_items().bonds
    return st_new.unmade | (after - before - st_new.inserted)


def _off_atoms(bonds: frozenset, atoms: frozenset) -> frozenset:
    """The bonds that touch none of `atoms`."""
    return frozenset(b for b in bonds if b[0] not in atoms and b[1] not in atoms)


def bonds_made_for(st: Settings, picture: frozenset | None, edits: ItemSet) -> frozenset:
    """Auto-connect on: the unmade bonds without those of atoms that come in now, so they get their bonds."""
    old = st.picture if st.picture is not None else frozenset()
    added = ((picture or frozenset()) - old) | (st.edits.atoms - edits.atoms)
    return _off_atoms(st.unmade, added) if added else st.unmade


def bonds_made_by_rules(s: Structure, st: Settings, changed: set[frozenset]) -> frozenset:
    """Auto-connect on: the unmade bonds without those of the element pairs in `changed` (a pair switched on
    or its range changed in the table), so such a pair draws all its bonds, even ones left unmade before."""
    if not st.unmade or not changed:
        return st.unmade
    _, full, pairs, rid = _bonded_cloud(s, st)
    keys = list(map(tuple, _position_keys(full).tolist()))
    rules = st.bond_rules
    mine = {bond_key(keys[i], keys[j]) for (i, j), r in zip(pairs.tolist(), rid.tolist())
            if frozenset((rules[r].a, rules[r].b)) in changed}
    return st.unmade - mine


def connect_atoms(st: Settings, atoms: frozenset = frozenset()) -> tuple[ItemSet, frozenset]:
    """(edits, unmade) once `atoms`, or every atom if it is empty, get all the bonds the table gives them:
    their deleted bonds and the bonds left unmade by Auto-connect come back."""
    return restore_bonds(st.edits, atoms), (_off_atoms(st.unmade, atoms) if atoms else frozenset())


def _bonded_cloud(s: Structure, st: Settings) -> tuple[Structure, AtomSet, np.ndarray, np.ndarray]:
    """Atoms in and around the picture with every bond the table allows, before any hand edits."""
    if st.major_only and s.has_disorder:
        s = s.select(s.major_mask())
    rules = st.bond_rules
    if st.picture is None:
        full = build_supercell(s, st.grid, st.boundary, pad=_pad(s, rules))
    else:
        start, grid = _picture_range(st.picture)
        full = build_supercell(s, grid, st.boundary, pad=_pad(s, rules), start=start)
    pairs, rid = find_bonds(full, rules)
    if s.has_disorder and len(pairs):              # alternatives never exist together, so never bond
        keep = ~s.disorder_conflict(full.origin[pairs[:, 0]], full.origin[pairs[:, 1]])
        pairs, rid = pairs[keep], rid[keep]
    if s.has_shared_sites:
        full, pairs, rid = _merge_shared_sites(s, full, pairs, rid)
    if st.picture is not None:
        full = replace(full, core=_key_mask(full, st.picture))
    return s, full, pairs, rid


def build_scene(s: Structure, st: Settings) -> Scene:
    s, full, pairs, rid = _bonded_cloud(s, st)
    deleted = _key_mask(full, st.edits.atoms)
    if len(pairs):
        keep = ~(deleted[pairs[:, 0]] | deleted[pairs[:, 1]])
        pairs, rid = pairs[keep], rid[keep]
    core = full.core & ~deleted
    full = replace(full, core=core)
    touch = core[pairs[:, 0]] | core[pairs[:, 1]] if len(pairs) else np.zeros(0, bool)
    pairs, rid = pairs[touch], rid[touch]          # bonds must touch the displayed box

    # Polyhedra use every bond the table allows, so deleting drawn bonds leaves them standing.
    no_poly = _key_mask(full, st.edits.polyhedra)
    keys = (list(map(tuple, _position_keys(full).tolist())) if st.poly_looks or st.edits.bonds or st.unmade
            else None)
    own_tol = ({i: st.poly_looks[k].face_tolerance for i, k in enumerate(keys) if k in st.poly_looks}
               if st.poly_looks else None)
    polys = _rule_polyhedra(s, full, pairs, st, ~no_poly, own_tol)

    # Bonds left unmade go before atoms are chosen: an atom that came in unbonded brings no neighbours with it.
    if st.unmade and len(pairs):
        keep = np.fromiter((bond_key(keys[i], keys[j]) not in st.unmade for i, j in pairs.tolist()),
                           bool, len(pairs))
        pairs, rid = pairs[keep], rid[keep]

    # Atoms are chosen before hand-deleted bonds go, so deleting a bond never takes an atom with it.
    show = core.copy()
    if st.complete and len(pairs):
        show[pairs[:, 0]] = True
        show[pairs[:, 1]] = True
    for p in polys.values():
        show[p.ligands] = True
    keep = show[pairs[:, 0]] & show[pairs[:, 1]] if len(pairs) else np.zeros(0, bool)
    pairs, rid = pairs[keep], rid[keep]
    pairs, rid = _drop_center_bonds(polys, pairs, rid, st, keys)

    if st.edits.bonds and len(pairs):
        keep = np.fromiter((bond_key(keys[i], keys[j]) not in st.edits.bonds for i, j in pairs.tolist()),
                           bool, len(pairs))
        pairs, rid = pairs[keep], rid[keep]
    if st.inserted:
        pairs, rid = _insert_bonds(full, show, pairs, rid, st)

    remap = -np.ones(len(show), int)
    remap[show] = np.arange(show.sum())
    for p in polys.values():
        p.centers = remap[p.centers].tolist()
        p.ligands = remap[p.ligands]
        p.point_atom = remap[p.point_atom]
    return Scene(s, subset(full, show), remap[pairs], rid, polys)


def _drop_center_bonds(polys: dict[str, Polyhedra], pairs: np.ndarray, rid: np.ndarray, st: Settings,
                       keys: list | None) -> tuple[np.ndarray, np.ndarray]:
    """Leave out the bonds from a centre to its corners, for polyhedra that hide them. Bonds between corners,
    and from the centre or a corner to atoms outside, stay."""
    gone = set()
    for rule, p in polys.items():
        for n, c in enumerate(p.centers):
            ps = (st.poly_looks.get(keys[c]) if keys is not None else None) or st.poly_styles[rule]
            if ps.hide_bonds:
                gone.update((c, int(lig)) for lig in p.point_atom[p.point_center == n])
    if not gone or not len(pairs):
        return pairs, rid
    keep = np.fromiter(((i, j) not in gone and (j, i) not in gone for i, j in pairs.tolist()), bool, len(pairs))
    return pairs[keep], rid[keep]


def _insert_bonds(full: AtomSet, show: np.ndarray, pairs: np.ndarray, rid: np.ndarray,
                  st: Settings) -> tuple[np.ndarray, np.ndarray]:
    """Add hand-made bonds between atoms on show. Each takes its style from its element pair's rule."""
    keys = list(map(tuple, _position_keys(full).tolist()))
    index = {keys[i]: i for i in np.where(show)[0].tolist()}
    present = {bond_key(keys[i], keys[j]) for i, j in pairs.tolist()}
    rules = {frozenset((r.a, r.b)): n for n, r in enumerate(st.bond_rules)}
    new_pairs, new_rid = [], []
    for key in st.inserted - present:
        i, j = index.get(key[0]), index.get(key[1])
        rule = rules.get(frozenset((str(full.symbols[i]), str(full.symbols[j])))) if i is not None and j is not None else None
        if rule is not None:
            new_pairs.append((i, j))
            new_rid.append(rule)
    if not new_pairs:
        return pairs, rid
    return np.vstack([pairs, new_pairs]), np.concatenate([rid, new_rid]).astype(int)


def _merge_shared_sites(s: Structure, full: AtomSet, pairs: np.ndarray,
                        rid: np.ndarray) -> tuple[AtomSet, np.ndarray, np.ndarray]:
    """One atom per shared position, and one bond per pair of positions.

    Each position's bond is the one between its most occupied elements, so its rule and two-tone
    colours follow the majority. A rule for a minority element still draws a bond if it alone matches.
    """
    atoms = np.arange(len(full.origin))
    rep = atoms - full.origin + s.sites[full.origin]   # build_supercell repeats the cell in order
    if len(pairs):
        weight = s.occupancies[full.origin[pairs]].prod(axis=1)
        order = np.argsort(-weight, kind="stable")
        merged, rid = rep[pairs[order]], rid[order]
        apart = merged[:, 0] != merged[:, 1]
        merged, rid = merged[apart], rid[apart]
        _, first = np.unique(np.sort(merged, axis=1), axis=0, return_index=True)
        first.sort()
        pairs, rid = merged[first], rid[first]
    keep = rep == atoms
    remap = -np.ones(len(atoms), int)
    remap[keep] = np.arange(keep.sum())
    return subset(full, keep), remap[pairs], rid


def _poly_centers(s: Structure, full: AtomSet, rule: str, st: Settings) -> np.ndarray:
    """Atoms the rule may build a polyhedron on: a shared site goes to its most occupied element with a rule.
    A rule switched off builds none, except an all-neighbours one on the atoms chosen by hand (Ctrl+P)."""
    elements = {rule_element(st, r) for r in st.poly_styles}
    primary = [next((e for e, _ in s.composition(i) if e in elements), None) for i in range(len(s.frac))]
    el, ps = rule_element(st, rule), st.poly_styles[rule]
    mask = np.array([e == el for e in primary], bool)[full.origin]
    if ps.whole_element:
        return mask
    return mask & _key_mask(full, st.poly_centers) if not ps.ligands else np.zeros(len(mask), bool)


def _rule_polyhedra(s: Structure, full: AtomSet, pairs: np.ndarray, st: Settings, allowed: np.ndarray,
                    own_tol: dict[int, float] | None) -> dict[str, Polyhedra]:
    """Each rule's polyhedra, by rule key. A centre atom gets one polyhedron only: when several rules for its
    element fit it, the one giving the most corners wins, then the one with the fewest corner elements (the
    most specific; all neighbours counts as the least), then the first. So in one crystal "Cu – I" draws
    the CuI4 tetrahedra and "Cu – I, O" the CuI4O2 octahedra."""
    def build(rule: str, centers: np.ndarray) -> Polyhedra:
        ps = st.poly_styles[rule]
        return build_polyhedra(full, pairs, rule_element(st, rule), ps.ligands, centers=centers,
                               tolerance=ps.face_tolerance, tolerances=own_tol)

    masks = {rule: _poly_centers(s, full, rule, st) & allowed for rule in st.poly_styles}
    polys = {rule: build(rule, m) for rule, m in masks.items()}
    by_element: dict[str, list[str]] = {}
    for rule in st.poly_styles:
        by_element.setdefault(rule_element(st, rule), []).append(rule)
    for rules in by_element.values():
        if len(rules) < 2:
            continue
        best: dict[int, tuple] = {}         # centre atom -> (rank, rule); the smallest rank wins
        for order, rule in enumerate(rules):
            p, ps = polys[rule], st.poly_styles[rule]
            corners = np.bincount(p.point_center, minlength=len(p.centers)).tolist() if p.centers else []
            breadth = len(ps.ligands) if ps.ligands else len(s.elements) + 1
            for c, k in zip(p.centers, corners):
                rank = (-k, breadth, order)
                if c not in best or rank < best[c][0]:
                    best[c] = (rank, rule)
        for rule in rules:
            mine = [c for c, (_, r) in best.items() if r == rule]
            if len(mine) < len(polys[rule].centers):
                keep = np.zeros(len(full.cart), bool)
                keep[mine] = True
                polys[rule] = build(rule, masks[rule] & keep)
    return polys


def environments(s: Structure, st: Settings, el: str) -> list[tuple[dict[str, int], int]]:
    """The neighbourhoods of `el` atoms in one unit cell, by the bonds the table allows: (neighbour element ->
    how many, how many sites have it), the most common first. Neighbours of the same element are left out,
    as polyhedra leave them out unless chosen as corners."""
    return all_environments(s, st).get(el, [])


def all_environments(s: Structure, st: Settings) -> dict[str, list[tuple[dict[str, int], int]]]:
    """environments() of every element at once, from one neighbour search."""
    cell = replace(st, picture=None, grid=(1, 1, 1), boundary=False)
    s, full, pairs, _ = _bonded_cloud(s, cell)
    sym = full.symbols
    counts: dict[int, dict[str, int]] = {c: {} for c in np.where(full.core)[0].tolist()}
    for i, j in pairs.tolist():
        for c, n in ((i, j), (j, i)):
            if full.core[c] and sym[n] != sym[c]:
                env = counts[c]
                env[str(sym[n])] = env.get(str(sym[n]), 0) + 1
    found: dict[str, dict[tuple, int]] = {}
    for c, env in counts.items():
        key = tuple(sorted(env.items()))
        per = found.setdefault(str(sym[c]), {})
        per[key] = per.get(key, 0) + 1
    return {el: [(dict(k), n) for k, n in sorted(f.items(), key=lambda kv: (-kv[1], kv[0]))]
            for el, f in found.items()}


def _picture_range(picture: frozenset) -> tuple[np.ndarray, np.ndarray]:
    """First cell and number of cells that hold the picture's atoms."""
    if not picture:
        return np.zeros(3, int), np.ones(3, int)
    cells = np.floor(np.array(list(picture)) / 1e4 + 1e-6).astype(int)
    lo, hi = cells.min(axis=0), cells.max(axis=0)
    return lo, hi - lo + 1


def _pad(s: Structure, rules: list[BondRule]) -> int:
    longest = max([r.max_len for r in rules if r.enabled] + [3.0])
    vol = abs(np.linalg.det(s.lattice))
    heights = vol / np.linalg.norm(np.cross(s.lattice[[1, 2, 0]], s.lattice[[2, 0, 1]]), axis=1)
    return max(1, int(np.ceil(longest / heights.min())))
