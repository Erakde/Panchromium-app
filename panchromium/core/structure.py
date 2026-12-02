# SPDX-License-Identifier: MIT
"""Crystal structure model and CIF loading (gemmi)."""
from __future__ import annotations

from dataclasses import dataclass, field

import gemmi
import numpy as np
from scipy.spatial import cKDTree

FULL_OCCUPANCY = 0.99  # a site this full counts as full: CIFs often round, as in 0.33 + 0.33 + 0.33


@dataclass
class Structure:
    """Asymmetric-unit-expanded unit cell: all atoms of ONE cell, fractional coords in [0,1)."""
    name: str
    lattice: np.ndarray        # (3,3) rows = a,b,c in Å
    frac: np.ndarray           # (N,3)
    symbols: list[str]
    labels: list[str]
    occupancies: np.ndarray    # (N,)
    spacegroup: str = "P1"
    disorder_groups: np.ndarray | None = None      # (N,) ints, 0 = not disordered
    disorder_assemblies: np.ndarray | None = None  # (N,) strs, groups only exclude within an assembly
    asym_atoms: np.ndarray | None = None                   # (S,) the atom that is each CIF site as written
    asym_shifts: np.ndarray | None = None                  # (S,3) cell of that atom, as the CIF places it
    ops: object = None                                     # space-group operations, for new atoms
    added: np.ndarray | None = None                        # (N,) bool: placed by hand, not from the CIF
    u_cart: np.ndarray | None = None                       # (N,3,3) displacement tensor U in Å², Cartesian; 0: none
    sites: np.ndarray = field(init=False, repr=False)      # (N,) atom that represents this atom's position
    partial: np.ndarray = field(init=False, repr=False)    # (N,) bool: position shared or not fully occupied

    def __post_init__(self):
        n = len(self.frac)
        if self.disorder_groups is None:
            self.disorder_groups = np.zeros(n, int)
        if self.disorder_assemblies is None:
            self.disorder_assemblies = np.full(n, "", dtype=object)
        if self.asym_atoms is None:
            self.asym_atoms = np.arange(n)
            self.asym_shifts = np.zeros((n, 3), int)
        if self.added is None:
            self.added = np.zeros(n, bool)
        if self.u_cart is None:
            self.u_cart = np.zeros((n, 3, 3))
        self.sites = _shared_sites(self.frac, self.occupancies, self.symbols)
        self.partial = np.zeros(n, bool)
        self._compositions: dict[int, tuple[tuple[str, float], ...]] = {}
        for rep in np.unique(self.sites):
            comp = self._build_composition(np.where(self.sites == rep)[0])
            self._compositions[int(rep)] = comp
            if len(comp) > 1 or comp[0][1] < FULL_OCCUPANCY:
                self.partial[self.sites == rep] = True

    def _build_composition(self, members: np.ndarray) -> tuple[tuple[str, float], ...]:
        totals: dict[str, float] = {}
        for i in members:
            totals[self.symbols[i]] = totals.get(self.symbols[i], 0.0) + float(self.occupancies[i])
        return tuple(sorted(totals.items(), key=lambda kv: -kv[1]))  # stable: a tie keeps CIF order

    def composition(self, atom: int) -> tuple[tuple[str, float], ...]:
        """(element, occupancy) pairs at this atom's position, largest occupancy first."""
        return self._compositions[int(self.sites[atom])]

    @property
    def has_shared_sites(self) -> bool:
        return len(np.unique(self.sites)) < len(self.sites)

    @property
    def has_partial(self) -> bool:
        return bool(self.partial.any())

    @property
    def has_adps(self) -> bool:
        """True if any atom has displacement parameters, isotropic or anisotropic."""
        return bool(np.any(self.u_cart != 0))

    @property
    def has_disorder(self) -> bool:
        return bool(np.any(self.disorder_groups != 0))

    def disorder_conflict(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """True where two atoms are alternatives: both tagged, same assembly, different groups."""
        gi, gj = self.disorder_groups[i], self.disorder_groups[j]
        same_assembly = self.disorder_assemblies[i] == self.disorder_assemblies[j]
        return (gi != 0) & (gj != 0) & (gi != gj) & same_assembly

    def major_mask(self) -> np.ndarray:
        """Atoms left after hiding all but the most occupied disorder group of each assembly."""
        keep = np.ones(len(self.frac), bool)
        tagged = self.disorder_groups != 0
        for assembly in set(self.disorder_assemblies[tagged].tolist()):
            members = tagged & (self.disorder_assemblies == assembly)
            groups = np.unique(self.disorder_groups[members])
            means = [self.occupancies[members & (self.disorder_groups == g)].mean() for g in groups]
            keep[members & (self.disorder_groups != groups[int(np.argmax(means))])] = False
        return keep

    def select(self, mask: np.ndarray) -> "Structure":
        return Structure(self.name, self.lattice, self.frac[mask],
                         [x for x, m in zip(self.symbols, mask) if m],
                         [x for x, m in zip(self.labels, mask) if m],
                         self.occupancies[mask], self.spacegroup,
                         self.disorder_groups[mask], self.disorder_assemblies[mask],
                         ops=self.ops, added=self.added[mask], u_cart=self.u_cart[mask])

    def with_atom(self, element: str, position, use_symmetry: bool = True, tol: float = 1e-3) -> "Structure":
        """A copy of this structure with a new fully occupied site. The file on disk never changes."""
        name = element.strip().capitalize()
        if gemmi.Element(name).atomic_number == 0:
            raise ValueError(f"'{element}' is not an element")
        base = np.asarray(position, float)
        ops = self.ops if use_symmetry and self.ops is not None else gemmi.GroupOps([gemmi.Op()])
        seen = _orbit(base, ops, tol)
        if any(_close(p, q, tol) for p in seen for q in self.frac):
            raise ValueError("There is already an atom at that position")
        shift = np.floor(base + 1e-8)
        n, k = len(self.frac), 1 + sum(self.labels[i].startswith(name) for i in np.where(self.added)[0])
        return Structure(
            self.name, self.lattice, np.vstack([self.frac, seen]), self.symbols + [name] * len(seen),
            self.labels + [f"{name}{k}*"] * len(seen),
            np.concatenate([self.occupancies, np.ones(len(seen))]), self.spacegroup,
            np.concatenate([self.disorder_groups, np.zeros(len(seen), int)]),
            np.concatenate([self.disorder_assemblies, np.full(len(seen), "", dtype=object)]),
            np.append(self.asym_atoms, n + next((i for i, q in enumerate(seen) if _close(base - shift, q, tol)), 0)),
            np.vstack([self.asym_shifts, shift.astype(int)]),
            self.ops, np.concatenate([self.added, np.ones(len(seen), bool)]),
            np.concatenate([self.u_cart, np.zeros((len(seen), 3, 3))]),
        )

    @property
    def cell_params(self) -> tuple[float, ...]:
        a, b, c = np.linalg.norm(self.lattice, axis=1)
        al = np.degrees(np.arccos(np.dot(self.lattice[1], self.lattice[2]) / (b * c)))
        be = np.degrees(np.arccos(np.dot(self.lattice[0], self.lattice[2]) / (a * c)))
        ga = np.degrees(np.arccos(np.dot(self.lattice[0], self.lattice[1]) / (a * b)))
        return a, b, c, al, be, ga

    @property
    def elements(self) -> list[str]:
        return sorted(set(self.symbols))


def _lattice_from_params(a, b, c, al, be, ga) -> np.ndarray:
    al, be, ga = np.radians([al, be, ga])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0], [cx, cy, cz]])


def load_cif(path: str, tol: float = 1e-3) -> Structure:
    """Read a CIF and expand the asymmetric unit by the space-group operations."""
    return _from_document(gemmi.cif.read(str(path)), tol)


def load_cif_text(text: str, tol: float = 1e-3) -> Structure:
    """The same as load_cif, from the file's text (as kept in a saved picture)."""
    return _from_document(gemmi.cif.read_string(text), tol)


def _from_document(doc: gemmi.cif.Document, tol: float) -> Structure:
    block = _first_block_with_atoms(doc)
    small = gemmi.make_small_structure_from_block(block)
    lattice = _lattice_from_params(*small.cell.parameters)
    ops = small.spacegroup.operations() if small.spacegroup else gemmi.GroupOps([gemmi.Op()])  # no symmetry given: P1

    assemblies = _disorder_assemblies(block)
    frac, symbols, labels, occ, groups, assembly, asym_atoms, asym_shifts = [], [], [], [], [], [], [], []
    u_cart = []
    for site in small.sites:
        base = np.array([site.fract.x, site.fract.y, site.fract.z])
        found = _orbit_ops(base, ops, tol)
        seen = [p for p, _ in found]
        u = _site_u(site, lattice)
        u_cart += [_rotate_u(u, op, lattice) for _, op in found]
        shift = np.floor(base + 1e-8)      # a CIF may place a site outside the cell to keep a molecule whole
        asym_atoms.append(len(frac) + next((k for k, q in enumerate(seen) if _close(base - shift, q, tol)), 0))
        asym_shifts.append(shift.astype(int))
        for p in seen:
            frac.append(p)
            symbols.append(site.element.name)
            labels.append(site.label)
            occ.append(site.occ)
            groups.append(site.disorder_group)
            assembly.append(assemblies.get(site.label, ""))
    if not frac:
        raise ValueError("no atom sites found in CIF")
    return Structure(
        name=small.name or block.name,
        lattice=lattice,
        frac=np.array(frac),
        symbols=symbols,
        labels=labels,
        occupancies=np.array(occ),
        spacegroup=small.spacegroup.hm if small.spacegroup else "P1",
        disorder_groups=np.array(groups, int),
        disorder_assemblies=np.array(assembly, dtype=object),
        asym_atoms=np.array(asym_atoms, int),
        asym_shifts=np.array(asym_shifts, int),
        ops=ops,
        u_cart=np.array(u_cart),
    )


def _orbit(base: np.ndarray, ops, tol: float) -> list[np.ndarray]:
    """The distinct positions in the cell that the operations make from one site."""
    return [p for p, _ in _orbit_ops(base, ops, tol)]


def _orbit_ops(base: np.ndarray, ops, tol: float) -> list[tuple[np.ndarray, object]]:
    """The distinct positions, each with the first operation that makes it."""
    seen: list[tuple[np.ndarray, object]] = []
    for op in ops:
        p = np.array(op.apply_to_xyz(list(base)))
        p -= np.floor(p + 1e-8)
        if not any(_close(p, q, tol) for q, _ in seen):
            seen.append((p, op))
    return seen


def u_cif_to_cart(u: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """CIF's U11..U23, given along the reciprocal axes, as a Cartesian tensor: A N U N Aᵀ."""
    a = lattice.T                                            # columns: a, b, c
    n = np.diag(np.linalg.norm(np.linalg.inv(lattice), axis=0))   # |a*|, |b*|, |c*|
    return a @ n @ u @ n @ a.T


def _site_u(site, lattice: np.ndarray) -> np.ndarray:
    """A CIF site's Cartesian U: anisotropic if given, else Uiso times the unit tensor, else zero."""
    if site.aniso.nonzero():
        m = site.aniso
        u = np.array([[m.u11, m.u12, m.u13], [m.u12, m.u22, m.u23], [m.u13, m.u23, m.u33]])
        return u_cif_to_cart(u, lattice)
    return np.eye(3) * max(site.u_iso, 0.0)


def _rotate_u(u: np.ndarray, op, lattice: np.ndarray) -> np.ndarray:
    """U of the atom a symmetry operation makes: turned by the operation's rotation, in Cartesian axes."""
    r = lattice.T @ (np.array(op.rot, float) / op.DEN) @ np.linalg.inv(lattice.T)
    return r @ u @ r.T


def _shared_sites(frac: np.ndarray, occ: np.ndarray, symbols: list[str], tol: float = 1e-3) -> np.ndarray:
    """For each atom, the index of the atom representing its position: one of the most occupied element.

    Only atoms below full occupancy can share, so fully occupied structures are left untouched.
    """
    sites = np.arange(len(frac))
    partial = np.where(occ < 1 - 1e-6)[0]
    if len(partial) < 2:
        return sites
    for a, b in sorted(cKDTree(frac[partial]).query_pairs(tol, p=np.inf)):
        sites[sites == sites[partial[b]]] = sites[partial[a]]
    for label in np.unique(sites):
        members = np.where(sites == label)[0]
        totals: dict[str, float] = {}
        for i in members:
            totals[symbols[i]] = totals.get(symbols[i], 0.0) + float(occ[i])
        major = max(totals, key=totals.get)                # max: a tie keeps CIF order
        sites[members] = next(i for i in members if symbols[i] == major)
    return sites


def _disorder_assemblies(block: gemmi.cif.Block) -> dict[str, str]:
    """gemmi reports the disorder group of a site but not its assembly, so read that column here."""
    out = {}
    for row in block.find("_atom_site_", ["label", "?disorder_assembly"]):
        if row.has(1):
            out[row.str(0)] = row.str(1)
    return out


def _first_block_with_atoms(doc: gemmi.cif.Document) -> gemmi.cif.Block:
    """A CIF can hold several data blocks, such as a global block before the structure."""
    for block in doc:
        if block.find_values("_atom_site_fract_x"):
            return block
    raise ValueError("no atom sites found in CIF")


def _close(p: np.ndarray, q: np.ndarray, tol: float) -> bool:
    d = p - q
    d -= np.round(d)
    return bool(np.all(np.abs(d) < tol))
