# SPDX-License-Identifier: MIT
"""Saving a picture to a file and opening it again: the CIF, the atoms added by hand, the built picture with
all its looks (Settings), the style and the camera, in one JSON file (.pchr), laid out to be read in a text
editor (the CIF as a list of its lines, one under the other).

Settings holds dataclasses, tuples, frozensets and dicts keyed by tuples, which JSON cannot hold as they are,
so each is written with a small tag ({"__t__": [...]} for a tuple, and so on) and read back as the same type.
Only the classes in `_CLASSES` can be made from a file, so a file cannot make the program build anything else."""
from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np

from ..core.bonds import BondRule
from ..core.structure import Structure, load_cif_text
from .model import AtomLook, AtomStyle, AxesStyle, CellStyle, ItemSet, LegendStyle, PolyStyle, Settings
from .styles import Material

FORMAT = "panchromium-picture"
VERSION = 2       # 2: the file is laid out over many lines and the CIF is a list of its lines
SUFFIX = ".pchr"
_CLASSES = {c.__name__: c for c in (Settings, AtomStyle, AtomLook, PolyStyle, CellStyle, AxesStyle, LegendStyle,
                                    ItemSet, BondRule, Material)}


def encode(obj):
    """A value of Settings as plain JSON data, tagged so that `decode` gives back the same types."""
    if is_dataclass(obj) and not isinstance(obj, type):
        name = type(obj).__name__
        if name not in _CLASSES:
            raise TypeError(f"cannot save a {name}")
        return {"__dc__": name, **{f.name: encode(getattr(obj, f.name)) for f in fields(obj) if f.init}}
    if isinstance(obj, (bool, str)) or obj is None:
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return {"__t__": [encode(v) for v in obj.tolist()]}
    if isinstance(obj, tuple):
        return {"__t__": [encode(v) for v in obj]}
    if isinstance(obj, frozenset):
        return {"__fs__": [encode(v) for v in obj]}
    if isinstance(obj, set):
        return {"__s__": [encode(v) for v in obj]}
    if isinstance(obj, list):
        return [encode(v) for v in obj]
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            return {"__d__": {k: encode(v) for k, v in obj.items()}}
        return {"__dk__": [[encode(k), encode(v)] for k, v in obj.items()]}
    raise TypeError(f"cannot save a {type(obj).__name__}")


def decode(data):
    """The value `encode` wrote. A field the file does not have keeps its default; one it has that the
    program no longer knows is left out."""
    if isinstance(data, list):
        return [decode(v) for v in data]
    if not isinstance(data, dict):
        return data
    if "__dc__" in data:
        cls = _CLASSES.get(data["__dc__"])
        if cls is None:
            raise ValueError(f"unknown kind of value: {data['__dc__']}")
        known = {f.name for f in fields(cls) if f.init}
        return cls(**{k: decode(v) for k, v in data.items() if k in known})
    if "__t__" in data:
        return tuple(decode(v) for v in data["__t__"])
    if "__fs__" in data:
        return frozenset(decode(v) for v in data["__fs__"])
    if "__s__" in data:
        return {decode(v) for v in data["__s__"]}
    if "__d__" in data:
        return {k: decode(v) for k, v in data["__d__"].items()}
    if "__dk__" in data:
        return {decode(k): decode(v) for k, v in data["__dk__"]}
    return {k: decode(v) for k, v in data.items()}


def added_atoms(s: Structure, base_count: int, base_sites: int) -> dict:
    """The atoms placed by hand (Add atom…), which come after the CIF's own in every array."""
    return {"frac": s.frac[base_count:].tolist(), "symbols": s.symbols[base_count:],
            "labels": s.labels[base_count:], "asym_atoms": s.asym_atoms[base_sites:].tolist(),
            "asym_shifts": s.asym_shifts[base_sites:].tolist()}


def with_added_atoms(base: Structure, added: dict) -> Structure:
    """The CIF's structure with the atoms placed by hand put back, as Structure.with_atom made them."""
    n = len(added.get("frac", []))
    if not n:
        return base
    frac = np.asarray(added["frac"], float).reshape(n, 3)
    shifts = np.asarray(added["asym_shifts"], int).reshape(-1, 3)
    return Structure(
        base.name, base.lattice, np.vstack([base.frac, frac]), base.symbols + list(added["symbols"]),
        base.labels + list(added["labels"]), np.concatenate([base.occupancies, np.ones(n)]), base.spacegroup,
        np.concatenate([base.disorder_groups, np.zeros(n, int)]),
        np.concatenate([base.disorder_assemblies, np.full(n, "", dtype=object)]),
        np.concatenate([base.asym_atoms, np.asarray(added["asym_atoms"], int)]),
        np.vstack([base.asym_shifts, shifts]), base.ops,
        np.concatenate([base.added, np.ones(n, bool)]), np.concatenate([base.u_cart, np.zeros((n, 3, 3))]))


def save_picture(path: str | Path, cif_text: str, cif_name: str, structure: Structure, st: Settings,
                 look: dict | None = None, view: dict | None = None) -> None:
    """Write the picture to `path`. `look` is the style as the window saves it and `view` the camera."""
    base = load_cif_text(cif_text)
    data = {"format": FORMAT, "version": VERSION, "cif_name": cif_name, "cif": cif_text.splitlines(),
            "added": added_atoms(structure, len(base.frac), len(base.asym_atoms)),
            "settings": encode(st), "look": look, "view": view}
    Path(path).write_text(readable_json(data) + "\n", encoding="utf-8")


def readable_json(value, indent: str = "", width: int = 100) -> str:
    """JSON laid out to be read in a text editor: each entry on its own line and indented, but a short list
    or table of plain values (a colour, a position) kept on one line. The CIF is a list of its lines, so it
    reads as the CIF does, one line under the other."""
    one = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, (dict, list)) or not value or (len(indent) + len(one) <= width and _flat(value)):
        return one
    inner = indent + "  "
    if isinstance(value, dict):
        rows = [f"{inner}{json.dumps(k, ensure_ascii=False)}: {readable_json(v, inner, width)}" for k, v in value.items()]
        return "{\n" + ",\n".join(rows) + "\n" + indent + "}"
    rows = [inner + readable_json(v, inner, width) for v in value]
    return "[\n" + ",\n".join(rows) + "\n" + indent + "]"


def _flat(value) -> bool:
    """A list or table holding plain values only, or such lists (a 3 × 3 matrix)."""
    items = value.values() if isinstance(value, dict) else value
    return all(not isinstance(v, (dict, list)) or (isinstance(v, list) and
                                                   all(not isinstance(w, (dict, list)) for w in v)) for v in items)


def load_picture(path: str | Path) -> dict:
    """Read a picture file: {"structure", "settings", "cif", "cif_name", "look", "view"}.
    Raises ValueError when the file is not a Panchromium picture."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError("this is not a Panchromium picture file") from e
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("this is not a Panchromium picture file")
    if int(data.get("version", 0)) > VERSION:
        raise ValueError("this file was saved by a newer Panchromium; update the program to open it")
    st = decode(data["settings"])
    if not isinstance(st, Settings):
        raise ValueError("the file's picture settings are damaged")
    cif = data["cif"]
    if isinstance(cif, list):                     # version 2 keeps the CIF as its lines; version 1 as one text
        cif = "\n".join(cif) + "\n"
    structure = with_added_atoms(load_cif_text(cif), data.get("added") or {})
    return {"structure": structure, "settings": st, "cif": cif, "cif_name": data.get("cif_name", ""),
            "look": data.get("look"), "view": data.get("view")}
