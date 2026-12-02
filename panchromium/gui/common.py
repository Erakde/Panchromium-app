# SPDX-License-Identifier: MIT
"""Names shared by the main window and its parts: tab names, labels, tips and a few helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.directions import MAX_DISTANCE, MIN_DISTANCE
from ..view.styles import MATERIAL_PARAMS

ICON = Path(__file__).resolve().parents[1] / "assets" / "panchromium.ico"

CUSTOM_BG = "Custom colour"   # the background in a colour of the user's own (MainWindow._bg_color)

# a background over the style's own, as (bottom, top) of a gradient; None: the style's own, or for CUSTOM_BG the
# user's colour. Read them through MainWindow._bg_colors(), which knows the custom one.
BACKGROUNDS = {"From style": None, "Midnight": ("#0e1116", "#1b2433"), "Studio light": ("#e9edf3", "#ffffff"),
               "White": ("#ffffff", "#ffffff"), CUSTOM_BG: None}

DEFAULT_BG_COLOR = "#2b3440"

# suggested background colours (the colour popup shows them by name)
BG_COLORS = [("Slate (default)", DEFAULT_BG_COLOR), ("Black", "#000000"), ("Charcoal", "#1c1c1e"),
             ("Navy", "#14213d"), ("Mid grey", "#808080"), ("Light grey", "#d9d9d9"), ("Warm white", "#f4efe6"),
             ("Paper", "#d8d4cc"), ("Pale blue", "#dce8f5"), ("Sage", "#9fae98")]

# named by what each answers. Scene: what is drawn and from where (model, direction, cell, axes, legend).
# Style: how it looks in this view. Blender: what only the Blender render uses.
TABS = ("Structure", "Atoms", "Bonds", "Polyhedra", "Scene", "Style", "Blender")

TAB_TIPS = {   # shown when hovering over a tab
    "Structure": "The crystal, and which of its atoms are in the picture.",
    "Atoms": "Each element's size and colour, and the selected atoms.",
    "Bonds": "Which atoms are bonded, how far apart, and how bonds look.",
    "Polyhedra": "Coordination polyhedra: around which atoms, and how they look.",
    "Scene": "What is drawn and from where: the model, the direction of view, the unit cell, axes and legend.",
    "Style": "How the picture looks in this view: style, background, contours, lighting, materials and fog.\n"
             "Blender renders it the same way.",
    "Blender": "Rendering in Blender, and the settings only Blender uses: image size, samples, its lighting\n"
               "and the studio sweep. This view doesn't change with them.",
}

NEED_FILE = ("Atoms", "Bonds", "Polyhedra", "Scene")   # tabs that stay greyed out until a file is open

RANGE_CARD = "Range of cells"   # the Structure tab's card that fills a block of cells

OPEN_ON_NEW_CIF = ("Structure", "Build", RANGE_CARD)   # cards unfolded whenever a new CIF is opened

# cards unfolded when the program starts: the first one to reach for on each tab, so no tab opens as a bare
# list of titles. The others start folded; after that each card keeps what the user did with it.
OPEN_AT_START = ("Get started", "Structure", "Build", "Atoms", "Connectivity", "Coordination polyhedra", "Polyhedron look",
                 "Model", "Style", "Render in Blender")

# how the mouse works in the view: the short form sits on the right of the status bar
MOUSE_HINT = "Drag: rotate · Alt+drag: pan · Wheel: zoom · Click: select · Shift+drag: select box"

MOUSE_HELP = (   # (what you do, what it does), for Help ▸ Mouse and keyboard
    ("Drag", "Rotate the crystal"),
    ("Alt+drag  or  middle drag", "Move (pan) the view"),
    ("Wheel  or  right drag", "Zoom"),
    ("Click an atom, bond or polyhedron", "Select it; click empty space to clear the selection"),
    ("Ctrl+click", "Add to the selection, or take an item out of it"),
    ("Shift+drag", "Select the atoms inside a box, in front or behind"),
    ("Ctrl+Shift+drag", "Add the atoms inside a box to the selection"),
)

VIEW_TOGGLES = {   # key: (text, tooltip); the toolbar's View item, View menu item and panel switch are kept in step
    "cell": ("Unit cell", "Outline one unit cell. Its look is on the Scene tab."),
    "axes": ("Axes", "A marker of the a, b and c directions. Its look is on the Scene tab."),
    "legend": ("Legend", "Each element's colour and symbol beside the picture. Its look is on the Scene tab."),
    "fog": ("Fog", "Fade the far side of the crystal into the background, so the front stands out.\n"
                   "Its settings are on the Style tab."),
}

CELL_SHAPE_NAMES = {"line": "Line", "dashed": "Dashed", "cylinder": "Cylinder", "square": "Square bar"}

MODEL_NAMES = {"ball": "Ball and stick", "ellipsoid": "Ellipsoids", "wireframe": "Wireframe",
               "spacefill": "Space filling"}

MODEL_TIPS = {"ball": "Atoms as balls of the radius set on the Atoms tab, joined by bonds.",
              "ellipsoid": "Atoms as displacement ellipsoids from the CIF's U values, joined by bonds.\n"
                           "Atoms without displacement parameters stay balls.",
              "wireframe": "Bonds only, as lines in their atoms' colours. Atoms without bonds show as dots.",
              "spacefill": "Atoms as touching spheres of their van der Waals radius, without bonds."}

MODEL_KEYS = ("model", "probability", "principal_ellipses", "ellipse_width", "wire_width")   # kept when another file is opened

MATERIAL_LABELS = {"metallic": "Metallic", "roughness": "Roughness", "specular": "Specular", "coat": "Coat",
                   "sheen": "Sheen", "subsurface": "Subsurface", "glow": "Glow",
                   "lamp": "Lamp"}

MATERIAL_SLIDER_TIPS = {
    "metallic": "0: plastic, paint, ceramic. 100: metal, whose highlight takes the atom's own colour.",
    "roughness": "How rough the surface is: left a small sharp highlight, right a broad dull one.",
    "specular": "How strong the highlight of a non-metal is. 50 % is most plastics.",
    "coat": "A clear glossy layer on top, like varnish or a billiard ball: adds a sharp highlight.",
    "sheen": "A soft bright rim at grazing angles, like velvet or cloth.\n"
             "Shown fully only in Blender; the view only softens the shading.",
    "subsurface": "Light that enters the surface and scatters, like wax, ivory or skin.\n"
                  "Shown fully only in Blender; the view only softens the shading.",
    "glow": "Light of its own, in the atom's colour, so it stays bright in the dark.",
    "lamp": "Blender only: the atom becomes a bulb with a light inside, in its own colour.\n"
            "0-20 %: a dimmer. The bulb glows brightest in its centre, fading towards the rim,\n"
            "and gets brighter as you go up; from about 6 % a soft halo appears around it.\n"
            "20 %: fully on. Above that the bulb looks the same, and only the light it throws\n"
            "onto the polyhedron faces and the floor keeps growing (other atoms and bonds are not lit).\n"
            "Best with Cycles. In the view it only looks bright, like Glow.",
}

CENTRE_MATERIAL = "Centre atom's"   # polyhedron tube edges: the centre atom's material

EDGE_MATERIAL_PARAMS = tuple(p for p in MATERIAL_PARAMS if p != "lamp")   # edges are no light sources

# metal-looking edge colours, best with a metal material for the tubes (Brushed metal: softly shining rods)
EDGE_METALS = [("Brass (with Brushed metal: softly shining brass rods)", "#c8a45e")]

SELECTION_COLOR = "#ffd400"

SELECTED = "*selected*"   # the Materials card's target for the selected atoms

BOND_TARGET = "*bonds*"   # the Materials card's target for the bonds of one pair: this, then "O-Ti"

CLICK_SLOP = 4   # px the mouse may move during a click; further than this is a camera drag

def _distance_to_slider(distance: float) -> int:
    """The Camera distance slider runs on a log scale, so near distances get as much room as far ones."""
    return round(1000 * np.log(distance / MIN_DISTANCE) / np.log(MAX_DISTANCE / MIN_DISTANCE))

def _slider_to_distance(value: int) -> float:
    return round(float(MIN_DISTANCE * (MAX_DISTANCE / MIN_DISTANCE) ** (value / 1000)), 2)

# suggested studio sweep colours (the colour popup shows them by name)
SWEEP_COLORS = [("Studio paper (default)", "#d8d4cc"), ("White", "#f5f5f3"), ("Warm white", "#efe9df"),
                ("Light grey", "#bdbdbd"), ("Mid grey", "#8a8a8a"), ("Charcoal", "#3c3c3e"),
                ("Matte black", "#141414"), ("Sand", "#c8b89a"), ("Slate blue", "#56657a"), ("Sage", "#9fae98")]
