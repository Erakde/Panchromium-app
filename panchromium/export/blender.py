# SPDX-License-Identifier: MIT
"""Export to Blender: a self-contained bpy script (instanced, editable materials) and a .gltf file.

The script is lit like the view: the same lights, turning with the camera, the same ambient, the view's
camera and background, and the view's materials (or one as shiny as the style's).

Blender's path tracer still renders differently from the view's Phong shading: light bounces between atoms,
the ambient (the world's light) is blocked by neighbours so crevices darken, the suns cast shadows and the
lighting is worked out in linear colour. `BlenderLook.match_view` takes most of that away: the ambient becomes a
flat glow of each surface's own colour, as in the view, light does not bounce and nothing casts shadows."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pyvista as pv

from ..core.elements import hex_to_rgb
from ..view import render
from ..view import polyedges
from ..view.model import (Scene, Settings, atom_colors, atom_drawn, atom_looks, atom_materials, atom_shapes,
                          edge_surface, element_material, element_radius, is_anisotropic, legend_entries,
                          partial_groups, poly_atom_scales, poly_color, poly_groups)
from ..view.sectors import sector_sphere
from ..view.retired_styles import STUDIO
from ..view.styles import LAMP_STRENGTH, LAMP_HOT, LAMP_SURFACE, POLY_FINISHES, Lighting, Material, ViewStyle
from .headless import RENDER_FLAG, RenderSettings, render_data

_LINE_COLOR = "#1f2937"   # cell outline and polyhedron edges in glTF
_LINE_RADIUS = 0.02       # Å
_ELLIPSE_COLOR = "#1a1a1a"  # principal ellipses, as in the view
_ELLIPSE_RADIUS = 0.012   # Å: the view draws them as lines, which Blender cannot render, so they become thin tubes
_ELLIPSE_LIFT = 1.01      # just above the surface, as in the view

# Run inside Blender (Scripting tab, or `blender -P file.py`). Data is embedded as JSON.
_SCRIPT = r'''import bpy, json, math, os, sys
from mathutils import Matrix, Vector
D = json.loads(r"""__DATA__""")
L = D["look"]
# the view's lights and ambient dimmed for Blender only (Render card), leaving lamps, glow and background
DIM = D["render"].get("light_level", 1.0)
L["ambient"] *= DIM
for li in L["lights"]:
    li["energy"] *= DIM
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
for block in (bpy.data.meshes, bpy.data.materials, bpy.data.curves, bpy.data.cameras, bpy.data.lights):
    for item in list(block):
        block.remove(item)
for c in list(bpy.data.collections):
    bpy.data.collections.remove(c)
col = bpy.data.collections.new(D["name"])
bpy.context.scene.collection.children.link(col)

def place(o, p, d, k):
    """Put an atom at p: a ball of d["radius"], or the ellipsoid whose semi-axes are the columns of d["shape"][k]."""
    if "shape" in d:
        o.matrix_world = Matrix.Translation(p) @ Matrix(d["shape"][k]).to_4x4()
    else:
        o.location = p
        o.scale = (d["radius"],) * 3

def put(b, names, value):
    """Set the first of the inputs that this Blender version has (Blender 4 renamed several)."""
    for n in names:
        if n in b.inputs:
            b.inputs[n].default_value = value
            return

def lamp_level(surf):
    """How much of a lamp a surface is, 0 to 1: 0 when it is no lamp."""
    return (surf or {}).get("lamp", 0.0)

def lamp_rgb(rgb):
    """A lamp's colour, for its bulb and its light alike: the atom's own colour at full brightness."""
    top = max(rgb)
    return [x / top for x in rgb] if top > 1e-4 else [1.0, 1.0, 1.0]

def mat(name, rgb, alpha=1.0, surf=None, lit=True, lamp=False):
    """A Principled material: the style's finish, or the surface chosen in the view (`surf`).
    Matching the view, the ambient is a glow of the surface's own colour (not for glass: `lit` False).
    `lamp`: an atom, whose surface's Lamp makes it a real light source (bonds and markers never are)."""
    m = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    S = surf or {"metallic": 0.0, "roughness": L["roughness"], "specular": L["specular"]}
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = S["roughness"]
    b.inputs["Metallic"].default_value = S["metallic"]
    put(b, ("Specular IOR Level", "Specular"), S["specular"])
    if surf:
        put(b, ("Coat Weight", "Clearcoat"), surf["coat"])
        put(b, ("Sheen Weight", "Sheen"), surf["sheen"])
        if "Subsurface Weight" in b.inputs:
            b.inputs["Subsurface Weight"].default_value = surf["subsurface"]
        else:                                          # before Blender 4 the amount is also the depth
            put(b, ("Subsurface",), 0.1 * surf["subsurface"])
            put(b, ("Subsurface Color",), (*rgb, 1))
    flat = L["ambient"] if L["match"] and lit else 0.0       # the view's ambient: even, no shading
    own = surf["glow"] if surf else 0.0                       # the surface's own light
    shine = rgb
    bulb = 0.0                                                # a lamp's share of `own`
    if lamp and lamp_level(surf) > 0:
        # a lamp's bulb glows in the atom's colour and stays coloured (never clipped to white): the light it
        # throws comes from the point light inside it, not from this surface
        bulb = min(lamp_level(surf) * D["lamp_surface"], 0.9)
        own += bulb
        shine = lamp_rgb(rgb)
        b.inputs["Base Color"].default_value = (*shine, 1)   # coloured all through, not washed white by other light
    if flat + own > 0:
        put(b, ("Emission Color", "Emission"), (*shine, 1))
        put(b, ("Emission Strength",), flat + own)
    if own > 0 and "Emission Strength" in b.inputs:
        # brightest where the surface faces you, softer at the rim, like a frosted bulb: it keeps its roundness.
        # A lamp's bulb also has a hot centre: up to HOT times brighter in the middle, where it burns pale (and
        # feeds the halo), while the rim keeps the atom's colour
        nt = m.node_tree
        rim = nt.nodes.new("ShaderNodeLayerWeight")
        k = nt.nodes.new("ShaderNodeMath")
        k.operation = "MULTIPLY_ADD"
        k.inputs[1].default_value = -0.45 * own
        k.inputs[2].default_value = flat + own
        nt.links.new(rim.outputs["Facing"], k.inputs[0])
        strength = k.outputs[0]
        if bulb > 0:
            face = nt.nodes.new("ShaderNodeMath")             # 1 in the middle, 0 at the rim
            face.operation = "SUBTRACT"
            face.inputs[0].default_value = 1.0
            nt.links.new(rim.outputs["Facing"], face.inputs[1])
            core = nt.nodes.new("ShaderNodeMath")             # narrowed to the middle
            core.operation = "POWER"
            core.inputs[1].default_value = 3.0
            nt.links.new(face.outputs[0], core.inputs[0])
            hot = nt.nodes.new("ShaderNodeMath")
            hot.operation = "MULTIPLY_ADD"
            hot.inputs[1].default_value = (D["lamp_hot"] - 1.0) * bulb
            nt.links.new(core.outputs[0], hot.inputs[0])
            nt.links.new(strength, hot.inputs[2])
            strength = hot.outputs[0]
        nt.links.new(strength, b.inputs["Emission Strength"])
    if alpha < 1:
        b.inputs["Alpha"].default_value = alpha
    return m

GLASS = []

def glass(name, rgb, F):
    """Glass tinted by the colour: light passes through, and so do the suns' shadows, tinted."""
    tint = [1 - F["tint"] * (1 - c) for c in rgb]
    m = mat(name, tint, surf={"metallic": 0.0, "roughness": F["roughness"], "specular": 0.5, "coat": F["coat"],
                              "sheen": 0.0, "subsurface": 0.0, "glow": 0.0}, lit=False)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    put(b, ("Transmission Weight", "Transmission"), 1.0)
    put(b, ("IOR",), F["ior"])
    put(b, ("Coat Roughness", "Clearcoat Roughness"), 0.03)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    path = nt.nodes.new("ShaderNodeLightPath")
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    clear.inputs["Color"].default_value = (*tint, 1)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Shadow Ray"], mix.inputs[0])
    nt.links.new(b.outputs[0], mix.inputs[1])
    nt.links.new(clear.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    # Eevee sees through Transmission only with raytraced refraction: Dithered in 4.2 and later (Blended
    # would look solid), screen refraction before 4.2. Cycles ignores these.
    for attr, value in (("blend_method", "BLEND"), ("use_screen_refraction", True), ("show_transparent_back", True),
                        ("surface_render_method", "DITHERED"), ("use_raytrace_refraction", True)):
        if hasattr(m, attr):
            setattr(m, attr, value)
    GLASS.append(m)
    return m

# contours, as in the view: an inverted hull, a slightly bigger copy of each atom and bond turned inside out, of
# which only the far side is drawn, so a dark rim shows around the edges. In their own collection, to hide them.
O = L["outline"]
OUTLINES = None
INKS = {}
if O:
    import bmesh
    OUTLINES = bpy.data.collections.new("contours")
    col.children.link(OUTLINES)

def contour_rgb(rgb):
    """The contour's colour around something of colour rgb: the style's, a grey, or a shade of rgb."""
    if O["mode"] == "gray":
        return O["gray"]
    if O["mode"] == "object":
        return [c * O["dim"] for c in rgb]
    return O["rgb"]

def ink(rgb):
    """The contour material of a colour, made once: unlit colour on the far side, see-through on the near side."""
    key = tuple(round(c, 4) for c in rgb)
    if key in INKS:
        return INKS[key]
    m = INKS[key] = bpy.data.materials.new("contour")
    if bpy.app.version < (5, 0, 0):
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    glow = nt.nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (*key, 1)
    glow.inputs["Strength"].default_value = 1.0
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(geo.outputs["Backfacing"], mix.inputs[0])     # the near side, facing away, is see-through
    nt.links.new(glow.outputs[0], mix.inputs[1])
    nt.links.new(clear.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    for attr, value in (("use_backface_culling", True), ("blend_method", "HASHED"), ("shadow_method", "NONE"),
                        ("surface_render_method", "DITHERED")):
        if hasattr(m, attr):
            setattr(m, attr, value)
    return m

def inside_out(me, inks):
    """Turn the mesh's faces inside out and give it the contour materials (one per material slot)."""
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.materials.clear()
    for m in inks:
        me.materials.append(m)
    return me

def contour(o):
    """Link a contour object: seen by the camera only, so it casts no shadow and shows in no reflection."""
    for attr in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission",
                 "visible_volume_scatter"):
        if hasattr(o, attr):
            setattr(o, attr, False)
    OUTLINES.objects.link(o)

def ball_shell(rgb):
    """A unit ball turned inside out in the contour colour for rgb."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1)
    proto = bpy.context.active_object
    me = inside_out(proto.data, [ink(contour_rgb(rgb))])
    me.name = "contour_ball"
    bpy.data.objects.remove(proto)
    return me

def ball_contour(p, d, k, shell):
    """The contour of the atom placed at p by place(): its ball or ellipsoid grown by the contour's width."""
    o = bpy.data.objects.new("contour", shell)
    if "shape" in d:
        m = Matrix(d["shape"][k])
        size = sum(c.length for c in m.col) / 3
        o.matrix_world = Matrix.Translation(p) @ (m * (1 + O["width"] / max(size, 1e-6))).to_4x4()
    else:
        o.location = p
        o.scale = (d["radius"] + O["width"],) * 3
    contour(o)

# lamps: atoms whose material has a Lamp shine on everything around them, like bulbs. Each holds a point
# light, and the atom lets that light out (it casts no shadow), in both engines. The bulb's own surface glows
# gently (see mat), so it keeps its colour: how much light it throws is set apart from how bright it looks.
LAMPS = None
LAMP_LIGHTS = []        # the lamps' point lights: they light only polyhedron faces and the floor (see below)
LIT_BY_LAMPS = []       # those faces and the floor
N_LAMPS = sum(len(d["pos"]) for d in D["atoms"].values() if lamp_level(d["surface"]) > 0)
LAMP_SHADOWS = D["render"]["engine"] == "cycles" or N_LAMPS <= 24   # Eevee runs out of shadow room beyond that
if N_LAMPS:
    LAMPS = bpy.data.collections.new("lamps")
    col.children.link(LAMPS)

def lamp_light(el, p, d, k, level):
    """A point light inside the atom at p, in its colour. Its power grows with the atom's surface, as for a glowing
    ball of that size (4 pi^2 r^2 times the strength), so big and small lamps light alike nearby."""
    r = (sum(Vector(c).length for c in zip(*d["shape"][k])) / 3) if "shape" in d else d["radius"]
    ld = bpy.data.lights.new("lamp_" + el, "POINT")
    ld.color = lamp_rgb(d["rgb"])         # the same colour as its bulb
    ld.energy = 4 * math.pi ** 2 * r * r * level * D["lamp_strength"]
    ld.shadow_soft_size = 0.6 * r
    if hasattr(ld, "use_shadow"):
        ld.use_shadow = LAMP_SHADOWS
    if D["render"]["engine"] != "cycles" and hasattr(ld, "transmission_factor"):
        # Eevee would show the light itself through glass as a white disc over its bulb (it doesn't see that
        # the bulb is in the way): glass is lit by it, but not seen through to it
        ld.transmission_factor = 0.0
    o = bpy.data.objects.new("lamp_" + el, ld)
    o.location = p
    if hasattr(o, "visible_camera"):
        o.visible_camera = False          # the camera sees the bulb, not the light inside it
    LAMPS.objects.link(o)
    LAMP_LIGHTS.append(o)

# atoms: one shared mesh per element (and per own look), objects share it (cheap instancing)
for el, d in D["atoms"].items():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1)
    proto = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    proto.data.materials.append(mat(el, d["rgb"], surf=d["surface"], lamp=True))
    mesh = proto.data
    bpy.data.objects.remove(proto)
    shell = ball_shell(d["rgb"]) if O else None
    level = lamp_level(d["surface"])
    for k, p in enumerate(d["pos"]):
        o = bpy.data.objects.new("atom_" + el, mesh)
        place(o, p, d, k)
        col.objects.link(o)
        if level > 0:
            o.visible_shadow = False
            lamp_light(el, p, d, k, level)
        if shell:
            ball_contour(p, d, k, shell)

# partial and shared sites: one mesh per way of drawing a site, one material per sector
for g in D["partial"]:
    me = bpy.data.meshes.new(g["name"])
    me.from_pydata(g["verts"], [], g["faces"])
    for part in g["parts"]:
        m = mat(g["name"] + "_" + part["name"], part["rgb"], alpha=g["alpha"], surf=D["surface"])
        if g["alpha"] < 1:
            m.blend_method = "BLEND"
        me.materials.append(m)
    me.polygons.foreach_set("material_index", g["face_part"])
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    shell = None
    if O and g["alpha"] >= 1:           # as in the view, see-through sites get no contour
        shell = inside_out(me.copy(), [ink(contour_rgb(part["rgb"])) for part in g["parts"]])   # sector by sector
        shell.name = "contour_" + g["name"]
    for k, p in enumerate(g["pos"]):
        o = bpy.data.objects.new(g["name"], me)
        place(o, p, g, k)
        col.objects.link(o)
        if shell:
            ball_contour(p, g, k, shell)

# principal ellipses: three rings per anisotropic atom, as thin tubes in one object (hide it to leave them out)
E = D["ellipses"]
if E["atoms"]:
    cu = bpy.data.curves.new("principal_ellipses", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = E["radius"]
    cu.bevel_resolution = 2
    cu.materials.append(mat("principal_ellipses", E["rgb"]))
    n = 48
    ts = [2 * math.pi * i / n for i in range(n)]
    unit = [[Vector(v) for v in ((math.cos(t), math.sin(t), 0), (0, math.cos(t), math.sin(t)),
                                 (math.sin(t), 0, math.cos(t)))] for t in ts]
    for p, shape in E["atoms"]:
        m = Matrix(shape) * E["lift"]
        c = Vector(p)
        for r in range(3):
            s = cu.splines.new("POLY")
            s.points.add(n - 1)
            co = []
            for i in range(n):
                co.extend((*(c + m @ unit[i][r]), 1.0))
            s.points.foreach_set("co", co)
            s.use_cyclic_u = True
    col.objects.link(bpy.data.objects.new("principal_ellipses", cu))

# bonds: unit-height cylinders scaled/rotated, one mesh per (radius, colour)
bonds, tubes = {}, {}
for b in D["bonds"]:
    a, c, r, rgb = Vector(b["a"]), Vector(b["b"]), b["r"], tuple(b["rgb"])
    key = (b["name"], round(r, 4), rgb)
    if key not in bonds:
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=r, depth=1)
        o = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        o.data.name = b["name"]
        o.data.materials.append(mat(b["name"], rgb, surf=b["surface"]))
        bonds[key] = o.data
        bpy.data.objects.remove(o)
    v = c - a
    o = bpy.data.objects.new("bond", bonds[key])
    o.location = (a + c) / 2
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(v)
    o.scale = (1, 1, v.length)
    col.objects.link(o)
    if O:                               # an open tube: its ends sit inside the atoms
        tk = (round(r, 4), tuple(round(x, 4) for x in contour_rgb(rgb)))
        if tk not in tubes:
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=r + O["width"], depth=1, end_fill_type="NOTHING")
            t = bpy.context.active_object
            tubes[tk] = inside_out(t.data, [ink(contour_rgb(rgb))])
            tubes[tk].name = "contour_bond"
            bpy.data.objects.remove(t)
        t = bpy.data.objects.new("contour", tubes[tk])
        t.location, t.rotation_mode, t.rotation_quaternion = o.location, "QUATERNION", o.rotation_quaternion
        t.scale = o.scale
        contour(t)

def edge_object(name, E):
    """Polyhedron edges: dashes and lines as one curve of round bars, dots as one mesh of small balls."""
    m = mat(name, E["rgb"], surf=E["surface"])
    if E["segments"]:
        cu = bpy.data.curves.new(name, "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = E["radius"]
        cu.bevel_resolution = 3
        cu.use_fill_caps = True
        cu.materials.append(m)
        for a, b in E["segments"]:
            s = cu.splines.new("POLY")
            s.points.add(1)
            s.points[0].co = (*a, 1)
            s.points[1].co = (*b, 1)
        col.objects.link(bpy.data.objects.new(name, cu))
    if E["dots"]:
        me = bpy.data.meshes.new(name)
        me.from_pydata(E["dots"]["verts"], [], E["dots"]["faces"])
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.update()
        me.materials.append(m)
        col.objects.link(bpy.data.objects.new(name, me))

# coordination polyhedra: one object per group of the same look ("Ti", or "Ti.1" for polyhedra of their own look)
for el, d in D["polyhedra"].items():
    me = bpy.data.meshes.new("poly_" + el)
    me.from_pydata(d["verts"], [], d["faces"])
    me.update()
    o = bpy.data.objects.new("poly_" + el, me)
    LIT_BY_LAMPS.append(o)
    col.objects.link(o)
    F = d["finish"]
    if F and F["glass"]:
        m = glass("poly_" + el, d["rgb"], F)
    else:
        m = mat("poly_" + el, d["rgb"], alpha=d["opacity"], surf=F and F["surface"])
        m.blend_method = "BLEND"
    m["fog_alpha"] = d["opacity"]          # fogged faces stay as see-through as in the view
    me.materials.append(m)
    for key, E in (("_edges", d["edges"]), ("_back_edges", d.get("back_edges"))):
        if E:
            edge_object("poly_" + el + key, E)

# unit-cell box: round or square bars as the view's own mesh (with its ball or cube joints), lines as thin tubes
if D.get("cell_mesh"):
    G = D["cell_mesh"]
    me = bpy.data.meshes.new("cell")
    me.from_pydata(G["verts"], [], G["faces"])
    me.polygons.foreach_set("use_smooth", [G["smooth"]] * len(me.polygons))
    me.update()
    me.materials.append(mat("cell", D["cell_rgb"], surf=D.get("cell_surface", D["surface"])))
    cell_obj = bpy.data.objects.new("cell", me)
elif D["cell"]:
    cu = bpy.data.curves.new("cell", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = D["cell_radius"]
    if D["cell_square"]:
        cu.bevel_resolution = 0       # a four-sided bevel: square bars
    cu.materials.append(mat("cell", D["cell_rgb"], surf=D.get("cell_surface", D["surface"]) if D["cell_solid"] else None))
    for a, b in D["cell"]:
        s = cu.splines.new("POLY")
        s.points.add(1)
        s.points[0].co = (*a, 1)
        s.points[1].co = (*b, 1)
    cell_obj = bpy.data.objects.new("cell", cu)
if D.get("cell_mesh") or D["cell"]:
    if not D.get("cell_shadows", True) and hasattr(cell_obj, "visible_shadow"):
        cell_obj.visible_shadow = False     # the cell casts no shadow, on itself or on the crystal
    col.objects.link(cell_obj)

CRYSTAL_MATS = list(bpy.data.materials)    # all of the crystal: the depth fog shades these, not the markers or floor

# camera: the view's, or a three-quarter view when none was given
scene = bpy.context.scene
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
C = L["camera"]
if C:
    pos, up = Vector(C["position"]), Vector(C["up"])
    fwd = (Vector(C["focal"]) - pos).normalized()
    right = fwd.cross(up).normalized()
    up = right.cross(fwd)
    cam.matrix_world = Matrix(((right.x, up.x, -fwd.x, pos.x), (right.y, up.y, -fwd.y, pos.y),
                               (right.z, up.z, -fwd.z, pos.z), (0, 0, 0, 1)))
    cam.data.sensor_fit = "VERTICAL"
    if C["parallel"]:
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = 2 * C["scale"]
    else:
        cam.data.angle_y = math.radians(C["angle"])
    dist = (Vector(C["focal"]) - pos).length
    cam.data.clip_start = max(min(C["clip"][0] * 0.5, dist * 0.5), 1e-3)
    cam.data.clip_end = C["clip"][1] * 2 + D["radius"]
    scene.render.resolution_x, scene.render.resolution_y = C["size"]
    scene.render.resolution_percentage = 100
else:
    c = Vector(D["center"])
    R = D["radius"]
    cam.location = c + Vector((1, -1.4, 0.9)) * R * 2.2
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(cam)
scene.camera = cam

# lights: suns held by the camera, so they turn with it as in the view
for i, li in enumerate(L["lights"]):
    ld = bpy.data.lights.new(f"Light {i + 1}", "SUN")
    ld.energy = li["energy"]
    ld.color = li["rgb"]
    ld.angle = math.radians(L["softness"])
    if hasattr(ld, "use_shadow"):
        ld.use_shadow = L["shadows"] and not L["match"]
    o = bpy.data.objects.new(f"Light {i + 1}", ld)
    o.parent = cam
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(li["dir"]))
    scene.collection.objects.link(o)

def mix_rgb(nt):
    """A colour mix node: (factor, colour A, colour B, result) sockets, in any Blender version."""
    try:
        node = nt.nodes.new("ShaderNodeMix")
        node.data_type = "RGBA"
        sock = {s.identifier: s for s in node.inputs}
        return (sock["Factor_Float"], sock["A_Color"], sock["B_Color"],
                {s.identifier: s for s in node.outputs}["Result_Color"])
    except RuntimeError:                                 # before Blender 3.4
        node = nt.nodes.new("ShaderNodeMixRGB")
        return node.inputs[0], node.inputs[1], node.inputs[2], node.outputs[0]

# studio sweep: a floor under the crystal that curves up into a back wall, as in a photo studio. It is turned
# to the picture: its back wall faces the camera, and the camera looks down on the floor at the chosen angle.
SW = D["render"]["sweep"]
CAM_SHIFT = 0.0                                # how far the camera was moved back along its view (fog follows)
if SW:
    bpy.context.view_layer.update()            # the default camera was placed by location and rotation
    turn3 = cam.matrix_world.to_3x3()
    up = (turn3 @ Vector((0, 1, 0))).normalized()
    fwd = (turn3 @ Vector((0, 0, -1))).normalized()
    e = math.radians(SW["angle"])
    ortho = cam.data.type == "ORTHO"
    if ortho:
        e = max(e, math.radians(2))            # a floor seen edge-on can never reach the bottom of a parallel view
    n = (up * math.cos(e) - fwd * math.sin(e)).normalized()      # the floor's up: tipped towards the camera
    back = (fwd - n * fwd.dot(n)).normalized()                   # along the floor, away from the camera
    side = back.cross(n)

    def reach(d, k):
        """How far an atom sticks out from its centre: its radius, or its ellipsoid's longest semi-axis."""
        return max(Vector(c).length for c in zip(*d["shape"][k])) if "shape" in d else d["radius"]

    pts = [(Vector(p), reach(d, k)) for d in list(D["atoms"].values()) + D["partial"] for k, p in enumerate(d["pos"])]
    pts += [(Vector(v), 0.0) for d in D["polyhedra"].values() for v in d["verts"]]
    pts += [(Vector(e2), b["r"]) for b in D["bonds"] for e2 in (b["a"], b["b"])]
    pts += [(Vector(e2), D["cell_radius"]) for seg in D["cell"] for e2 in seg]
    pts = pts or [(Vector(D["center"]), D["radius"])]
    floor = min(p.dot(n) - r for p, r in pts)                    # the crystal stands on it
    size = max(D["radius"], 1.0)
    wall = max(p.dot(back) + r for p, r in pts) + SW["gap"] * size   # where the floor starts to curve up
    bend, far = 2.5 * size, 40 * size
    mid = sum(p.dot(side) for p, _ in pts) / len(pts)
    front = min(p.dot(back) for p, _ in pts) - far
    eye = cam.matrix_world.translation.copy()
    if ortho:
        # in a parallel view the floor shows lower in the picture the nearer it comes, so it must reach far
        # enough towards the camera to pass the picture's bottom edge (at a low angle, very far)
        rw, rh = scene.render.resolution_x, scene.render.resolution_y
        half = cam.data.ortho_scale / 2 * (1.0 if cam.data.sensor_fit == "VERTICAL" else min(1.0, rh / rw))
        bottom = eye.dot(up) - half - 0.5 * size
        front = min(front, (bottom - floor * math.cos(e)) / math.sin(e))
    prof = [(front, 0.0)]
    prof += [(wall + bend * math.sin(t), bend * (1 - math.cos(t)))
             for t in (math.pi / 2 * i / 24 for i in range(25))]
    prof.append((wall + bend, far))
    verts, faces = [], []
    for u, v in prof:
        for s in (mid - far, mid + far):
            verts.append(n * (floor + v) + back * u + side * s)
    for i in range(len(prof) - 1):
        a = 2 * i
        faces.append((a, a + 2, a + 3, a + 1))
    me = bpy.data.meshes.new("studio_sweep")
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    sm = mat("studio_sweep", SW["rgb"], surf={"metallic": 0.0, "roughness": SW["roughness"], "specular": 0.3,
                                               "coat": 0.0, "sheen": 0.0, "subsurface": 0.0, "glow": 0.0}, lit=False)
    me.materials.append(sm)
    sweep = bpy.data.objects.new("studio_sweep", me)
    if D["render"]["transparent"] and hasattr(sweep, "is_shadow_catcher"):
        sweep.is_shadow_catcher = True          # Cycles keeps only the shadows on it in a transparent picture
    scene.collection.objects.link(sweep)
    LIT_BY_LAMPS.append(sweep)
    if ortho:
        # that near part of the floor may lie behind the camera: step the camera back along its view, which
        # changes nothing else in a parallel view
        CAM_SHIFT = max(0.0, cam.data.clip_start * 4 - min((v - eye).dot(fwd) for v in verts))
        if CAM_SHIFT:
            mw = cam.matrix_world.copy()
            mw.translation = eye - fwd * CAM_SHIFT
            cam.matrix_world = mw
            eye = mw.translation.copy()
    cam.data.clip_end = max(cam.data.clip_end, max((v - eye).length for v in verts) * 1.05)

# depth fog, as in the view: past `start` (distance along the camera's view) surfaces fade towards the fog
# colour, fully `amount` at `end`. Only what the camera sees directly or through glass is fogged, so the fog
# lights nothing. A transparent picture with nothing to fade into fades the far side out instead.
FG = L["fog"]

def fog(m):
    nt = m.node_tree
    out = next((x for x in nt.nodes if x.type == "OUTPUT_MATERIAL"), None)
    if out is None or not out.inputs["Surface"].links:
        return
    depth = nt.nodes.new("ShaderNodeCameraData")
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.clamp = True
    ramp.inputs["From Min"].default_value = FG["start"] + CAM_SHIFT
    ramp.inputs["From Max"].default_value = FG["end"] + CAM_SHIFT
    ramp.inputs["To Min"].default_value = 0.0
    ramp.inputs["To Max"].default_value = FG["amount"]
    nt.links.new(depth.outputs["View Z Depth"], ramp.inputs["Value"])
    path = nt.nodes.new("ShaderNodeLightPath")
    seen = nt.nodes.new("ShaderNodeMath")
    seen.operation = "MAXIMUM"
    nt.links.new(path.outputs["Is Camera Ray"], seen.inputs[0])
    nt.links.new(path.outputs["Is Transmission Ray"], seen.inputs[1])
    fac = nt.nodes.new("ShaderNodeMath")
    fac.operation = "MULTIPLY"
    nt.links.new(ramp.outputs["Result"], fac.inputs[0])
    nt.links.new(seen.outputs[0], fac.inputs[1])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    if FADE_OUT:
        haze = clear.outputs[0]
    else:
        glow = nt.nodes.new("ShaderNodeEmission")
        glow.inputs["Strength"].default_value = 1.0
        if FOG_RGB[0] == FOG_RGB[1]:
            glow.inputs["Color"].default_value = (*FOG_RGB[0], 1)
        else:                                   # the background's gradient, bottom to top of the picture
            coords = nt.nodes.new("ShaderNodeTexCoord")
            xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(coords.outputs["Window"], xyz.inputs[0])
            f, lo, hi, res = mix_rgb(nt)
            lo.default_value, hi.default_value = (*FOG_RGB[0], 1), (*FOG_RGB[1], 1)
            nt.links.new(xyz.outputs["Y"], f)
            nt.links.new(res, glow.inputs["Color"])
        haze = glow.outputs[0]
        alpha = m.get("fog_alpha")
        if alpha is None and "Principled BSDF" in nt.nodes:
            alpha = nt.nodes["Principled BSDF"].inputs["Alpha"].default_value
        if alpha is not None and alpha < 1:     # see-through faces stay as see-through in the fog
            thin = nt.nodes.new("ShaderNodeMixShader")
            thin.inputs[0].default_value = alpha
            nt.links.new(clear.outputs[0], thin.inputs[1])
            nt.links.new(haze, thin.inputs[2])
            haze = thin.outputs[0]
    # a contour fogs only its drawn far side: the fog goes in before its see-through near side is mixed in
    inner = nt.nodes.get("Emission") if m.name.startswith("contour") else None
    src = inner.outputs[0] if inner else out.inputs["Surface"].links[0].from_socket
    targets = [l.to_socket for l in src.links]
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fac.outputs[0], mix.inputs[0])
    nt.links.new(src, mix.inputs[1])
    nt.links.new(haze, mix.inputs[2])
    for t in targets:
        nt.links.new(mix.outputs[0], t)

if FG:
    FOG_RGB = FG["rgb"] if FG["own"] or not SW else [SW["rgb"], SW["rgb"]]   # the sweep is the background then
    FADE_OUT = D["render"]["transparent"] and not FG["own"] and not SW
    for m in CRYSTAL_MATS:
        fog(m)

# a lamp lights the polyhedron faces and the floor, not the atoms and bonds around it (light linking, Blender 4
# on); the atoms still cast its shadows. Without polyhedra or a floor, the lamps light nothing but glow.
if LAMP_LIGHTS and hasattr(LAMP_LIGHTS[0], "light_linking"):
    RECEIVERS = bpy.data.collections.new("lit_by_lamps")      # not in the scene: only names who is lit
    for o in LIT_BY_LAMPS:
        RECEIVERS.objects.link(o)
    for o in LAMP_LIGHTS:
        o.light_linking.receiver_collection = RECEIVERS

# world: an even ambient light; the camera sees the view's background instead
w = scene.world or bpy.data.worlds.new("World")
scene.world = w
if bpy.app.version < (5, 0, 0):
    w.use_nodes = True
nt = w.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputWorld")
amb = nt.nodes.new("ShaderNodeBackground")
amb.inputs["Color"].default_value = (*L["ambient_rgb"], 1)
amb.inputs["Strength"].default_value = L["ambient"]
seen = nt.nodes.new("ShaderNodeBackground")
coords = nt.nodes.new("ShaderNodeTexCoord")
xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(coords.outputs["Window"], xyz.inputs[0])
try:
    grad = nt.nodes.new("ShaderNodeMix")
    grad.data_type = "RGBA"
    sock = {s.identifier: s for s in grad.inputs}
    fac, lo, hi = sock["Factor_Float"], sock["A_Color"], sock["B_Color"]
    res = {s.identifier: s for s in grad.outputs}["Result_Color"]
except RuntimeError:                                 # before Blender 3.4
    grad = nt.nodes.new("ShaderNodeMixRGB")
    fac, lo, hi, res = grad.inputs[0], grad.inputs[1], grad.inputs[2], grad.outputs[0]
lo.default_value = (*L["background"][0], 1)
hi.default_value = (*L["background"][1], 1)
nt.links.new(xyz.outputs["Y"], fac)
nt.links.new(res, seen.inputs["Color"])
world_path = path = nt.nodes.new("ShaderNodeLightPath")
world_mix = mix = nt.nodes.new("ShaderNodeMixShader")
seen_by = nt.nodes.new("ShaderNodeMath")       # the camera, and the camera through glass, see the background
seen_by.operation = "MAXIMUM"
nt.links.new(path.outputs["Is Camera Ray"], seen_by.inputs[0])
nt.links.new(path.outputs["Is Transmission Ray"], seen_by.inputs[1])
nt.links.new(seen_by.outputs[0], mix.inputs[0])
nt.links.new(amb.outputs[0], mix.inputs[1])
nt.links.new(seen.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], out.inputs["Surface"])
scene.view_settings.view_transform = "Standard"  # AgX would mute the colours and grey the white

# render settings, as chosen in Panchromium's Render card (F12 renders with them)
R = D["render"]
if not C:
    side = R["long_side"]
    scene.render.resolution_x, scene.render.resolution_y = side, max(round(side * 3 / 4), 16)
    scene.render.resolution_percentage = 100

# the a, b and c axes: a marker held by the camera at its place in the picture, turned like the crystal
A = D["axes"]
# a soft matte finish for the marker, whatever the atoms' material: no shine or reflections of the lights
MATTE = {"metallic": 0.0, "roughness": 0.9, "specular": 0.1, "coat": 0.0, "sheen": 0.0, "subsurface": 0.0, "glow": 0.25}

def marker_only(o):
    """Keep the marker out of the scene: it casts no shadows and isn't seen in reflections or through glass."""
    for k in ("visible_shadow", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        if hasattr(o, k):
            setattr(o, k, False)

if A:
    rw, rh = scene.render.resolution_x, scene.render.resolution_y
    short = min(rw, rh)
    side = A["size"] * short                                  # the marker's square, as in the view
    px, py = A["x"] * rw - side / 2, A["y"] * rh - side / 2
    dist = (Vector(D["center"]) - cam.matrix_world.translation).length or 1.0
    depth = max(cam.data.clip_start * 3, dist * 0.5)
    fit = cam.data.sensor_fit if cam.data.sensor_fit != "AUTO" else ("HORIZONTAL" if rw >= rh else "VERTICAL")
    if cam.data.type == "ORTHO":
        half = cam.data.ortho_scale / 2
        depth = dist
    else:
        half = depth * math.tan((cam.data.angle_y if fit == "VERTICAL" else cam.data.angle_x) / 2)
    if fit == "HORIZONTAL":
        half *= rh / rw                                   # half the picture's height, in camera units
    per_px = half / (rh / 2)
    unit = side / (2 * A["reach"]) * per_px               # one arrow length
    ctr = Vector(((px + side / 2 - rw / 2) * per_px, (py + side / 2 - rh / 2) * per_px, -depth))
    turn = cam.matrix_world.to_3x3().transposed()         # the world's directions, as the camera sees them
    for i, d in enumerate(A["arrows"]):
        me = bpy.data.meshes.new("axis_" + "abc"[i])
        me.from_pydata(d["verts"], [], d["faces"])
        me.update()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.materials.append(mat("axis_" + "abc"[i], d["rgb"], surf=MATTE))
        o = bpy.data.objects.new("axis_" + "abc"[i], me)
        o.parent = cam
        o.matrix_basis = Matrix.Translation(ctr) @ turn.to_4x4() @ Matrix.Scale(unit, 4)
        marker_only(o)
        col.objects.link(o)
    label_px = A["label_size"] * short
    pts, away = [], []
    off = (0.4 * label_px + A["label_gap"] * short) / (unit / per_px)
    gap = label_px / (unit / per_px)
    for d in A["labels"]:
        # past the arrow's tip, along its direction on the picture, so a label never lies on its own bar
        tip = turn @ Vector(d["tip"])
        s2 = Vector((tip.x, tip.y))
        s2 = s2 / s2.length if s2.length > 1e-3 else Vector((0.7071, 0.7071))
        away.append(s2)
        pts.append(Vector((tip.x, tip.y)) + s2 * off)
    for _ in range(30):                                   # push labels that crowd each other apart
        moved = False
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dv = pts[j] - pts[i]
                if dv.length >= gap:
                    continue
                u = dv / dv.length if dv.length > 1e-6 else Vector((-away[i].y, away[i].x))
                k = (gap - dv.length) / 2
                pts[i] -= u * k
                pts[j] += u * k
                moved = True
        if not moved:
            break
    font = None
    if A["font"] and os.path.exists(A["font"]):
        try:
            font = bpy.data.fonts.load(A["font"])
        except RuntimeError:
            font = None
    for i, d in enumerate(A["labels"]):
        cu = bpy.data.curves.new("axis_label_" + "abc"[i], "FONT")
        cu.body = "abc"[i]
        cu.size = label_px * per_px * 1.5                 # Blender sizes the em; the view's font is about 1.5 times smaller
        cu.align_x, cu.align_y = "CENTER", "CENTER"
        if font:
            cu.font = font
        cu.materials.append(mat("axis_label_" + "abc"[i], d["rgb"], surf=MATTE))
        o = bpy.data.objects.new("axis_label_" + "abc"[i], cu)
        o.parent = cam
        tip = turn @ Vector(d["tip"])
        o.location = ctr + Vector((pts[i].x, pts[i].y, tip.z)) * unit
        marker_only(o)
        col.objects.link(o)

# the legend: a ball of each element's colour and finish and its symbol, held by the camera at its place
G = D["legend"]
if G:
    rw, rh = scene.render.resolution_x, scene.render.resolution_y
    short = min(rw, rh)
    dist = (Vector(D["center"]) - cam.matrix_world.translation).length or 1.0
    depth = max(cam.data.clip_start * 3, dist * 0.5)
    fit = cam.data.sensor_fit if cam.data.sensor_fit != "AUTO" else ("HORIZONTAL" if rw >= rh else "VERTICAL")
    if cam.data.type == "ORTHO":
        half = cam.data.ortho_scale / 2
        depth = dist
    else:
        half = depth * math.tan((cam.data.angle_y if fit == "VERTICAL" else cam.data.angle_x) / 2)
    if fit == "HORIZONTAL":
        half *= rh / rw                                   # half the picture's height, in camera units
    per_px = half / (rh / 2)

    def at_px(x, y, z=0.0):
        """A point of the picture, in pixels from its bottom left, on the camera's plane at `depth`."""
        return Vector(((x - rw / 2) * per_px, (y - rh / 2) * per_px, -depth + z))

    ball_px, label_px = G["ball_size"] * short, G["label_size"] * short
    left, top = G["x"] * rw, G["y"] * rh
    font = None
    if G["font"] and os.path.exists(G["font"]):
        try:
            font = bpy.data.fonts.load(G["font"])
        except RuntimeError:
            font = None
    text_mat = mat("legend_text", G["text_rgb"], surf=MATTE)
    for e, (dx, dy) in zip(G["entries"], G["offsets"]):
        bx, cy = left + dx * short, top - dy * short
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=ball_px / 2 * per_px)
        o = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        o.name = "legend_" + e["name"]
        o.data.materials.append(mat("legend_" + e["name"], e["rgb"], surf=e["surface"]))
        for c in list(o.users_collection):
            c.objects.unlink(o)
        o.parent = cam
        o.location = at_px(bx, cy)
        marker_only(o)
        col.objects.link(o)
        cu = bpy.data.curves.new("legend_label_" + e["name"], "FONT")
        cu.body = e["name"]
        cu.size = label_px * per_px * 1.5                 # Blender sizes the em; the view's font is about 1.5 times smaller
        cu.align_x, cu.align_y = "LEFT", "CENTER"
        if font:
            cu.font = font
        cu.materials.append(text_mat)
        o = bpy.data.objects.new("legend_label_" + e["name"], cu)
        o.parent = cam
        o.location = at_px(bx + ball_px / 2 + G["label_gap"] * short, cy)
        marker_only(o)
        col.objects.link(o)

if L["match"] and hasattr(w, "cycles_visibility"):
    # like the view: the ambient is already in the materials, so the world lights only reflections
    w.cycles_visibility.diffuse = False
if R["engine"] == "cycles":
    scene.render.engine = "CYCLES"
    scene.cycles.samples = R["samples"]
    if L["match"]:
        scene.cycles.diffuse_bounces = 0          # like the view: light doesn't bounce from atom to atom
    scene.cycles.use_denoising = R["denoise"]
    device = "CPU"
    if R["device"] == "GPU":
        try:
            cp = bpy.context.preferences.addons["cycles"].preferences
            if cp.compute_device_type == "NONE":     # no GPU backend chosen in Preferences yet: take the first that works
                for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
                    try:
                        cp.compute_device_type = kind
                    except TypeError:
                        continue
                    cp.refresh_devices()
                    if any(d.type == kind for d in cp.devices):
                        break
                else:
                    cp.compute_device_type = "NONE"
            cp.refresh_devices()
            gpus = [d for d in cp.devices if d.type == cp.compute_device_type and d.type != "CPU"]
            for d in gpus:
                d.use = True
            if gpus:
                device = "GPU"
        except (KeyError, AttributeError, TypeError):
            pass
    scene.cycles.device = device
    print("Panchromium: Cycles on", device)
else:
    # Blender 4.2 to 4.5 call Eevee BLENDER_EEVEE_NEXT; older ones and 5.0 on call it BLENDER_EEVEE
    names = ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") if (4, 2, 0) <= bpy.app.version < (5, 0, 0)         else ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT")
    for name in names:
        try:
            scene.render.engine = name
            break
        except TypeError:
            continue
    ee = scene.eevee
    ee.taa_render_samples = R["samples"]
    # Eevee takes its world lighting as a transmission ray, so the bright background would light the
    # scene instead of the ambient and wash it out: only the camera sees the background here
    w.node_tree.links.new(world_path.outputs["Is Camera Ray"], world_mix.inputs[0])
    if GLASS and not R["transparent"] and not SW:
        # the glass would then refract the dim ambient and look dark: a backdrop held by the camera, just
        # inside its far end, shows the background to the glass (and to the camera, over the world)
        d = cam.data.clip_end * 0.9
        corners = []
        for v in cam.data.view_frame(scene=scene):
            k = 1.0 if cam.data.type == "ORTHO" else d / abs(v.z)
            corners.append((v.x * k * 1.05, v.y * k * 1.05, -d))
        me = bpy.data.meshes.new("Backdrop")
        me.from_pydata(corners, [], [(0, 1, 2, 3)])
        bm = bpy.data.materials.new("Backdrop")
        if bpy.app.version < (5, 0, 0):
            bm.use_nodes = True
        bt = bm.node_tree
        bt.nodes.clear()
        bo = bt.nodes.new("ShaderNodeOutputMaterial")
        em = bt.nodes.new("ShaderNodeEmission")
        bc = bt.nodes.new("ShaderNodeTexCoord")
        bx = bt.nodes.new("ShaderNodeSeparateXYZ")
        bt.links.new(bc.outputs["Window"], bx.inputs[0])
        ramp = bt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*L["background"][0], 1)
        ramp.color_ramp.elements[1].color = (*L["background"][1], 1)
        bt.links.new(bx.outputs["Y"], ramp.inputs["Fac"])
        bt.links.new(ramp.outputs["Color"], em.inputs["Color"])
        bt.links.new(em.outputs[0], bo.inputs["Surface"])
        me.materials.append(bm)
        backdrop = bpy.data.objects.new("Backdrop", me)
        backdrop.parent = cam
        backdrop.visible_shadow = False
        scene.collection.objects.link(backdrop)
    for m in GLASS:
        # Eevee's traced rays miss the far backdrop once the glass bends them (frosted, IOR 1.45) and fall
        # back to the dim world, so the glass went dark grey: straight through, it stays blurred but light
        m.node_tree.nodes["Principled BSDF"].inputs["IOR"].default_value = 1.0
    if GLASS:
        for attr in ("use_raytracing", "use_ssr", "use_ssr_refraction"):   # 4.2 on; before 4.2
            if hasattr(ee, attr):
                setattr(ee, attr, True)
        rto = getattr(ee, "ray_tracing_options", None)   # 4.2 on
        if rto is not None:
            # the defaults (half resolution, then denoised) smear whatever is seen through clear glass;
            # frosted glass is meant to blur, and without the denoiser it would be grainy
            rto.resolution_scale = "1"
            rto.trace_max_roughness = 1.0       # frosted glass too is traced (sees the backdrop), not the dim world
            # (the studio sweep is rough too: its traced reflections would be grainy)
            rto.use_denoise = bool(SW) or any(
                m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value >= 0.3 for m in GLASS)
    if hasattr(ee, "use_shadows"):
        ee.use_shadows = L["shadows"] and not L["match"]
    if hasattr(ee, "use_soft_shadows"):          # before 4.2
        ee.use_soft_shadows = True
    if hasattr(ee, "use_gtao"):                  # before 4.2: ambient occlusion, as the view's
        ee.use_gtao = True
    print("Panchromium: Eevee as", scene.render.engine)
def halo():
    """A soft halo (bloom) around what is brighter than white: the lamps' hot centres. Blender 5 builds the
    compositor as a node group with the glare type as a menu; before 5 it is the scene's own node tree."""
    if hasattr(scene, "compositing_node_group"):                  # Blender 5 on
        ng = bpy.data.node_groups.new("Panchromium halo", "CompositorNodeTree")
        ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        layers = ng.nodes.new("CompositorNodeRLayers")
        glare = ng.nodes.new("CompositorNodeGlare")
        out = ng.nodes.new("NodeGroupOutput")
        for name, value in (("Type", "Bloom"), ("Quality", "High"), ("Threshold", 1.0), ("Strength", 1.0),
                            ("Size", 0.7)):
            if name in glare.inputs:
                glare.inputs[name].default_value = value
        ng.links.new(layers.outputs["Image"], glare.inputs["Image"])
        ng.links.new(glare.outputs["Image"], out.inputs[0])
        scene.compositing_node_group = ng
    else:
        scene.use_nodes = True
        nt = scene.node_tree
        nt.nodes.clear()
        layers = nt.nodes.new("CompositorNodeRLayers")
        glare = nt.nodes.new("CompositorNodeGlare")
        out = nt.nodes.new("CompositorNodeComposite")
        try:
            glare.glare_type = "BLOOM"                                  # 4.2 on
        except TypeError:
            glare.glare_type = "FOG_GLOW"
        glare.quality = "HIGH"
        glare.threshold = 1.0
        if hasattr(glare, "mix"):
            glare.mix = 0.0
        if hasattr(glare, "size"):
            glare.size = 8
        nt.links.new(layers.outputs["Image"], glare.inputs["Image"])
        nt.links.new(glare.outputs["Image"], out.inputs["Image"])

if R["bloom"] and N_LAMPS:
    try:
        halo()
    except (AttributeError, KeyError, RuntimeError, TypeError) as e:     # a Blender without these nodes
        print("Panchromium: no halo:", e)
scene.render.film_transparent = R["transparent"]
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA" if R["transparent"] else "RGB"
if R["output"]:
    scene.render.filepath = R["output"]
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if "__FLAG__" in args:                           # run by Panchromium in the background
    bpy.ops.render.render(write_still=True)
    print("Panchromium: saved", bpy.path.abspath(scene.render.filepath))
'''


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgb(h):
    """Hex colour (sRGB) to the linear values that Blender's Base Color input expects."""
    return [round(_srgb_to_linear(x), 4) for x in hex_to_rgb(h)]


@dataclass(frozen=True)
class FogLook:
    """The view's depth fog, as distances along the camera's view direction (Å from the camera).

    `colors` are the bottom and top of what it fades into: the background, or one colour of the user's own
    (`own`). Without a colour of its own, the fog fades into the studio sweep when there is one."""
    start: float
    end: float
    amount: float
    colors: tuple[str, str]
    own: bool = False


@dataclass(frozen=True)
class BlenderLook:
    """How the Blender scene is lit and framed, taken from the view.

    `camera` is None for a default three-quarter view; otherwise it has the keys position, focal, up
    (world vectors), parallel, scale (half the visible height, parallel projection), angle (vertical
    view angle in degrees), clip (near, far) and size (render width, height in pixels)."""
    lighting: Lighting
    background: tuple[str, str]               # bottom, top of the gradient the camera sees
    diffuse: float = 1.0                      # the style's diffuse: scales every light
    roughness: float = 0.5
    specular: float = 0.5                     # Principled specular level, 0.5 is plain plastic
    camera: dict | None = None
    shadows: bool = True                      # the view has no cast shadows; Blender's suns cast them
    softness: float = 8.0                     # the suns' size in degrees: soft shadow edges
    ellipse_color: str = _ELLIPSE_COLOR       # principal ellipses: the style's outline colour, as in the view
    material: Material | None = None          # the surface of all atoms and bonds; None: the style's finish
    match_view: bool = False                  # flat ambient, no bounces, no shadows: closer to the view
    text_color: str | None = None             # the style's text colour, for the legend's symbols
    line_color: str = _LINE_COLOR             # the view's line colour: polyhedron edges of the automatic colour
    outline: str | None = None                # the contour's colour around atoms and bonds, None for none
    outline_width: float = 0.0                # its thickness in Å
    outline_mode: str = "style"               # its colour: the style's, "gray" or "object" (a shade of the object's)
    outline_shade: float = 0.35               # gray: 0 black to 1 white; object: 0 black to 1 the object's colour
    fog: FogLook | None = None                # the view's depth fog, None when it is off

    @staticmethod
    def from_style(style: ViewStyle, lighting: Lighting | None = None, background: tuple[str, str] | None = None,
                   camera: dict | None = None, shadows: bool = True, material: Material | None = None,
                   match_view: bool = False, line_color: str | None = None) -> BlenderLook:
        return BlenderLook(lighting or style.lighting, background or style.background, style.diffuse,
                           style.roughness_like, round(min(max(style.specular, 0.0), 1.0), 3), camera, shadows,
                           ellipse_color=style.outline or _ELLIPSE_COLOR, material=material, match_view=match_view,
                           text_color=style.text_color,
                           line_color=line_color or (style.outline if style.shader == "pencil" and style.outline
                                                     else style.line_color),
                           outline=style.outline if style.outline and style.outline_width > 0 else None,
                           outline_width=style.outline_width, outline_mode=style.outline_mode,
                           outline_shade=style.outline_shade)


def _surface(m: Material | None) -> dict | None:
    return None if m is None else {k: v for k, v in m.to_dict().items() if k != "name"}


def _poly_finish(ps, color: str) -> dict | None:
    """The polyhedra's finish for the script; None for Flat, which keeps the style's finish."""
    pf = POLY_FINISHES.get(ps.finish)
    if pf is None or pf.name == "Flat":
        return None
    if not pf.glass:
        return {"glass": False, "surface": _surface(Material(pf.name, roughness=pf.roughness, coat=pf.coat))}
    edge = "#{:02x}{:02x}{:02x}".format(*(int(round(0.7 * c * 255)) for c in hex_to_rgb(color)))
    return {"glass": True, "tint": round(min(1.6 * ps.opacity, 1.0), 3), "roughness": pf.roughness,
            "coat": pf.coat, "ior": pf.ior, "edge_rgb": _rgb(edge)}


def _edge_data(es: polyedges.EdgeSet, edges: np.ndarray, pattern: str, radius: float, rgb: str,
               surface: dict | None) -> dict | None:
    """Edges for the script: bar segments, and one mesh of small balls: the dots, or a round joint on every
    corner where the bars meet, so they don't show open ends when the corner atoms are hidden."""
    if not len(edges):
        return None
    segs, _ = polyedges.pieces(es.points, edges, pattern, radius)
    centres, r = polyedges.corner_balls(es.points, edges, pattern, radius)
    m = polyedges.ball_mesh(centres, r, res=8).triangulate()
    return {"segments": segs.round(5).tolist(), "radius": round(radius, 5), "rgb": _rgb(rgb), "surface": surface,
            "dots": {"verts": m.points.round(5).tolist(), "faces": m.faces.reshape(-1, 4)[:, 1:].tolist()}
            if m.n_points else None}


def poly_edges_data(sc: Scene, st: Settings, g, color: str, look: BlenderLook) -> tuple[dict | None, dict | None]:
    """(front edges, back edges) of one polyhedron group, split as seen from the look's camera. Blender
    renders no bare lines, so lines become thin bars as thick as they look in the view."""
    ps = g.style
    es = render.poly_edge_set(sc, g.rule, g.centers, ps)
    if es is None or not ps.edges:
        return None, None
    tube = ps.edge_shape == "tube"
    radius = ps.edge_radius if tube else ps.edge_width * polyedges.LINE_TO_RADIUS
    surface = _surface(edge_surface(st, g.element, ps, look.material)) if tube else None
    rgb = polyedges.edge_color(ps, color)
    back = (polyedges.back_mask(es.normals, es.mids, es.pair, look.camera) if ps.back_edges != "same"
            else np.zeros(len(es.edges), bool))
    front = _edge_data(es, es.edges[~back], ps.edge_pattern, radius, rgb, surface)
    far = (_edge_data(es, es.edges[back], "dashed", radius * 0.8, rgb, surface)
           if ps.back_edges == "dashed" else None)
    return front, far


def camera_of(pl, long_side: int = 1920) -> dict:
    """The camera of a pyvista plotter, for BlenderLook. The render keeps the window's shape."""
    cam = pl.renderer.GetActiveCamera()
    w, h = pl.window_size
    if min(w, h) < 2:           # a window that was never shown has no size yet: use 4:3
        w, h = 4, 3
    k = long_side / max(w, h, 1)
    return {"position": list(cam.GetPosition()), "focal": list(cam.GetFocalPoint()), "up": list(cam.GetViewUp()),
            "parallel": bool(cam.GetParallelProjection()), "scale": cam.GetParallelScale(),
            "angle": cam.GetViewAngle(), "clip": list(cam.GetClippingRange()),
            "size": [max(round(w * k), 16), max(round(h * k), 16)],
            "window": [pl.render_window.GetSize()[i] / (pl.render_window.GetDPI() / 72) for i in (0, 1)]}


def look_data(look: BlenderLook) -> dict:
    """The look as the script reads it: linear colours, sun strengths and directions."""
    # A sun of strength pi lights a white surface facing it to full white, as a VTK light of intensity 1 does.
    lights = []
    for li in look.lighting.lights:
        d = np.asarray(li.position, float)
        n = np.linalg.norm(d)
        if n == 0 or li.intensity <= 0:
            continue
        lights.append({"dir": (d / n).round(6).tolist(), "rgb": _rgb(li.color),
                       "energy": round(math.pi * li.intensity * look.diffuse, 4)})
    return {"lights": lights, "ambient": round(look.lighting.ambient, 4), "ambient_rgb": [1.0, 1.0, 1.0],
            "background": [_rgb(look.background[0]), _rgb(look.background[1])], "roughness": look.roughness,
            "specular": look.specular, "camera": look.camera, "shadows": look.shadows, "softness": look.softness,
            "match": look.match_view,
            "outline": _outline_data(look), "fog": _fog_data(look.fog)}


def _fog_data(fog: FogLook | None) -> dict | None:
    if fog is None or fog.amount <= 0:
        return None
    return {"start": round(fog.start, 5), "end": round(max(fog.end, fog.start + 1e-3), 5),
            "amount": round(min(max(fog.amount, 0.0), 1.0), 4), "rgb": [_rgb(c) for c in fog.colors],
            "own": fog.own}


def _outline_data(look: BlenderLook) -> dict | None:
    """The contour for the script. Colours are linear; "dim" darkens a linear colour about as much as
    `outline_shade` darkens it on screen (sRGB), so a shade of the object looks the same in both."""
    if not look.outline:
        return None
    g = min(max(look.outline_shade, 0.0), 1.0)
    return {"rgb": _rgb(look.outline), "width": look.outline_width, "mode": look.outline_mode,
            "gray": [round(_srgb_to_linear(g), 5)] * 3, "dim": round(g ** 2.2, 5)}


def _right_handed(shapes: np.ndarray) -> np.ndarray:
    """Ellipsoid matrices with a positive determinant. An ellipsoid is the same with one axis flipped, and a
    mirrored object could turn its faces inside out in Blender."""
    shapes = shapes.copy()
    shapes[np.linalg.det(shapes) < 0, :, 2] *= -1
    return shapes


def ellipse_radius(st: Settings) -> float:
    """The tube radius of the principal ellipses in Å: the default for the view's default 1.4 px line,
    thicker or thinner in step with the line width chosen on the Model card."""
    return round(_ELLIPSE_RADIUS * st.ellipse_width / 1.4, 5)


def ellipse_atoms(sc: Scene, st: Settings) -> np.ndarray:
    """Indices of the atoms that get principal ellipses: visible anisotropic atoms in the ellipsoid model."""
    if st.model != "ellipsoid" or not st.principal_ellipses:
        return np.zeros(0, int)
    return np.flatnonzero(atom_drawn(sc, st) & is_anisotropic(sc.structure.u_cart[sc.atoms.origin]))


def export_bpy_script(sc: Scene, st: Settings, path: str | Path, look: BlenderLook | None = None,
                      settings: RenderSettings | None = None) -> None:
    """Write the script. Without a `look`, the retired Studio style's lights and a default camera are used;
    without `settings`, the quick test settings. Run with `-- --panchromium-render`, it renders and saves the PNG.

    Ball and stick, ellipsoids (principal ellipses as thin tubes) and space filling are built as drawn.
    Wireframe becomes ball and stick, since Blender does not render bare lines."""
    if st.model == "wireframe":
        st = replace(st, model="ball")
    look = look or BlenderLook.from_style(STUDIO)
    at, syms = sc.atoms, sc.atoms.symbols
    plain = ~sc.structure.partial[at.origin]
    shapes = _right_handed(atom_shapes(sc, st)).round(5) if st.model == "ellipsoid" else None
    looks, colors, mats = atom_looks(sc, st), atom_colors(sc, st), atom_materials(sc, st, look.material)
    shrink = poly_atom_scales(sc, st).round(4)
    drawn = atom_drawn(sc, st)
    # An atom with a look of its own, or shrunk by a polyhedron, is drawn with the others like it: "<element>.<n>".
    own: dict[tuple, str] = {}
    names = [str(el) if lk is None and k == 1 else
             own.setdefault((el, lk, k), f"{el}.{sum(o[0] == el for o in own) + 1}")
             for el, lk, k in zip(syms, looks, shrink.tolist())]
    atoms = {}
    for i in np.flatnonzero(plain & drawn):
        sty = st.atom_styles[syms[i]]
        if not sty.visible:
            continue
        d = atoms.get(names[i])
        if d is None:
            scale = (looks[i].scale if looks[i] is not None else 1.0) * shrink[i]
            d = atoms[names[i]] = {"pos": [], "radius": round(element_radius(st, syms[i]) * scale, 5),
                                   "rgb": _rgb(colors[i]), "surface": _surface(mats[i])}
            if shapes is not None:
                d["shape"] = []
        d["pos"].append(at.cart[i].round(5).tolist())
        if shapes is not None:
            d["shape"].append(shapes[i].tolist())
    partial = []
    for g in partial_groups(sc, st):
        idx = g.indices[drawn[g.indices]]
        if not len(idx):
            continue
        verts, faces, owner = sector_sphere(g.fractions, 48, 24)
        partial.append({"name": g.name, "verts": verts.round(5).tolist(), "faces": faces,
                        "face_part": [int(owner[f[0]]) for f in faces],
                        "parts": [{"name": p, "rgb": _rgb(c)} for p, c in zip(g.parts, g.colors)],
                        "pos": at.cart[idx].round(5).tolist(), "radius": g.radius, "alpha": g.opacity})
        if shapes is not None:
            partial[-1]["shape"] = shapes[idx].tolist()
        elif np.any(shrink[idx] != 1):        # shrunk by a polyhedron: each its own size
            partial[-1]["shape"] = (np.eye(3)[None] * (g.radius * shrink[idx])[:, None, None]).round(5).tolist()
    ellipses = {"atoms": [[at.cart[i].round(5).tolist(), shapes[i].tolist()] for i in ellipse_atoms(sc, st)],
                "radius": ellipse_radius(st), "lift": _ELLIPSE_LIFT, "rgb": _rgb(look.ellipse_color)}
    bonds = []
    bp = render.bond_pieces(sc, st)
    surfaces = render.piece_surfaces(sc, st, bp, look.material) if bp else []
    for r_i, a, b, (i, j), surf, n in (zip(bp.rule.tolist(), bp.start, bp.end, bp.atoms.tolist(), surfaces,
                                           bp.bond.tolist()) if bp else ()):
        r = st.bond_rules[r_i]
        # a bond of one colour is one cylinder and one material, and so is a two-tone bond between atoms of the
        # same colour and material; other two-tone bonds are two halves, each its atom's colour and, unless the
        # pair has a material of its own, its atom's material. A bond with its own material is named apart.
        name = f"bond_{r.a}-{r.b}" if r.color else (
            f"bond_{r.a}-{r.b}_{names[i]}" if r.material is not None else f"bond_{names[i]}")
        if st.bond_looks.get(sc.bond_key(n)) is not None:
            name += "_" + surf.name
        bonds.append({"a": a.round(5).tolist(), "b": b.round(5).tolist(), "r": r.radius,
                      "rgb": _rgb(r.color or colors[i]), "name": name, "surface": _surface(surf)})
    polys = {}
    for g in poly_groups(sc, st):
        ps, p = g.style, sc.polyhedra[g.rule]
        color = g.color
        finish = _poly_finish(ps, color)
        front, back = poly_edges_data(sc, st, g, color, look)
        polys[g.name] = {"verts": p.points.round(5).tolist(), "faces": render.poly_faces(sc, g.rule, g.centers),
                         "rgb": _rgb(color), "opacity": ps.opacity, "edges": front, "back_edges": back,
                         "finish": finish}
    cell = []
    if st.show_cell:
        m = render.dashed_cell_mesh(sc) if st.cell_style.shape == "dashed" else render.cell_mesh(sc)
        cell = [[m.points[a].round(5).tolist(), m.points[b].round(5).tolist()]
                for a, b in m.lines.reshape(-1, 3)[:, 1:]]
    axes = _axes_data(sc, st, look.camera) if st.show_axes else None
    legend = _legend_data(sc, st, look) if st.show_legend else None
    ctr = at.cart.mean(0) if len(at.cart) else np.zeros(3)
    rad = (float(np.linalg.norm(np.ptp(at.cart, axis=0)) / 2) if len(at.cart) else 0.0) or 5.0
    cs = st.cell_style
    cell_mesh = None
    if st.show_cell and cs.solid:      # the same bars and joints as the view draws
        m = render.solid_cell_mesh(sc, cs.shape, cs.radius, 24).triangulate()
        if cs.shape == "square":       # cover the corners, where Cycles shades the bars' doubled faces black
            m = pv.merge([m, render.square_cell_joints(sc, cs.radius)])
        cell_mesh = {"verts": m.points.round(5).tolist(), "faces": m.faces.reshape(-1, 4)[:, 1:].tolist(),
                     "smooth": cs.shape == "cylinder"}
    data = {"name": sc.structure.name, "atoms": atoms, "partial": partial, "ellipses": ellipses, "bonds": bonds, "polyhedra": polys, "cell": cell, "axes": axes, "legend": legend,
            "cell_radius": cs.radius if cs.solid else _LINE_RADIUS, "cell_square": cs.shape == "square",
            "cell_rgb": _rgb(cs.color or look.line_color), "cell_solid": cs.solid, "cell_mesh": cell_mesh,
            "cell_shadows": cs.shadows,
            "cell_surface": _surface(cs.material or look.material), "center": ctr.tolist(), "radius": rad,
            "surface": _surface(look.material), "look": look_data(look), "lamp_strength": LAMP_STRENGTH,
            "lamp_surface": LAMP_SURFACE, "lamp_hot": LAMP_HOT, "render": render_data(settings or RenderSettings())}
    script = _SCRIPT.replace("__FLAG__", RENDER_FLAG).replace("__DATA__", json.dumps(data))
    Path(path).write_text(script, encoding="utf-8")


def _mark_transparent_materials(path: str | Path) -> None:
    """VTK writes alpha but no alphaMode, and glTF treats a material without alphaMode as opaque."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    for m in doc.get("materials", []):
        if m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [0, 0, 0, 1])[3] < 1:
            m["alphaMode"] = "BLEND"
    Path(path).write_text(json.dumps(doc), encoding="utf-8")


def _axes_data(sc: Scene, st: Settings, camera: dict | None) -> dict:
    """The axes marker for the script: arrows and labels in marker units, and where it sits in the picture.

    Sizes are given as shares of the picture's short side, as they look in the window the view is in."""
    ax, lat = st.axes_style, sc.structure.lattice
    short = min(camera["window"]) if camera and "window" in camera else 600.0
    arrows = [{"verts": m.points.round(5).tolist(), "faces": m.faces.reshape(-1, 4)[:, 1:].tolist(), "rgb": _rgb(c)}
              for m, c in zip(render.axes_meshes(lat, ax, 24), ax.arrow_colors)]
    labels = ([{"tip": t.round(5).tolist(), "rgb": _rgb(c)}
               for t, c in zip(render.axes_directions(lat, ax), ax.arrow_colors)] if ax.labels else [])
    return {"arrows": arrows, "labels": labels, "x": ax.x, "y": ax.y, "size": ax.size / short, "reach": render.GIZMO_REACH,
            "label_size": ax.label_size / short, "label_gap": ax.label_gap / short,
            "font": render.label_font_file(ax.font_family, ax.bold, ax.italic) if ax.labels else None}


def _legend_data(sc: Scene, st: Settings, look: BlenderLook) -> dict | None:
    """The legend for the script: each element's name, colour and finish, and where and how big it sits.

    Sizes are given as shares of the picture's short side, as they look in the window the view is in."""
    entries = legend_entries(sc, st)
    if not entries:
        return None
    lg, camera = st.legend_style, look.camera
    short = min(camera["window"]) if camera and "window" in camera and min(camera["window"]) > 0 else 600.0
    bg = tuple(float(v) for v in (np.array(hex_to_rgb(look.background[0])) + hex_to_rgb(look.background[1])) / 2)
    return {"entries": [{"name": el, "rgb": _rgb(c), "surface": _surface(element_material(st, el, look.material))}
                        for el, c in entries],
            "x": lg.x, "y": lg.y, "ball_size": lg.ball_size / short, "label_size": lg.label_size / short,
            "label_gap": lg.label_gap / short, "spacing": lg.spacing / short, "horizontal": lg.horizontal,
            # each ball's centre from the legend's top left corner, laid out as in the view
            "offsets": [(dx / short, dy / short) for dx, dy in render.legend_offsets(lg, [el for el, _ in entries])],
            "text_rgb": _rgb(render.legend_text_color(lg, bg, look.text_color)),
            "font": render.label_font_file(lg.font_family, lg.bold, lg.italic)}


def export_gltf(sc: Scene, st: Settings, path: str | Path) -> None:
    import pyvista as pv
    pl = pv.Plotter(off_screen=True)
    for mesh in (render.atom_mesh(sc, st, 32), render.bond_mesh(sc, st, 24)):
        if mesh is not None:
            pl.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True)
    for mesh, opacity in render.partial_meshes(sc, st, 32):
        pl.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True, opacity=opacity)
    rings = render.ellipse_mesh(sc, st, lift=_ELLIPSE_LIFT, surface_res=None)
    if rings is not None:       # bare lines don't render in Blender or most glTF viewers: thin tubes instead
        pl.add_mesh(rings.tube(radius=ellipse_radius(st), n_sides=8), color=_ELLIPSE_COLOR, smooth_shading=True)
    for g in poly_groups(sc, st):
        ps = g.style
        m = render.polyhedra_mesh(sc, g.rule, g.centers)
        if m is None:
            continue
        color = g.color
        pl.add_mesh(m, color=color, opacity=ps.opacity)
        es = render.poly_edge_set(sc, g.rule, g.centers, ps) if ps.edges else None
        if es is not None:      # glTF has no camera, so every edge is drawn like the front ones; lines become bars
            radius = ps.edge_radius if ps.edge_shape == "tube" else _LINE_RADIUS * ps.edge_width / 1.5
            mesh = polyedges.edge_mesh(es.points, es.edges, "tube", ps.edge_pattern, radius)
            if mesh.n_points:
                pl.add_mesh(mesh, color=polyedges.edge_color(ps, color), smooth_shading=True)
    if st.show_cell:
        cs = st.cell_style
        mesh = (render.solid_cell_mesh(sc, cs.shape, cs.radius, 24) if cs.solid
                else (render.dashed_cell_mesh(sc) if cs.shape == "dashed" else render.cell_mesh(sc))
                .tube(radius=_LINE_RADIUS))
        pl.add_mesh(mesh, color=cs.color or _LINE_COLOR, smooth_shading=cs.shape != "square")
    pl.export_gltf(str(path))
    pl.close()
    _mark_transparent_materials(path)
