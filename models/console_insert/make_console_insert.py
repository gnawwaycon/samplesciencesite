#!/usr/bin/env python3
"""Re-divide the Tesla Model 3/Y (pre-2021) console storage bin.

Starts from jknutter's "Tesla Model 3 & Y Console storage bin (Pre 2021)"
(MakerWorld, CC BY-NC-SA, itself a remix of Printables model 430572) and
keeps every exterior surface unchanged: tapered walls, top rim with ears,
lowered front rim and the diamond vent pattern. Only the inside is rebuilt.

New layout (looking down, +y toward the tall rim with the ears):

    back  +-------------------------------------------------------------+
          |                 TRASH POCKET  (lift-out bin)                |
          +--------------+--------------+--------+----------------------+
          |  Warby Parker|   Ray-Ban    | Pebble | floss                |
          |  (deep cell) |              | mouse  | (raised floor)       |
    front +--------------+--------------+--------+----------------------+
              -x                                                  +x

  * Glasses stand on end (folded, hinge down), like the original design.
  * The mouse stands on end on a raised floor; the walls beside it stop
    lower than the mouse so you can pinch its top 20 mm.
  * The floss sits on a raised floor in the tapered cell by the right wall.
  * The whole back half is one pocket for a separately printed trash bin.
  * Under the mouse and floss shelves the insert is hollow. A little tree
    guardian (tree_guardian.py) stands in there holding both shelves up:
    its left hand and head sprout press on the mouse shelf, and its right
    arm reaches through an arched doorway and up to the floss shelf. Arched
    windows in the trash pocket's front wall show it when the bin is out.

Outputs (print both upright, as saved):
    console_insert.3mf     the modified insert
    console_trash_bin.3mf  the lift-out trash bin

Usage: python make_console_insert.py ORIGINAL.3mf [--outdir DIR]
Requires numpy, scipy, scikit-image and manifold3d.
"""

import argparse
import re
import zipfile

import numpy as np
import manifold3d as mf

import tree_guardian

# ---- original geometry (measured from the source model) -------------------
FLOOR_Z = 2.0          # top of the original 2 mm floor
WALL = 2.0             # original outer wall thickness
FILL_TOP = 150.0       # dividers end here (same as the original)
FRONT_Y = -60.42       # inner face of the front wall (approx., for layout)

# ---- new layout (model coordinates, mm) ------------------------------------
DIV = 2.0              # divider thickness (matches the original's dividers)
STRIP_BACK = 1.4       # front row is FRONT_Y .. 1.4  (62 mm deep)
D1 = (-24.0, -22.0)    # Warby | Ray-Ban
D2 = (19.5, 21.5)      # Ray-Ban | mouse    (41.5 mm Ray-Ban cell)
D3 = (50.5, 52.5)      # mouse | floss      (29 mm mouse cell)
MOUSE_FLOOR = 51.0     # 107 mm mouse -> top at 158 (front rim is 160)
FLOSS_FLOOR = 83.0     # ~55 mm dispenser -> top at ~138
LOW_DIV_TOP = 138.0    # dividers beside the mouse stop here (finger room)

# ---- tree guardian in the hollow space under the mouse and floss shelves ----
SHELF = 2.0            # shelf thickness left over the hollow pockets
GUARD_X, GUARD_Y = 36.0, -29.5   # where the guardian stands (trunk centre)
ARM_X = 60.0           # its right arm's upright branch, in the floss pocket
DOOR = dict(y_half=7.0, z0=14.0, z1=34.0)             # arch in the mouse|floss wall
WINDOWS = ((24.0, 48.0, 5.0, 35.0), (55.0, 64.0, 8.0, 70.0))   # x0, x1, z0, z1

# ---- trash bin -------------------------------------------------------------
BIN_GAP = 0.6          # side clearance to the pocket
BIN_FLOOR_GAP = 0.5
BIN_WALL = 1.6
BIN_TOP = 168.5        # insert's back rim is at 170.8
BIN_CORNER_R = 3.0
GRIP = dict(x=-24.0, z=158.5, w=56.0, h=11.0)  # finger slot in the bin's front


# ---------------------------------------------------------------------------
def load_original(path):
    """Return (vertices, triangles) of the mesh in the source 3MF, z >= 0."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".model")]
        best = max(names, key=lambda n: z.getinfo(n).file_size)
        s = z.read(best).decode("utf-8")
    v = np.array(re.findall(r'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"', s), float)
    t = np.array(re.findall(r'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"', s), np.int64)
    v[:, 2] -= v[:, 2].min()
    return v, t


def manifold_from(v, t):
    m = mf.Manifold(mf.Mesh(vert_properties=np.asarray(v, np.float32),
                            tri_verts=np.asarray(t, np.uint32)))
    if m.status() != mf.Error.NoError:
        raise RuntimeError(m.status())
    return m


def slab(cs, z, h=0.01):
    return mf.Manifold.extrude(cs, h).translate((0, 0, z))


def loft(cs0, z0, cs1, z1):
    """Convex loft between two convex cross-sections."""
    return mf.Manifold.batch_hull([slab(cs0, z0), slab(cs1, z1 - 0.01)])


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def pointed_arch(u0, u1, z0, z1):
    """Arch outline in the (u, z) plane: sides at u0 and u1 up to z1, then
    45-degree slopes to an apex, so it prints without support."""
    uc, h = (u0 + u1) / 2, (u1 - u0) / 2
    return mf.CrossSection([[(u0, z0), (u1, z0), (u1, z1), (uc, z1 + h), (u0, z1)]])


def arch_hole(u0, u1, z0, z1, t0, t1, along):
    """Arch-shaped prism through a wall: `along` "y" means u is x and the
    prism spans y t0..t1; "x" means u is y and it spans x t0..t1."""
    m = mf.Manifold.extrude(pointed_arch(u0, u1, z0, z1), t1 - t0).rotate((90, 0, 0))
    if along == "y":                                   # (u, z, t) -> (u, -t, z)
        return m.translate((0, t1, 0))
    return m.rotate((0, 0, 90)).translate((t0, 0, 0))  # -> (t, u, z)


def vaulted(x0, x1, y0, y1, z0, z1, c0, c1):
    """Box whose ceiling edges at x0 / x1 are 45-degree chamfers c0 / c1."""
    return mf.Manifold.batch_hull([box(x0, x1, y0, y1, z0, z1 - max(c0, c1)),
                                   box(x0 + c0, x1 - c1, y0, y1, z1 - 0.01, z1)])


def inner_section(orig, z):
    """Inner wall outline at height z (outer convex outline minus the wall)."""
    return orig.slice(z).hull().offset(-WALL, mf.JoinType.Round, circular_segments=64)


def build(orig):
    in_bot = inner_section(orig, FLOOR_Z + 0.05)
    in_top = inner_section(orig, FILL_TOP - 0.05)
    cavity = loft(in_bot, FLOOR_Z, in_top, FILL_TOP)          # inside the walls

    # 1) fill the whole interior, absorbing the old dividers and blocks
    solid = orig + cavity

    # 2) carve the new compartments (limited to the interior)
    big = 500.0
    yf, yb = -big, STRIP_BACK
    cuts = [
        box(-big, D1[0], yf, yb, FLOOR_Z, FILL_TOP + 1),          # Warby Parker
        box(D1[1], D2[0], yf, yb, FLOOR_Z, FILL_TOP + 1),         # Ray-Ban
        box(D2[1], D3[0], yf, yb, MOUSE_FLOOR, FILL_TOP + 1),     # mouse
        box(D3[1], big, yf, yb, FLOSS_FLOOR, FILL_TOP + 1),       # floss
        box(D2[0], D3[1], yf, yb, LOW_DIV_TOP, FILL_TOP + 1),     # finger room
        box(-big, big, STRIP_BACK + DIV, big, FLOOR_Z, FILL_TOP + 1),  # trash
    ]
    cut = mf.Manifold.batch_boolean(cuts, mf.OpType.Add) ^ cavity
    insert = solid - cut

    # 3) hollow out the space under the mouse and floss shelves, open a
    #    doorway between the two pockets and windows into the trash pocket,
    #    then stand the tree guardian in there holding both shelves up
    zc_m, zc_f = MOUSE_FLOOR - SHELF, FLOSS_FLOOR - SHELF
    yw0, yw1 = STRIP_BACK - 0.4, STRIP_BACK + DIV + 0.4
    hollow = [
        vaulted(D2[1], D3[0], yf, STRIP_BACK, FLOOR_Z, zc_m, 4.0, 4.0),  # under mouse
        vaulted(D3[1], big, yf, STRIP_BACK, FLOOR_Z, zc_f, 3.0, 0.0),    # under floss
        arch_hole(GUARD_Y - DOOR["y_half"], GUARD_Y + DOOR["y_half"], DOOR["z0"],
                  DOOR["z1"], D3[0] - 0.5, D3[1] + 0.5, "x"),
    ] + [arch_hole(x0, x1, z0, z1, yw0, yw1, "y") for x0, x1, z0, z1 in WINDOWS]
    insert = insert - (mf.Manifold.batch_boolean(hollow, mf.OpType.Add) ^ cavity)

    figure = tree_guardian.make(GUARD_X, GUARD_Y, FLOOR_Z, zc_m, zc_f, ARM_X)[0]
    floor = mf.Manifold.extrude(in_bot, FLOOR_Z - 0.4).translate((0, 0, 0.5))
    room = (box(D2[1], D3[1], yf, STRIP_BACK, 0.0, zc_m + 1.0)
            + box(D3[0], big, yf, STRIP_BACK, 0.0, zc_f + 1.0)) ^ (cavity + floor)
    insert = insert + (figure ^ room)

    # 4) lift-out trash bin, following the pocket's tapered walls
    def pocket(cs):
        half = mf.CrossSection.square((2 * big, big)).translate((-big, STRIP_BACK + DIV))
        return cs ^ half

    # Above FILL_TOP the original rim is untouched (rounder corners, walls go
    # straight above ~160), so take the free space it actually leaves there.
    def free_space(z):
        s = orig.slice(z)
        return s.hull() - s

    rim_free = free_space(FILL_TOP + 0.05)
    for z in np.arange(FILL_TOP + 1.0, BIN_TOP + 0.5, 1.0):
        rim_free = rim_free ^ free_space(float(z))
    r = BIN_CORNER_R

    def rounded(cs, d):
        return cs.offset(-(d + r), mf.JoinType.Round).offset(r, mf.JoinType.Round,
                                                             circular_segments=48)

    pb = pocket(in_bot)                       # pocket at the floor
    pt = pocket(rim_free).hull()              # fits everywhere above FILL_TOP
    z0 = FLOOR_Z + BIN_FLOOR_GAP

    def shell_solid(d, zb, ztop):
        lower = loft(rounded(pb, d), zb, rounded(pt, d), FILL_TOP)
        upper = mf.Manifold.extrude(rounded(pt, d), ztop - FILL_TOP).translate((0, 0, FILL_TOP))
        return lower + upper

    outer = shell_solid(BIN_GAP, z0, BIN_TOP)
    inner = shell_solid(BIN_GAP + BIN_WALL, z0 + BIN_WALL, BIN_TOP + 1)
    trash = outer - inner
    g = GRIP
    slot = mf.Manifold.extrude(
        mf.CrossSection.square((g["w"] - g["h"], g["h"]), center=True)
        + mf.CrossSection.circle(g["h"] / 2, 48).translate(((g["w"] - g["h"]) / 2, 0))
        + mf.CrossSection.circle(g["h"] / 2, 48).translate((-(g["w"] - g["h"]) / 2, 0)),
        40.0).rotate((-90, 0, 0)).translate((g["x"], STRIP_BACK - 10, g["z"]))
    trash = trash - slot
    return insert, trash, cavity


# ---------------------------------------------------------------------------
def write_3mf(path, man, name, at, colour):
    mesh = man.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    t = np.asarray(mesh.tri_verts)
    lo = v.min(0)
    v = v - [0, 0, lo[2]]
    vx = "\n".join(f'<vertex x="{a:.4f}" y="{b:.4f}" z="{c:.4f}"/>' for a, b, c in v)
    tx = "\n".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in t)
    model = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
<metadata name="Title">{name}</metadata>
<metadata name="Designer">Remix of jknutter's Tesla Model 3 &amp; Y Console storage bin (Pre 2021)</metadata>
<metadata name="LicenseTerms">CC BY-NC-SA 4.0 (remix of jknutter, MakerWorld; original Printables 430572)</metadata>
<metadata name="Application">make_console_insert.py</metadata>
<resources>
<basematerials id="1"><base name="PLA" displaycolor="{colour}"/></basematerials>
<object id="2" type="model" name="{name}" pid="1" pindex="0">
<mesh><vertices>
{vx}
</vertices><triangles>
{tx}
</triangles></mesh>
</object>
</resources>
<build><item objectid="2" transform="1 0 0 0 1 0 0 0 1 {at[0]:g} {at[1]:g} 0"/></build>
</model>
"""
    ct = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""
    rels = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("original")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    orig = manifold_from(*load_original(a.original))
    insert, trash, _ = build(orig)
    for n, m in (("insert", insert), ("trash", trash)):
        b = m.bounding_box()
        print(f"{n:6s} {b[3]-b[0]:6.1f} x {b[4]-b[1]:6.1f} x {b[5]-b[2]:6.1f} mm  "
              f"vol {m.volume()/1000:6.1f} cm3  genus {m.genus()}  {m.status().name}")
    write_3mf(f"{a.outdir}/console_insert.3mf", insert, "Console insert", (128, 128), "#9DB4CFFF")
    write_3mf(f"{a.outdir}/console_trash_bin.3mf", trash, "Console trash bin", (128, 128), "#E7B07AFF")


if __name__ == "__main__":
    main()
