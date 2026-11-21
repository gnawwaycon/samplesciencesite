#!/usr/bin/env python3
"""Generate a two-part cake decorating turntable as 3MF files.

    cake_stand_top.3mf   - 230 mm turntable plate (print deck-down, as saved)
    cake_stand_base.3mf  - pedestal base with centre pivot (print as saved)

How it works
  The plate's centre hub sits on the base's centre post and is located by a
  14 mm pin, so it spins on a small-radius bearing face (easy to turn, no
  hardware). A ring under the plate hangs just above a matching track on top
  of the base shell, so if you lean on the edge the plate only tips ~0.6 deg
  before it is supported. Cake surface sits 60 mm above the table.

Sized for an 8" (203 mm) cake on a cake board; an engraved 8" ring on the
top surface helps you centre it. Designed to print both parts in under
3 hours on a Bambu Lab X2D (0.4 mm nozzle, PLA, "0.24mm Standard" profile):
estimated ~1h10m (top) + ~1h01m (base) before printer start-up time.

Requires: numpy, manifold3d
"""

import argparse
import math
import zipfile

import numpy as np
import manifold3d as mf

SEG = 256  # circular resolution

# ------------------------------------------------------------- top plate --
PLATE_R = 115.0        # 230 mm plate
DECK = 0.92            # deck thickness (0.20 first layer + 3 x 0.24)
LINE2 = 0.84           # wall that slices to exactly 2 extrusion lines
LINE4 = 1.62           # wall that slices to exactly 4 extrusion lines
LIP_W, LIP_H = LINE2, 3.5            # stiffening edge lip below the deck
RIM_R, RIM_W, RIM_H = 76.0, LINE4, 6.0  # anti-tip ring above base track
HUB_R, HUB_H = 20.0, 10.0        # centre hub (bearing face at its end)
SOCKET_R, SOCKET_D = 7.3, 8.0    # pin socket (0.3 mm radial clearance)
RIB_N, RIB_W = 16, LINE2         # radial ribs
GUIDE_D, GUIDE_W, GUIDE_DEPTH = 203.2, 0.8, 0.3  # engraved 8" centring ring

# ------------------------------------------------------------------ base --
TOTAL_H = 60.0         # cake surface height above the table
GAP = 0.8              # clearance between plate ring and base track
PIN_R, PIN_H = 7.0, 6.5
POST_R, POST_WALL = 18.0, LINE4
FOOT_R = 94.0          # shell radius at the table
SHELL_T = LINE2        # shell wall, horizontal thickness
TRACK_IN, TRACK_OUT = RIM_R - 2.5, RIM_R + 2.5  # flat track on top of shell
SPOKE_N, SPOKE_W = 6, LINE2
SPOKE_H_POST, SPOKE_H_SHELL = 16.0, 8.0


def rev(poly):
    """Revolve an (r, z) polygon around the Z axis."""
    return mf.Manifold.revolve(mf.CrossSection([poly]), SEG)


def ring(r_in, r_out, z0, z1):
    return rev([(r_in, z0), (r_out, z0), (r_out, z1), (r_in, z1)])


def radial_web(profile, width, n, phase=0.0):
    """n radial plates whose (r, z) outline is `profile`, `width` thick."""
    web = mf.Manifold.extrude(mf.CrossSection([profile]), width)  # in XY, along Z
    web = web.rotate((90.0, 0.0, 0.0)).translate((0.0, width / 2, 0.0))
    return mf.Manifold.batch_boolean(
        [web.rotate((0.0, 0.0, phase + 360.0 * i / n)) for i in range(n)], mf.OpType.Add)


# ----------------------------------------------------------------- parts --
def build_top():
    """Plate in print orientation: deck on the bed (z = 0), ribs pointing up."""
    deck = ring(0.0, PLATE_R, 0.0, DECK)
    lip = ring(PLATE_R - LIP_W, PLATE_R, 0.0, DECK + LIP_H)
    rim = ring(RIM_R - RIM_W / 2, RIM_R + RIM_W / 2, 0.0, DECK + RIM_H)
    hub = ring(0.0, HUB_R, 0.0, DECK + HUB_H)

    def rib_h(r):  # rib height above the deck, tapering hub -> rim -> lip
        if r <= RIM_R:
            return HUB_H + (RIM_H - HUB_H) * (r - HUB_R) / (RIM_R - HUB_R)
        return RIM_H + (LIP_H - RIM_H) * (r - RIM_R) / (PLATE_R - LIP_W / 2 - RIM_R)

    r0, r1 = HUB_R - 1.0, PLATE_R - 0.5
    ribs = radial_web([(r0, 0.0), (r1, 0.0), (r1, DECK + rib_h(r1)),
                       (RIM_R, DECK + RIM_H), (r0, DECK + HUB_H)], RIB_W, RIB_N)

    top = mf.Manifold.batch_boolean([deck, lip, rim, hub, ribs], mf.OpType.Add)

    # pin socket with a 1 mm lead-in chamfer at the opening
    zt = DECK + HUB_H
    socket = rev([(0.0, zt - SOCKET_D), (SOCKET_R, zt - SOCKET_D),
                  (SOCKET_R, zt - 1.0), (SOCKET_R + 1.0, zt + 0.01), (0.0, zt + 0.01)])
    guide = ring(GUIDE_D / 2 - GUIDE_W / 2, GUIDE_D / 2 + GUIDE_W / 2, -0.01, GUIDE_DEPTH)
    return top - socket - guide


def build_base():
    hp = TOTAL_H - DECK - HUB_H          # bearing face height
    hs = TOTAL_H - DECK - RIM_H - GAP    # track height
    # conical shell: outer line FOOT_R@0 -> TRACK_OUT@hs, inner offset SHELL_T
    slope = (FOOT_R - TRACK_OUT) / hs
    dr = SHELL_T                                # horizontal wall thickness
    def r_in(z):                                 # shell inner surface radius
        return FOOT_R - dr - slope * z
    d = (r_in(hs - 2.0) - TRACK_IN) / (1.0 - slope)  # 45-degree lead into track
    z_ch, r_ch = hs - 2.0 - d, TRACK_IN + d
    shell = rev([(r_in(0.0), 0.0), (FOOT_R, 0.0),
                 (TRACK_OUT, hs), (TRACK_IN, hs), (TRACK_IN, hs - 2.0), (r_ch, z_ch)])

    post = rev([(0.0, 0.0), (POST_R + 6.0, 0.0), (POST_R + 6.0, 0.6),
                (POST_R, 6.6), (POST_R, hp), (PIN_R, hp),
                (PIN_R, hp + PIN_H - 1.0), (PIN_R - 1.0, hp + PIN_H), (0.0, hp + PIN_H)])
    core = POST_R - POST_WALL                   # hollow core, 45-degree roof
    post = post - rev([(0.0, -0.01), (core, -0.01), (core, hp - 6.0 - core),
                       (0.0, hp - 6.0)])

    spokes = radial_web([(POST_R - 1.0, 0.0), (r_in(0.0) + SHELL_T / 2, 0.0),
                         (r_in(SPOKE_H_SHELL) + SHELL_T / 2, SPOKE_H_SHELL),
                         (POST_R - 1.0, SPOKE_H_POST)],
                        SPOKE_W, SPOKE_N, phase=15.0)
    return mf.Manifold.batch_boolean([shell, post, spokes], mf.OpType.Add)


# ------------------------------------------------------------------- 3MF --
def write_3mf(path, man, name, at=(128.0, 128.0), colour="#E8E4DCFF"):
    mesh = man.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    t = np.asarray(mesh.tri_verts)
    vx = "\n".join(f'<vertex x="{a:.4f}" y="{b:.4f}" z="{c:.4f}"/>' for a, b, c in v)
    tx = "\n".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in t)
    model = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
<metadata name="Title">{name}</metadata>
<metadata name="Application">make_cake_stand.py</metadata>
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


def write_stl(path, man):
    mesh = man.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32)
    t = np.asarray(mesh.tri_verts)
    tri = v[t]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"cake stand".ljust(80, b" "))
        f.write(np.uint32(len(t)).tobytes())
        f.write(rec.tobytes())


def report(name, m):
    lo, hi = m.bounding_box()[:3], m.bounding_box()[3:]
    print(f"{name:5s} {hi[0]-lo[0]:6.1f} x {hi[1]-lo[1]:6.1f} x {hi[2]-lo[2]:5.1f} mm  "
          f"volume {m.volume()/1000:6.1f} cm^3  tris {m.num_tri()}  genus {m.genus()}  "
          f"status {m.status().name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--stl", action="store_true", help="also write STLs")
    a = ap.parse_args()
    top, base = build_top(), build_base()
    report("top", top)
    report("base", base)
    # X2D: the right nozzle only reaches X >= 20.5 mm, so shift the 230 mm
    # plate right (spans X 23..253) so it prints from either nozzle.
    write_3mf(f"{a.outdir}/cake_stand_top.3mf", top, "Cake stand top (print deck-down)",
              at=(138.0, 128.0))
    write_3mf(f"{a.outdir}/cake_stand_base.3mf", base, "Cake stand base")
    if a.stl:
        write_stl(f"{a.outdir}/cake_stand_top.stl", top)
        write_stl(f"{a.outdir}/cake_stand_base.stl", base)


if __name__ == "__main__":
    main()
