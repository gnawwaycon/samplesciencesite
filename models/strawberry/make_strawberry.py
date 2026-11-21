#!/usr/bin/env python3
"""Generate a 1-inch (25.4 mm) two-colour strawberry as a 3MF file.

Parts
  * Body  - red, the strawberry with small pockets where the seeds sit
  * Seeds - black, ~0.8 x 1.3 mm seeds that fill the pockets and stand
            0.3 mm proud of the surface

The two parts share their contact surfaces exactly (body = berry - seeds),
so a multi-material slicer sees two clean, non-overlapping volumes.

Print orientation: the flat calyx end sits on the bed and the tip points up,
which keeps every overhang under ~45 degrees, so no supports are needed.

Requires: numpy, manifold3d
Usage:    python make_strawberry.py [out.3mf] [--thumbnail thumb.png]
"""

import argparse
import math
import zipfile

import numpy as np
import manifold3d as mf

# ---------------------------------------------------------------- dimensions
H = 25.4            # total height, mm (1 inch)
R = 11.0            # max radius, mm (22 mm wide)
S_SHOULDER = 0.28   # fraction of height where the berry is widest
K_TOP = 0.66        # sets flat-top radius: r_top = R*sqrt(1-K^2) ~ 8.3 mm
TIP_P, TIP_Q = 1.7, 0.70   # taper shape toward the tip
LOBE = 0.02         # subtle 3-lobe irregularity

SEED_LONG = 0.70    # semi-axis along the berry (toward the tip), mm
SEED_WIDE = 0.45    # semi-axis around the berry, mm
SEED_DEEP = 0.50    # semi-axis into the berry, mm
SEED_SINK = 0.20    # seed centre sits this far below the surface, mm
SEED_SPACING = 3.0  # target centre-to-centre spacing, mm
SEED_S_RANGE = (0.07, 0.95)  # keep seeds off the bed edge and the very tip

RED = "#C8102EFF"
BLACK = "#111111FF"


# ------------------------------------------------------------------ profile
def radius_profile(s):
    """Radius as a function of s = z/H (0 = flat top on bed, 1 = tip)."""
    s = np.asarray(s, dtype=float)
    r = np.empty_like(s)
    top = s <= S_SHOULDER
    u = (S_SHOULDER - s[top]) / S_SHOULDER
    r[top] = R * np.sqrt(1.0 - (K_TOP * u) ** 2)
    u = np.clip((s[~top] - S_SHOULDER) / (1.0 - S_SHOULDER), 0.0, 1.0)
    r[~top] = R * np.clip(1.0 - u ** TIP_P, 0.0, None) ** TIP_Q
    return r


def surface(s, theta):
    """Point on the berry surface (vectorised)."""
    s = np.asarray(s, dtype=float)
    theta = np.asarray(theta, dtype=float)
    r = radius_profile(s) * (1.0 + LOBE * np.cos(3.0 * theta + 0.4))
    return np.stack([r * np.cos(theta), r * np.sin(theta), s * H], axis=-1)


def profile_samples(step=0.15):
    """s-values spaced evenly by arc length along the profile curve."""
    s_dense = np.linspace(0.0, 1.0, 20001)
    r = radius_profile(s_dense)
    z = s_dense * H
    seg = np.hypot(np.diff(r), np.diff(z))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(arc[-1] / step), 50)
    return np.interp(np.linspace(0.0, arc[-1], n + 1), arc, s_dense)


# -------------------------------------------------------------------- body
def build_body(n_theta=144):
    s_vals = profile_samples()
    s_rings = s_vals[:-1]                      # last sample is the tip apex
    thetas = np.linspace(0.0, 2 * math.pi, n_theta, endpoint=False)
    ss, tt = np.meshgrid(s_rings, thetas, indexing="ij")
    ring_pts = surface(ss, tt).reshape(-1, 3)
    n_rings = len(s_rings)

    verts = [ring_pts, [[0.0, 0.0, 0.0]], [[0.0, 0.0, H]]]
    verts = np.vstack(verts)
    top_c = n_rings * n_theta
    tip_c = top_c + 1

    def vid(i, j):
        return i * n_theta + (j % n_theta)

    tris = []
    # flat top (on the bed) - normal points -Z
    for j in range(n_theta):
        tris.append((top_c, vid(0, j + 1), vid(0, j)))
    # side wall - outward normals
    for i in range(n_rings - 1):
        for j in range(n_theta):
            a, b = vid(i, j), vid(i, j + 1)
            c, d = vid(i + 1, j), vid(i + 1, j + 1)
            tris.append((a, b, d))
            tris.append((a, d, c))
    # tip apex
    last = n_rings - 1
    for j in range(n_theta):
        tris.append((vid(last, j), vid(last, j + 1), tip_c))
    return verts, np.array(tris, dtype=np.int64)


# ------------------------------------------------------------------- seeds
def seed_positions():
    """Phyllotaxis (golden-angle) layout, uniform by surface area."""
    s_dense = np.linspace(0.0, 1.0, 20001)
    r = radius_profile(s_dense)
    z = s_dense * H
    dA = 2 * math.pi * 0.5 * (r[1:] + r[:-1]) * np.hypot(np.diff(r), np.diff(z))
    area = np.concatenate([[0.0], np.cumsum(dA)])
    lo, hi = np.interp(SEED_S_RANGE, s_dense, area)
    n = int(round((hi - lo) / (SEED_SPACING ** 2 * math.sqrt(3) / 2)))
    golden = math.pi * (3.0 - math.sqrt(5.0))
    k = np.arange(n)
    a_k = lo + (k + 0.5) / n * (hi - lo)
    s_k = np.interp(a_k, area, s_dense)
    th_k = (k * golden) % (2 * math.pi)
    return s_k, th_k


def seed_frame(s, th, eps=1e-5):
    p = surface(s, th)
    ps = (surface(s + eps, th) - surface(s - eps, th)) / (2 * eps)
    pt = (surface(s, th + eps) - surface(s, th - eps)) / (2 * eps)
    n = np.cross(pt, ps)
    n /= np.linalg.norm(n)
    radial = np.array([p[0], p[1], 0.0])
    if np.dot(n, radial) < 0:
        n = -n
    t1 = ps / np.linalg.norm(ps)              # along the berry, toward tip
    t1 = t1 - np.dot(t1, n) * n
    t1 /= np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return p, n, t1, t2


def unit_sphere(n_lon=12, n_lat=8):
    verts = [[0, 0, -1]]
    for i in range(1, n_lat):
        phi = -math.pi / 2 + math.pi * i / n_lat
        for j in range(n_lon):
            lam = 2 * math.pi * j / n_lon
            verts.append([math.cos(phi) * math.cos(lam),
                          math.cos(phi) * math.sin(lam),
                          math.sin(phi)])
    verts.append([0, 0, 1])
    verts = np.array(verts)
    bot, top = 0, len(verts) - 1

    def vid(i, j):  # i: latitude ring 0..n_lat-2
        return 1 + i * n_lon + (j % n_lon)

    tris = []
    for j in range(n_lon):
        tris.append((bot, vid(0, j + 1), vid(0, j)))
    for i in range(n_lat - 2):
        for j in range(n_lon):
            a, b = vid(i, j), vid(i, j + 1)
            c, d = vid(i + 1, j), vid(i + 1, j + 1)
            tris.append((a, b, d))
            tris.append((a, d, c))
    for j in range(n_lon):
        tris.append((vid(n_lat - 2, j), vid(n_lat - 2, j + 1), top))
    return verts, np.array(tris, dtype=np.int64)


def build_seeds(rng):
    sv, st = unit_sphere()
    seeds = []
    centres = []
    for s, th in zip(*seed_positions()):
        p, n, t1, t2 = seed_frame(s, th)
        # small random twist so the pattern looks natural
        a = math.radians(rng.uniform(-10, 10))
        t1, t2 = math.cos(a) * t1 + math.sin(a) * t2, -math.sin(a) * t1 + math.cos(a) * t2
        c = p - n * SEED_SINK
        basis = np.stack([t1 * SEED_LONG, t2 * SEED_WIDE, n * SEED_DEEP])
        v = sv @ basis + c
        if v[:, 2].min() < 0.4:               # keep seeds clear of the bed
            continue
        seeds.append(to_manifold(v, st))
        centres.append(p)
    return seeds, np.array(centres)


# ----------------------------------------------------------------- helpers
def to_manifold(verts, tris):
    mesh = mf.Mesh(vert_properties=np.asarray(verts, dtype=np.float32),
                   tri_verts=np.asarray(tris, dtype=np.uint32))
    m = mf.Manifold(mesh)
    if m.status() != mf.Error.NoError:
        raise RuntimeError(f"bad mesh: {m.status()}")
    return m


def from_manifold(m):
    mesh = m.to_mesh()
    return np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)


def mesh_xml(verts, tris):
    out = ["<mesh><vertices>"]
    out += [f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in verts]
    out.append("</vertices><triangles>")
    out += [f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in tris]
    out.append("</triangles></mesh>")
    return "\n".join(out)


def write_3mf(path, body, seeds, thumbnail=None):
    model = f"""<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
<metadata name="Title">Strawberry 1 inch</metadata>
<metadata name="Description">25.4 mm strawberry: red body, black seeds. Print flat end down, tip up.</metadata>
<metadata name="Application">make_strawberry.py</metadata>
<resources>
<basematerials id="1">
<base name="Strawberry Red" displaycolor="{RED}"/>
<base name="Seed Black" displaycolor="{BLACK}"/>
</basematerials>
<object id="2" type="model" name="Body (red)" pid="1" pindex="0">
{mesh_xml(*body)}
</object>
<object id="3" type="model" name="Seeds (black)" pid="1" pindex="1">
{mesh_xml(*seeds)}
</object>
<object id="4" type="model" name="Strawberry">
<components>
<component objectid="2"/>
<component objectid="3"/>
</components>
</object>
</resources>
<build>
<item objectid="4"/>
</build>
</model>
"""
    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
<Default Extension="png" ContentType="image/png"/>
</Types>
"""
    thumb_rel = ('<Relationship Target="/Metadata/thumbnail.png" Id="rel1" '
                 'Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/thumbnail"/>\n'
                 if thumbnail else "")
    rels = f"""<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
{thumb_rel}</Relationships>
"""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)
        if thumbnail:
            z.write(thumbnail, "Metadata/thumbnail.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="strawberry_1in.3mf")
    ap.add_argument("--thumbnail")
    args = ap.parse_args()

    rng = np.random.default_rng(7)
    berry = to_manifold(*build_body())
    seed_list, centres = build_seeds(rng)
    seeds = mf.Manifold.batch_boolean(seed_list, mf.OpType.Add)
    body = berry - seeds

    bv, bt = from_manifold(body)
    sv, st = from_manifold(seeds)
    write_3mf(args.out, (bv, bt), (sv, st), args.thumbnail)

    d = np.linalg.norm(centres[:, None] - centres[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    print(f"wrote {args.out}")
    print(f"  body : {len(bt):6d} tris, volume {body.volume():8.1f} mm^3, genus {body.genus()}")
    print(f"  seeds: {len(st):6d} tris, volume {seeds.volume():8.1f} mm^3, "
          f"{len(seed_list)} seeds, min spacing {d.min():.2f} mm")
    lo = np.minimum(bv.min(0), sv.min(0))
    hi = np.maximum(bv.max(0), sv.max(0))
    print(f"  size : {hi[0]-lo[0]:.2f} x {hi[1]-lo[1]:.2f} x {hi[2]-lo[2]:.2f} mm")


if __name__ == "__main__":
    main()
