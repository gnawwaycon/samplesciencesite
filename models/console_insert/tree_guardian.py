#!/usr/bin/env python3
"""An original little tree guardian that holds up the console insert's
mouse and floss shelves.

The figure is built as a signed-distance field on a 0.3 mm voxel grid:
a bark-textured stump body standing on four roots, a round head with knot-hole
eyes, a nose and a smile, three leafy sprouts on top, and two branch arms
with twig fingers. The left hand and the centre sprout press against the
underside of the mouse shelf. The right arm reaches sideways through an
arched doorway in the wall, then straight up the floss cell to that shelf.

The figure sits in a closed pocket of the insert, so it cannot have
supports. Before meshing, every layer is grown to cover the layer above it
shrunk by one voxel (a top-down 45 degree fill). That turns each overhang
into a 45 degree slope a printer can build. Root flares and the undersides
of the nose, brows and leaves get these slopes.

Requires numpy, scipy, scikit-image and manifold3d.
"""

import numpy as np
import manifold3d as mf
from scipy import ndimage
from skimage import measure

VOX = 0.3  # grid spacing, mm


# ---- signed distance field on a regular grid ------------------------------
class Field:
    def __init__(self, lo, hi, vox=VOX):
        self.lo = np.asarray(lo, float)
        self.vox = vox
        self.n = (np.ceil((np.asarray(hi, float) - self.lo) / vox) + 1).astype(int)
        self.ax = [(self.lo[i] + vox * np.arange(self.n[i])).astype(np.float32)
                   for i in range(3)]
        self.d = np.full(tuple(self.n), 1e3, np.float32)

    def _region(self, bmin, bmax):
        sl = []
        for i in range(3):
            a = int(np.clip(np.floor((bmin[i] - self.lo[i]) / self.vox), 0, self.n[i]))
            b = int(np.clip(np.ceil((bmax[i] - self.lo[i]) / self.vox) + 1, 0, self.n[i]))
            sl.append(slice(a, b))
        X = self.ax[0][sl[0]][:, None, None]
        Y = self.ax[1][sl[1]][None, :, None]
        Z = self.ax[2][sl[2]][None, None, :]
        return tuple(sl), X, Y, Z

    def _apply(self, prim, k, sign):
        fn, bmin, bmax = prim
        sl, X, Y, Z = self._region(np.asarray(bmin) - k - 1, np.asarray(bmax) + k + 1)
        if any(s.stop <= s.start for s in sl):
            return
        d = np.broadcast_to(fn(X, Y, Z), self.d[sl].shape).astype(np.float32)
        cur = self.d[sl]
        if sign > 0:
            self.d[sl] = smin(cur, d, k)
        else:
            self.d[sl] = -smin(-cur, d, k)       # smooth max(cur, -d)

    def add(self, prim, k=0.0):
        self._apply(prim, k, +1)

    def cut(self, prim, k=0.0):
        self._apply(prim, k, -1)


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


# ---- primitives: (fn(X, Y, Z) -> distance, bbox min, bbox max) --------------
def cone_capsule(a, b, ra, rb):
    """Capsule from a to b whose radius tapers ra -> rb."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    l2 = float(ba @ ba)

    def fn(X, Y, Z):
        px, py, pz = X - a[0], Y - a[1], Z - a[2]
        t = np.clip((px * ba[0] + py * ba[1] + pz * ba[2]) / l2, 0.0, 1.0)
        dx, dy, dz = px - t * ba[0], py - t * ba[1], pz - t * ba[2]
        return np.sqrt(dx * dx + dy * dy + dz * dz) - (ra + (rb - ra) * t)
    r = max(ra, rb)
    return fn, np.minimum(a, b) - r, np.maximum(a, b) + r


def branch(points, radii):
    """Tapered polyline (union of cone capsules)."""
    segs = [cone_capsule(points[i], points[i + 1], radii[i], radii[i + 1])
            for i in range(len(points) - 1)]

    def fn(X, Y, Z):
        out = None
        for f, _, _ in segs:
            d = f(X, Y, Z)
            out = d if out is None else np.minimum(out, d)
        return out
    return (fn, np.min([s[1] for s in segs], axis=0), np.max([s[2] for s in segs], axis=0))


def sphere(c, r):
    c = np.asarray(c, float)

    def fn(X, Y, Z):
        return np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) - r
    return fn, c - r, c + r


def ellipsoid(c, radii, axis=None):
    """Ellipsoid at c. radii = (along `axis`, across, thickness); without an
    axis the radii are simply (x, y, z)."""
    c = np.asarray(c, float)
    rr = np.asarray(radii, float)
    if axis is None:
        R = np.eye(3)
    else:
        u = np.asarray(axis, float)
        u /= np.linalg.norm(u)
        # "across" stays horizontal, so the leaf's flat face looks sideways/up
        w = np.cross(u, (0.0, 0.0, 1.0))
        if np.linalg.norm(w) < 1e-6:
            w = np.array((1.0, 0.0, 0.0))
        w /= np.linalg.norm(w)
        v = np.cross(w, u)
        R = np.vstack([u, w, v])

    def fn(X, Y, Z):
        px, py, pz = X - c[0], Y - c[1], Z - c[2]
        q = [(R[i, 0] * px + R[i, 1] * py + R[i, 2] * pz) / rr[i] for i in range(3)]
        return (np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2) - 1.0) * rr.min()
    r = rr.max()
    return fn, c - r, c + r


def bark_trunk(x0, y0, z0, z1, r0, r1, amp=0.6, z_fade=(3.0, 4.5, 19.0, 23.0)):
    """Tapered trunk with wavy vertical bark ridges."""
    base, bmin, bmax = cone_capsule((x0, y0, z0), (x0, y0, z1), r0, r1)
    za, zb, zc, zd = z_fade

    def fn(X, Y, Z):
        th = np.arctan2(Y - y0, X - x0)
        env = np.clip((Z - za) / (zb - za), 0, 1) * np.clip((zd - Z) / (zd - zc), 0, 1)
        ridge = np.sin(9.0 * th + 1.4 * np.sin(0.33 * Z) + 0.6 * np.sin(0.9 * Z + 2.0 * th))
        ridge = np.sign(ridge) * np.abs(ridge) ** 0.6     # flatter ridges, sharper cracks
        return base(X, Y, Z) - amp * env * ridge
    return fn, bmin - amp, bmax + amp


# ---- the character --------------------------------------------------------
def build_field(x0, y0, z_floor, z_mouse_ceiling, z_floss_ceiling, arm_x):
    """Signed-distance field of the guardian standing at (x0, y0).

    arm_x is the x of the right arm's vertical branch (inside the floss cell).
    The hands overlap the shelves by ~0.4 mm and the roots sink into the floor.
    """
    zc, zf = z_mouse_ceiling, z_floss_ceiling
    F = Field((x0 - 15.4, y0 - 15.5, z_floor - 1.4),
              (arm_x + 5.5, y0 + 15.5, zf + 1.2))

    # body, head and roots
    F.add(bark_trunk(x0, y0, z_floor + 1.0, 26.0, 9.5, 8.0))
    F.add(ellipsoid((x0, y0, 32.0), (8.8, 8.3, 7.8)), k=3.0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            F.add(branch([(x0, y0, 9.0), (x0 + 7.0 * sx, y0 + 4.5 * sy, 4.0),
                          (x0 + 10.8 * sx, y0 + 7.0 * sy, z_floor - 0.8)],
                         [4.2, 2.9, 1.8]), k=2.0)

    # face (looking toward +y, the trash pocket and its windows)
    for sx in (-1, 1):
        F.cut(sphere((x0 + 3.3 * sx, y0 + 7.9, 31.0), 2.3), k=0.5)        # eye socket
        F.add(sphere((x0 + 3.3 * sx, y0 + 6.0, 31.0), 1.15))                # pupil
        F.add(cone_capsule((x0 + 5.6 * sx, y0 + 6.5, 33.7),
                           (x0 + 1.6 * sx, y0 + 7.5, 34.7), 0.75, 0.85), k=0.6)  # brow
    F.add(sphere((x0, y0 + 8.2, 28.6), 1.25), k=0.8)                       # nose
    smile = [(x0 + 2.9 * u, y0 + 8.6 - 0.9 * u * u, 25.4 + 1.1 * u * u)
             for u in np.linspace(-1, 1, 9)]
    F.cut(branch(smile, [0.6] * len(smile)), k=0.3)

    # crown: three sprouts with leaves; the middle one props the mouse shelf
    F.add(branch([(x0 + 0.5, y0 - 0.5, 37.0), (x0 + 0.8, y0 - 0.3, zc + 0.4)],
                 [1.9, 1.4]), k=1.5)
    F.add(ellipsoid((x0 + 0.65, y0 + 3.0, 45.6), (3.1, 1.9, 0.8), axis=(0.1, 1.0, 1.1)),
          k=0.5)
    F.add(ellipsoid((x0 + 0.65, y0 - 3.6, 44.6), (2.8, 1.7, 0.8), axis=(0.1, -1.0, 1.2)),
          k=0.5)
    for sx, tip in ((-1, (x0 - 6.3, y0 + 1.0, 44.6)), (1, (x0 + 6.4, y0 - 1.2, 43.8))):
        base = (x0 + 2.2 * sx, y0, 37.8)
        F.add(branch([base, tip], [1.3, 0.9]), k=1.0)
        u = np.subtract(tip, base)
        u /= np.linalg.norm(u)
        F.add(ellipsoid(np.add(tip, 2.3 * u), (3.1, 1.9, 0.8), axis=u), k=0.4)

    # left arm: up to the mouse shelf, three twig fingers flat against it
    wl = (x0 - 9.0, y0 + 0.5, zc - 4.0)
    F.add(branch([(x0 - 7.0, y0, 21.0), (x0 - 11.0, y0 + 1.0, 33.0), wl],
                 [3.0, 2.6, 2.2]), k=2.0)
    for dx, dy in ((-1.5, -3.0), (0.0, 0.0), (1.5, 3.2)):
        F.add(branch([wl, (wl[0] + dx, wl[1] + dy, zc + 0.4)], [1.25, 0.95]), k=0.6)

    # right arm: out through the doorway, then up the floss cell
    elbow = (arm_x - 1.5, y0 - 0.5, 41.5)
    wr = (arm_x, y0 - 0.5, zf - 5.0)
    F.add(branch([(x0 + 7.0, y0, 21.0), (x0 + 15.5, y0, 32.0), elbow, wr],
                 [3.0, 2.8, 2.6, 2.2]), k=2.0)
    for dx, dy in ((-1.5, -3.5), (0.0, 0.0), (1.5, 3.5)):
        F.add(branch([wr, (wr[0] + dx, wr[1] + dy, zf + 0.4)], [1.25, 0.95]), k=0.6)
    # a twig with a leaf on the tall branch, turned toward the back window
    tb, tt = (arm_x - 0.2, y0 - 0.3, 55.0), (arm_x + 1.2, y0 + 5.2, 62.5)
    F.add(branch([tb, tt], [1.1, 0.75]), k=0.8)
    u = np.subtract(tt, tb)
    u /= np.linalg.norm(u)
    F.add(ellipsoid(np.add(tt, 2.3 * u), (3.1, 1.9, 0.8), axis=u), k=0.4)
    return F


def fill_overhangs(occ, steps_per_layer=1.0):
    """Top-down 45 degree fill: each layer must cover the layer above it,
    shrunk by `steps_per_layer` voxels (z is the last axis)."""
    out = occ.copy()
    for k in range(occ.shape[2] - 2, -1, -1):
        above = out[:, :, k + 1]
        if above.any():
            out[:, :, k] |= ndimage.distance_transform_edt(above) > steps_per_layer
    return out


def mesh_field(F, simplify=0.03):
    occ = F.d < 0
    filled = fill_overhangs(occ)
    added = filled & ~occ
    # blend the 45 degree fill into the smooth field; dilating the added
    # region into the body keeps the seam closed
    near = ndimage.binary_dilation(added, iterations=2) & filled
    s_add = (0.5 - ndimage.gaussian_filter(near.astype(np.float32), 0.8)) * (2 * F.vox)
    d = np.minimum(F.d, s_add)
    d[[0, -1], :, :] = d[:, [0, -1], :] = d[:, :, [0, -1]] = 1.0  # close the mesh
    v, f, _, _ = measure.marching_cubes(d, 0.0, spacing=(F.vox,) * 3,
                                        allow_degenerate=False)
    v = v + F.lo
    m = mf.Manifold(mf.Mesh(vert_properties=v.astype(np.float32),
                            tri_verts=f.astype(np.uint32)))
    if m.status() != mf.Error.NoError:
        raise RuntimeError(f"figure mesh: {m.status()}")
    if m.volume() < 0:
        raise RuntimeError("figure mesh is inside out")
    parts = sorted(m.decompose(), key=lambda p: -p.volume())
    m = mf.Manifold.batch_boolean([p for p in parts if p.volume() > 1.0], mf.OpType.Add)
    return m.simplify(simplify), added.sum() * F.vox ** 3


def make(x0, y0, z_floor, z_mouse_ceiling, z_floss_ceiling, arm_x):
    """Return (figure manifold, volume of the 45-degree fill in mm^3)."""
    F = build_field(x0, y0, z_floor, z_mouse_ceiling, z_floss_ceiling, arm_x)
    return mesh_field(F)
