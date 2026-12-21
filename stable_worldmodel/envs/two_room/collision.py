"""Swept collision resolution for Two-Room along the full step segment."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

EPS = 1e-3            # normal backoff after contact, px
MAX_ITERS = 4         # maximum contact-and-slide passes per step
NUDGE = 2e-5          # fallback pushout margin after float32 rounding, px
B_TOL = 2.0 ** -17    # half-ulp float32 tolerance for displacement box B
PRE_MARGIN = 1e-6     # conservative margin for fast-path prefilter, px
NO_HIT = 2.0          # sentinel for no contact on [0, 1)
INF = math.inf

FAST, SLIDE, NUDGED, BACK_LAST, BACK_START = 0, 1, 2, 3, 4
PROJECTED = 8         # added when an illegal start had to be projected
PATH_LEN = MAX_ITERS + 3

# 'scale' preserves tangent direction and |v_i| <= |rem_i| without sticky corners.
SLIDE_RULE = 'scale'


class Geometry(NamedTuple):
    lo: float          # valid center frame: [lo, hi]^2
    hi: float
    r: float           # agent radius
    rr: float          # r * r
    rects: tuple       # wall rectangles ((x0, x1, y0, y1), ...)
    ext: tuple         # wall rectangles expanded by r
    pre_lo: float
    pre_hi: float
    pre_ext: tuple


def _solid_runs(img, border, doors):
    """Return solid wall intervals outside doors, clipped to the frame."""
    idx = np.arange(img, dtype=np.float32)
    door = np.zeros(img, dtype=bool)
    for c, s in doors:
        c, s = np.float32(c), np.float32(s)
        door |= (idx >= c - s) & (idx <= c + s)
    lo_i, hi_i = int(border), int(img - 1 - border)
    runs, i = [], 0
    while i < img:
        if door[i]:
            i += 1
            continue
        j = i
        while j + 1 < img and not door[j + 1]:
            j += 1
        a, b = max(i, lo_i), min(j, hi_i)
        if a <= b:
            runs.append((float(a), float(b)))
        i = j + 1
    return runs


def make_geometry(img=224, border=14, radius=7.0, wall_axis=1, wall_center=112,
                  wall_thickness=10, doors=((49, 14),)):
    """Build collision geometry from environment parameters."""
    r = float(np.float32(radius))
    half = int(wall_thickness) // 2
    s_lo, s_hi = float(wall_center - half), float(wall_center + half)
    runs = _solid_runs(img, border, doors)
    if int(wall_axis) == 1:      # vertical wall, doors along y
        rects = tuple((s_lo, s_hi, a, b) for a, b in runs)
    else:                        # horizontal wall, doors along x
        rects = tuple((a, b, s_lo, s_hi) for a, b in runs)
    lo = float(border) + r
    hi = float(img) - float(border) - r
    ext = tuple((x0 - r, x1 + r, y0 - r, y1 + r) for x0, x1, y0, y1 in rects)
    m = PRE_MARGIN
    pre_ext = tuple((a - m, b + m, c - m, d + m) for a, b, c, d in ext)
    return Geometry(lo, hi, r, r * r, rects, ext, lo + m, hi - m, pre_ext)


def geometry_from_env(env):
    """Extract collision geometry from a TwoRoomEnv instance."""
    u = getattr(env, 'unwrapped', env)
    vs = u.variation_space
    n = int(u.num_doors)
    doors = tuple(zip(u.door_positions[:n].tolist(), u.door_sizes[:n].tolist()))
    return make_geometry(img=u.IMG_SIZE, border=u.BORDER_SIZE,
                         radius=float(vs['agent']['radius'].value.item()),
                         wall_axis=int(u.wall_axis), wall_center=u.WALL_CENTER,
                         wall_thickness=int(u.wall_thickness), doors=doors)


DEFAULT = make_geometry()


def _f32(x):
    return float(np.float32(x))


def is_legal(g, x, y):
    """Check whether center (x, y) is inside the frame and at distance >= r from walls."""
    if not (g.lo <= x <= g.hi and g.lo <= y <= g.hi):
        return False
    for x0, x1, y0, y1 in g.rects:
        dx = max(max(x0 - x, 0.0), x - x1)
        dy = max(max(y0 - y, 0.0), y - y1)
        if dx * dx + dy * dy < g.rr:
            return False
    return True


def _prefilter(g, x1, y1, xn, yn):
    """Conservative fast check that segment (x1, y1) -> (xn, yn) clears all obstacles."""
    xa, xb = min(x1, xn), max(x1, xn)
    ya, yb = min(y1, yn), max(y1, yn)
    if xa < g.pre_lo or xb > g.pre_hi or ya < g.pre_lo or yb > g.pre_hi:
        return False
    for ex0, ex1, ey0, ey1 in g.pre_ext:
        if not (xb <= ex0 or xa >= ex1 or yb <= ey0 or ya >= ey1):
            return False
    return True


def _sgn_n(v):
    """Inward face normal sign for velocity v."""
    return -1.0 if v > 0.0 else (1.0 if v < 0.0 else 0.0)


def _box_entry(px, py, vx, vy, xa, xb, ya, yb):
    """First entry time t in [0, 1) of ray p + t*v into open box (xa, xb) x (ya, yb)."""
    if vx > 0.0:
        ex0 = (xa - px) / vx
        ex1 = (xb - px) / vx
    elif vx < 0.0:
        ex0 = (xb - px) / vx
        ex1 = (xa - px) / vx
    elif xa < px < xb:
        ex0, ex1 = -INF, INF
    else:
        return NO_HIT, 0.0, 0.0
    if vy > 0.0:
        ey0 = (ya - py) / vy
        ey1 = (yb - py) / vy
    elif vy < 0.0:
        ey0 = (yb - py) / vy
        ey1 = (ya - py) / vy
    elif ya < py < yb:
        ey0, ey1 = -INF, INF
    else:
        return NO_HIT, 0.0, 0.0
    t_in = max(ex0, ey0)
    t_out = min(ex1, ey1)
    if t_in < t_out and t_out > 0.0 and t_in < 1.0:
        return max(t_in, 0.0), ex0, ey0
    return NO_HIT, ex0, ey0


def _disk_entry(px, py, vx, vy, cx, cy, rr):
    """First entry time of p + t*v into open disk of radius sqrt(rr) at (cx, cy)."""
    ox = px - cx
    oy = py - cy
    a = vx * vx + vy * vy
    b = ox * vx + oy * vy
    c = ox * ox + oy * oy - rr
    disc = b * b - a * c
    if not (a > 0.0 and b < 0.0 and disc >= 0.0):
        return NO_HIT
    t = c / (math.sqrt(disc) - b)
    if t >= 1.0:
        return NO_HIT
    return max(t, 0.0)


def _first_contact(g, px, py, vx, vy):
    """Return earliest contact (t, nx, ny) on p + t*v for t in [0, 1), or NO_HIT."""
    tb, nx, ny = NO_HIT, 0.0, 0.0
    if vx > 0.0:
        t = (g.hi - px) / vx
        if t < tb:
            tb, nx, ny = t, -1.0, 0.0
    elif vx < 0.0:
        t = (g.lo - px) / vx
        if t < tb:
            tb, nx, ny = t, 1.0, 0.0
    if vy > 0.0:
        t = (g.hi - py) / vy
        if t < tb:
            tb, nx, ny = t, 0.0, -1.0
    elif vy < 0.0:
        t = (g.lo - py) / vy
        if t < tb:
            tb, nx, ny = t, 0.0, 1.0
    for (x0, x1, y0, y1), (ex0, ex1, ey0, ey1) in zip(g.rects, g.ext):
        t, ax, ay = _box_entry(px, py, vx, vy, ex0, ex1, y0, y1)
        if t < tb:
            if ax >= ay:
                tb, nx, ny = t, _sgn_n(vx), 0.0
            else:
                tb, nx, ny = t, 0.0, _sgn_n(vy)
        t, ax, ay = _box_entry(px, py, vx, vy, x0, x1, ey0, ey1)
        if t < tb:
            if ax > ay:
                tb, nx, ny = t, _sgn_n(vx), 0.0
            else:
                tb, nx, ny = t, 0.0, _sgn_n(vy)
        for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            t = _disk_entry(px, py, vx, vy, cx, cy, g.rr)
            if t < tb:
                qx = px + t * vx
                qy = py + t * vy
                ox = qx - cx
                oy = qy - cy
                d = math.sqrt(ox * ox + oy * oy)
                tb, nx, ny = t, ox / d, oy / d
    return tb, nx, ny


def _push_out(g, x, y, margin):
    """Push a point out of obstacles to distance r + margin and inside the frame."""
    rm = g.r + margin
    for _ in range(4):
        moved = False
        cx = min(max(x, g.lo), g.hi)
        cy = min(max(y, g.lo), g.hi)
        if cx != x or cy != y:
            x, y, moved = cx, cy, True
        for x0, x1, y0, y1 in g.rects:
            qx = min(max(x, x0), x1)
            qy = min(max(y, y0), y1)
            dx = x - qx
            dy = y - qy
            d2 = dx * dx + dy * dy
            if d2 >= g.rr:
                continue
            moved = True
            if d2 > 0.0:
                f = rm / math.sqrt(d2)
                x = qx + dx * f
                y = qy + dy * f
            else:   # center inside wall rectangle: push to nearest face
                opts = ((x - x0, x0 - rm, y), (x1 - x, x1 + rm, y),
                        (y - y0, x, y0 - rm), (y1 - y, x, y1 + rm))
                k = min(range(4), key=lambda i: opts[i][0])
                if k < 2:
                    x = opts[k][1]
                else:
                    y = opts[k][2]
        if not moved:
            break
    return x, y


def _project_start(g, x, y):
    """Project an illegal start position to the nearest valid float32 point."""
    for k in range(1, 5):
        px, py = _push_out(g, x, y, NUDGE * k)
        fx, fy = _f32(px), _f32(py)
        if is_legal(g, fx, fy):
            return fx, fy
    return x, y


def _accept(g, fx, fy, x1, y1, adx, ady):
    return (is_legal(g, fx, fy) and abs(fx - x1) <= adx + B_TOL
            and abs(fy - y1) <= ady + B_TOL)


def resolve(g, x1, y1, xn, yn, path=None):
    """Resolve one swept step from (x1, y1) to (xn, yn), returning (x, y, kind)."""
    vx = xn - x1
    vy = yn - y1
    base = 0
    if not is_legal(g, x1, y1):
        x1, y1 = _project_start(g, x1, y1)
        base = PROJECTED
    elif _prefilter(g, x1, y1, xn, yn) or (
            _first_contact(g, x1, y1, vx, vy)[0] >= 1.0 and is_legal(g, xn, yn)):
        if path is not None:
            path.extend([(x1, y1), (xn, yn)])
        return xn, yn, FAST
    adx = abs(vx)
    ady = abs(vy)
    bxl = x1 - adx
    bxh = x1 + adx
    byl = y1 - ady
    byh = y1 + ady
    px, py = x1, y1
    pts = [(x1, y1)]
    n_last = 1
    for _ in range(MAX_ITERS):
        t, nx, ny = _first_contact(g, px, py, vx, vy)
        if t >= 1.0:
            px = px + vx
            py = py + vy
            pts.append((px, py))
            break
        qx = px + t * vx
        qy = py + t * vy
        bx = min(max(qx + EPS * nx, bxl), bxh)
        by = min(max(qy + EPS * ny, byl), byh)
        s = 1.0 - t
        rx = s * vx
        ry = s * vy
        rn = rx * nx + ry * ny
        if rn < 0.0:
            sx = rx - rn * nx
            sy = ry - rn * ny
        else:
            sx = rx
            sy = ry
        arx = abs(rx)
        ary = abs(ry)
        if SLIDE_RULE == 'scale':
            lam = 1.0
            asx = abs(sx)
            asy = abs(sy)
            if asx > arx:
                lam = min(lam, arx / asx)
            if asy > ary:
                lam = min(lam, ary / asy)
            sx = sx * lam
            sy = sy * lam
        sx = min(max(sx, -arx), arx)
        sy = min(max(sy, -ary), ary)
        sx = min(max(sx, bxl - bx), bxh - bx)
        sy = min(max(sy, byl - by), byh - by)
        px = bx
        py = by
        vx = sx
        vy = sy
        pts.append((px, py))
        n_last = len(pts)
        if vx == 0.0 and vy == 0.0:
            break
    fx, fy = _f32(px), _f32(py)
    kind = SLIDE
    if not _accept(g, fx, fy, x1, y1, adx, ady):
        kind = None
        for k in range(1, 4):
            nxp, nyp = _push_out(g, fx, fy, NUDGE * k)
            ax, ay = _f32(nxp), _f32(nyp)
            if _accept(g, ax, ay, x1, y1, adx, ady):
                fx, fy, kind = ax, ay, NUDGED
                break
        if kind is None:
            lx, ly = pts[n_last - 1]
            ax, ay = _f32(lx), _f32(ly)
            if n_last > 1 and _accept(g, ax, ay, x1, y1, adx, ady):
                fx, fy, kind = ax, ay, BACK_LAST
                pts = pts[:n_last]
            else:
                fx, fy, kind = _f32(x1), _f32(y1), BACK_START
                pts = pts[:1]
    if path is not None:
        path.extend(pts)
        path.append((fx, fy))
    return fx, fy, kind + base


def is_legal_np(g, x, y):
    """Vectorized legality check matching is_legal."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = (g.lo <= x) & (x <= g.hi) & (g.lo <= y) & (y <= g.hi)
    for x0, x1, y0, y1 in g.rects:
        dx = np.maximum(np.maximum(x0 - x, 0.0), x - x1)
        dy = np.maximum(np.maximum(y0 - y, 0.0), y - y1)
        ok &= ~(dx * dx + dy * dy < g.rr)
    return ok


def _prefilter_np(g, x1, y1, xn, yn):
    xa, xb = np.minimum(x1, xn), np.maximum(x1, xn)
    ya, yb = np.minimum(y1, yn), np.maximum(y1, yn)
    ok = ~((xa < g.pre_lo) | (xb > g.pre_hi) | (ya < g.pre_lo) | (yb > g.pre_hi))
    for ex0, ex1, ey0, ey1 in g.pre_ext:
        ok &= (xb <= ex0) | (xa >= ex1) | (yb <= ey0) | (ya >= ey1)
    return ok


def _sgn_n_np(v):
    return np.where(v > 0.0, -1.0, np.where(v < 0.0, 1.0, 0.0))


def _axis_np(p, v, a, b):
    """Entry and exit times along one axis for open interval (a, b)."""
    pos = v > 0.0
    neg = v < 0.0
    zero = ~(pos | neg)
    dv = np.where(zero, 1.0, v)
    ta = (a - p) / dv
    tb = (b - p) / dv
    e0 = np.where(pos, ta, np.where(neg, tb, -INF))
    e1 = np.where(pos, tb, np.where(neg, ta, INF))
    ok = ~zero | ((a < p) & (p < b))
    return e0, e1, ok


def _box_entry_np(px, py, vx, vy, xa, xb, ya, yb):
    ex0, ex1, okx = _axis_np(px, vx, xa, xb)
    ey0, ey1, oky = _axis_np(py, vy, ya, yb)
    t_in = np.maximum(ex0, ey0)
    t_out = np.minimum(ex1, ey1)
    hit = okx & oky & (t_in < t_out) & (t_out > 0.0) & (t_in < 1.0)
    return np.where(hit, np.maximum(t_in, 0.0), NO_HIT), ex0, ey0


def _disk_entry_np(px, py, vx, vy, cx, cy, rr):
    ox = px - cx
    oy = py - cy
    a = vx * vx + vy * vy
    b = ox * vx + oy * vy
    c = ox * ox + oy * oy - rr
    disc = b * b - a * c
    ok = (a > 0.0) & (b < 0.0) & (disc >= 0.0)
    t = c / (np.sqrt(np.where(ok, disc, 0.0)) - np.where(ok, b, -1.0))
    ok &= t < 1.0
    return np.where(ok, np.maximum(t, 0.0), NO_HIT)


def _first_contact_np(g, px, py, vx, vy):
    n = px.shape[0]
    tb = np.full(n, NO_HIT)
    nx = np.zeros(n)
    ny = np.zeros(n)

    def upd(t, cnx, cny):
        nonlocal tb, nx, ny
        u = t < tb
        tb = np.where(u, t, tb)
        nx = np.where(u, cnx, nx)
        ny = np.where(u, cny, ny)

    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        pos, neg = vx > 0.0, vx < 0.0
        dv = np.where(pos | neg, vx, 1.0)
        t = np.where(pos, (g.hi - px) / dv, np.where(neg, (g.lo - px) / dv, NO_HIT))
        upd(t, np.where(pos, -1.0, 1.0), 0.0)
        pos, neg = vy > 0.0, vy < 0.0
        dv = np.where(pos | neg, vy, 1.0)
        t = np.where(pos, (g.hi - py) / dv, np.where(neg, (g.lo - py) / dv, NO_HIT))
        upd(t, 0.0, np.where(pos, -1.0, 1.0))
        snx = _sgn_n_np(vx)
        sny = _sgn_n_np(vy)
        for (x0, x1, y0, y1), (ex0, ex1, ey0, ey1) in zip(g.rects, g.ext):
            t, ax, ay = _box_entry_np(px, py, vx, vy, ex0, ex1, y0, y1)
            on_x = ax >= ay
            upd(t, np.where(on_x, snx, 0.0), np.where(on_x, 0.0, sny))
            t, ax, ay = _box_entry_np(px, py, vx, vy, x0, x1, ey0, ey1)
            on_x = ax > ay
            upd(t, np.where(on_x, snx, 0.0), np.where(on_x, 0.0, sny))
            for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                t = _disk_entry_np(px, py, vx, vy, cx, cy, g.rr)
                qx = px + t * vx
                qy = py + t * vy
                ox = qx - cx
                oy = qy - cy
                d = np.sqrt(ox * ox + oy * oy)
                hit = t < NO_HIT
                d = np.where(hit, d, 1.0)
                upd(t, ox / d, oy / d)
    return tb, nx, ny


def _clip(v, lo, hi):
    return np.minimum(np.maximum(v, lo), hi)


def resolve_np(g, p1, pn, want_path=False):
    """Vectorized swept step resolution matching resolve bit-for-bit."""
    p1 = np.asarray(p1, dtype=np.float32).reshape(-1, 2)
    pn = np.asarray(pn, dtype=np.float32).reshape(-1, 2)
    n = len(p1)
    x1 = p1[:, 0].astype(np.float64)
    y1 = p1[:, 1].astype(np.float64)
    xn = pn[:, 0].astype(np.float64)
    yn = pn[:, 1].astype(np.float64)
    out = pn.copy()
    kind = np.zeros(n, dtype=np.int8)
    path = None
    if want_path:
        path = np.empty((n, PATH_LEN, 2))
        path[:, 0, 0], path[:, 0, 1] = x1, y1
        path[:, 1:, 0] = xn[:, None]
        path[:, 1:, 1] = yn[:, None]
    legal0 = is_legal_np(g, x1, y1)
    scalar_idx = [np.nonzero(~legal0)[0]]
    cand = np.nonzero(legal0)[0]
    pre = _prefilter_np(g, x1[cand], y1[cand], xn[cand], yn[cand])
    rest = cand[~pre]
    if len(rest):
        vx0 = xn[rest] - x1[rest]
        vy0 = yn[rest] - y1[rest]
        t, _, _ = _first_contact_np(g, x1[rest], y1[rest], vx0, vy0)
        free = (t >= 1.0) & is_legal_np(g, xn[rest], yn[rest])
        slow = rest[~free]
    else:
        slow = rest
    if len(slow):
        sx1, sy1 = x1[slow], y1[slow]
        vx = xn[slow] - sx1
        vy = yn[slow] - sy1
        adx, ady = np.abs(vx), np.abs(vy)
        bxl, bxh = sx1 - adx, sx1 + adx
        byl, byh = sy1 - ady, sy1 + ady
        px, py = sx1.copy(), sy1.copy()
        m = len(slow)
        pts = np.empty((m, MAX_ITERS + 1, 2))
        pts[:, 0, 0], pts[:, 0, 1] = px, py
        npts = np.ones(m, dtype=np.int64)
        active = np.ones(m, dtype=bool)
        for _ in range(MAX_ITERS):
            ia = np.nonzero(active)[0]
            if len(ia) == 0:
                break
            apx, apy, avx, avy = px[ia], py[ia], vx[ia], vy[ia]
            t, nx, ny = _first_contact_np(g, apx, apy, avx, avy)
            free = t >= 1.0
            fx_ = apx + avx
            fy_ = apy + avy
            with np.errstate(invalid='ignore', over='ignore'):
                tt = np.where(free, 0.0, t)
                qx = apx + tt * avx
                qy = apy + tt * avy
                bx = _clip(qx + EPS * nx, bxl[ia], bxh[ia])
                by = _clip(qy + EPS * ny, byl[ia], byh[ia])
                s = 1.0 - tt
                rx = s * avx
                ry = s * avy
                rn = rx * nx + ry * ny
                into = rn < 0.0
                sx = np.where(into, rx - rn * nx, rx)
                sy = np.where(into, ry - rn * ny, ry)
                arx, ary = np.abs(rx), np.abs(ry)
                if SLIDE_RULE == 'scale':
                    asx, asy = np.abs(sx), np.abs(sy)
                    lam = np.ones_like(sx)
                    ux, uy = asx > arx, asy > ary
                    lam = np.where(ux, np.minimum(lam, arx / np.where(ux, asx, 1.0)), lam)
                    lam = np.where(uy, np.minimum(lam, ary / np.where(uy, asy, 1.0)), lam)
                    sx = sx * lam
                    sy = sy * lam
                sx = _clip(sx, -arx, arx)
                sy = _clip(sy, -ary, ary)
                sx = _clip(sx, bxl[ia] - bx, bxh[ia] - bx)
                sy = _clip(sy, byl[ia] - by, byh[ia] - by)
            px[ia] = np.where(free, fx_, bx)
            py[ia] = np.where(free, fy_, by)
            vx[ia] = np.where(free, 0.0, sx)
            vy[ia] = np.where(free, 0.0, sy)
            k = npts[ia]
            pts[ia, k, 0] = px[ia]
            pts[ia, k, 1] = py[ia]
            npts[ia] = k + 1
            stop = free | ((sx == 0.0) & (sy == 0.0))
            active[ia[stop]] = False
        fx = px.astype(np.float32).astype(np.float64)
        fy = py.astype(np.float32).astype(np.float64)
        ok = (is_legal_np(g, fx, fy) & (np.abs(fx - sx1) <= adx + B_TOL)
              & (np.abs(fy - sy1) <= ady + B_TOL))
        good = slow[ok]
        out[good, 0] = fx[ok]
        out[good, 1] = fy[ok]
        kind[good] = SLIDE
        scalar_idx.append(slow[~ok])
        if want_path:
            for j in np.nonzero(ok)[0]:
                i = slow[j]
                c = npts[j]
                path[i, :c] = pts[j, :c]
                path[i, c:, 0] = fx[j]
                path[i, c:, 1] = fy[j]
    for i in np.concatenate(scalar_idx):
        lst = [] if want_path else None
        x, y, k = resolve(g, float(x1[i]), float(y1[i]), float(xn[i]), float(yn[i]), lst)
        out[i] = (x, y)
        kind[i] = k
        if want_path:
            arr = np.asarray(lst, dtype=np.float64)[:PATH_LEN]
            path[i, :len(arr)] = arr
            path[i, len(arr):] = arr[-1]
    return (out, kind, path) if want_path else (out, kind)


def _pt_rect_d2(x, y, x0, x1, y0, y1):
    dx = np.maximum(np.maximum(x0 - x, 0.0), x - x1)
    dy = np.maximum(np.maximum(y0 - y, 0.0), y - y1)
    return dx * dx + dy * dy


def _pt_seg_d2(cx, cy, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    L = dx * dx + dy * dy
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(L > 0.0, ((cx - ax) * dx + (cy - ay) * dy) / np.where(L > 0.0, L, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    ex = ax + t * dx - cx
    ey = ay + t * dy - cy
    return ex * ex + ey * ey


def seg_rect_dist2(ax, ay, bx, by, rect):
    """Squared distance from segments a->b to rectangle (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = rect
    ax, ay, bx, by = (np.asarray(v, dtype=np.float64) for v in (ax, ay, bx, by))
    dx = bx - ax
    dy = by - ay
    t0 = np.zeros_like(ax)
    t1 = np.ones_like(ax)
    ok = np.ones(ax.shape, dtype=bool)
    with np.errstate(divide='ignore', invalid='ignore'):
        for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
            par = p == 0.0
            ok &= ~(par & (q < 0.0))
            r = q / np.where(par, 1.0, p)
            t0 = np.where(~par & (p < 0.0), np.maximum(t0, r), t0)
            t1 = np.where(~par & (p > 0.0), np.minimum(t1, r), t1)
    inter = ok & (t0 <= t1)
    d2 = np.minimum(_pt_rect_d2(ax, ay, *rect), _pt_rect_d2(bx, by, *rect))
    for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        d2 = np.minimum(d2, _pt_seg_d2(cx, cy, ax, ay, bx, by))
    return np.where(inter, 0.0, d2)


def segment_clearance(g, a, b):
    """Return (wall_clearance, frame_clearance) for segments a->b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d2 = np.full(a.shape[:-1], np.inf)
    for rect in g.rects:
        d2 = np.minimum(d2, seg_rect_dist2(a[..., 0], a[..., 1], b[..., 0], b[..., 1], rect))
    cw = np.sqrt(d2) - g.r
    cb = np.minimum.reduce([a[..., 0] - g.lo, g.hi - a[..., 0], a[..., 1] - g.lo, g.hi - a[..., 1],
                            b[..., 0] - g.lo, g.hi - b[..., 0], b[..., 1] - g.lo, g.hi - b[..., 1]])
    return cw, cb


def segment_free(g, a, b, tol=1e-9):
    """Check whether segment a->b is collision-free for the agent center."""
    cw, cb = segment_clearance(g, a, b)
    return (cw >= -tol) & (cb >= -tol)
