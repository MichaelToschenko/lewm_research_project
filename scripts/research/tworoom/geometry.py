"""Two-Room geometry: swept physics, projection, and shortest paths."""

from __future__ import annotations

import math

import numpy as np

from stable_worldmodel.envs.two_room import collision as CL

IMG = 224
BORDER = 14.0
RADIUS = 7.0
SPEED = 2.5
WALL_C = 112.0
WALL_HALF = 5
DOOR_C = 49.0
DOOR_S = 14.0
SUCCESS_R = 16.0
PLAN_STEPS = 25
K_ARC = 64
VIS_TOL = 1e-9
REACH_TOL = 1e-3
TIE_TOL_EXACT = 1e-9
ROUTE_OUTSETS = (0.25, 0.5, 1.0, 2.0)

GEOM = CL.make_geometry(
    img=IMG,
    border=int(BORDER),
    radius=RADIUS,
    wall_axis=1,
    wall_center=int(WALL_C),
    wall_thickness=2 * WALL_HALF,
    doors=((int(DOOR_C), int(DOOR_S)),),
)

_VIS_CACHE: dict[tuple[str, int, float], tuple] = {}


def _metric_norm(delta: np.ndarray, metric: str) -> np.ndarray:
    if metric == 'linf':
        return np.abs(delta).max(axis=-1)
    return np.hypot(delta[..., 0], delta[..., 1])


def step_sim(
    pos: np.ndarray, act: np.ndarray, speed: float = SPEED
) -> np.ndarray:
    """Vectorized TwoRoomEnv.step using swept collisions."""
    p = np.asarray(pos, dtype=np.float32).reshape(-1, 2)
    a = np.clip(np.asarray(act, dtype=np.float32).reshape(-1, 2), -1.0, 1.0)
    nxt = p + a * np.float32(speed)
    out, _ = CL.resolve_np(GEOM, p, nxt)
    return out


def rollout_sim(
    pos0: np.ndarray, actions: np.ndarray, speed: float = SPEED
) -> np.ndarray:
    """Roll out actions (N, T, 2) from pos0 (N, 2), returning (N, T + 1, 2)."""
    traj = [np.asarray(pos0, dtype=np.float32).reshape(-1, 2)]
    for t in range(actions.shape[1]):
        traj.append(step_sim(traj[-1], actions[:, t], speed=speed))
    return np.stack(traj, axis=1)


def is_free(xy: np.ndarray) -> np.ndarray:
    """Return boolean mask of legal agent center positions."""
    p = np.asarray(xy, dtype=np.float64)
    return CL.is_legal_np(GEOM, p[..., 0], p[..., 1])


def lattice_2px(step: float = 2.0) -> np.ndarray:
    """Return all legal agent positions on a regular grid with spacing step."""
    xs = np.arange(GEOM.lo, GEOM.hi + 1e-9, float(step))
    xx, yy = np.meshgrid(xs, xs, indexing='ij')
    pts = np.c_[xx.ravel(), yy.ravel()]
    return pts[is_free(pts)].astype(np.float64)


def project_free(xy: np.ndarray) -> np.ndarray:
    """Project points onto the nearest legal agent center position."""
    p = np.asarray(xy, dtype=np.float64)
    single = p.ndim == 1
    pts = p.reshape(-1, 2)
    legal = is_free(pts)
    if np.all(legal):
        return pts[0].copy() if single else pts.reshape(p.shape).copy()
    pts = pts.copy()
    bad = np.flatnonzero(~legal)
    sub = pts[bad]
    sub[:, 0] = np.clip(sub[:, 0], GEOM.lo, GEOM.hi)
    sub[:, 1] = np.clip(sub[:, 1], GEOM.lo, GEOM.hi)
    for x0, x1, y0, y1 in GEOM.rects:
        qx = np.clip(sub[:, 0], x0, x1)
        qy = np.clip(sub[:, 1], y0, y1)
        d2 = (sub[:, 0] - qx) ** 2 + (sub[:, 1] - qy) ** 2
        for i in np.flatnonzero(d2 < GEOM.rr):
            sub[i] = CL._push_out(
                GEOM, float(sub[i, 0]), float(sub[i, 1]), CL.NUDGE
            )
    pts[bad] = sub
    return pts[0] if single else pts.reshape(p.shape)


def _circumscribed_arcs(
    k_arc: int = K_ARC, outset: float = 0.0
) -> tuple[np.ndarray, list, float]:
    alpha = (0.5 * math.pi) / k_arc
    r_out = GEOM.r / math.cos(0.5 * alpha) + float(outset)
    phi = (np.arange(k_arc) + 0.5) * alpha
    verts, arcs, nv = [], [], 0
    for x0, x1, y0, y1 in GEOM.rects:
        corners = (
            (x0, y0, -1, -1),
            (x1, y0, 1, -1),
            (x0, y1, -1, 1),
            (x1, y1, 1, 1),
        )
        for cx, cy, sx, sy in corners:
            pts = np.c_[
                cx + sx * r_out * np.cos(phi), cy + sy * r_out * np.sin(phi)
            ]
            keep = CL.is_legal_np(GEOM, pts[:, 0], pts[:, 1])
            if not keep.any():
                continue
            ids = np.full(k_arc, -1, dtype=np.int64)
            ids[keep] = nv + np.arange(int(keep.sum()))
            nv += int(keep.sum())
            arcs.append((cx, cy, sx, sy, ids))
            verts.append(pts[keep])
    return np.concatenate(verts, axis=0), arcs, r_out


def _visibility_graph_full(
    metric: str = 'linf', k_arc: int = K_ARC, outset: float = 0.0
) -> tuple[np.ndarray, list, float, np.ndarray, np.ndarray]:
    key = (metric, int(k_arc), float(outset))
    if key in _VIS_CACHE:
        return _VIS_CACHE[key]
    from scipy.sparse.csgraph import csgraph_from_dense, shortest_path

    verts, arcs, r_out = _circumscribed_arcs(k_arc, outset=outset)
    n = len(verts)
    a = np.repeat(verts, n, axis=0)
    b = np.tile(verts, (n, 1))
    vis = CL.segment_free(GEOM, a, b, VIS_TOL).reshape(n, n)
    w = _metric_norm(b - a, metric).reshape(n, n)
    weights = np.where(vis & (w > 0), w, np.inf)
    dist, pred = shortest_path(
        csgraph_from_dense(weights, null_value=np.inf),
        method='FW',
        directed=False,
        return_predecessors=True,
    )
    val = (verts, arcs, r_out, dist, pred)
    _VIS_CACHE[key] = val
    return val


def _visibility_graph(
    metric: str = 'linf', k_arc: int = K_ARC, outset: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts, _, _, dist, pred = _visibility_graph_full(metric, k_arc, outset)
    return verts, dist, pred


def _tangent_candidates(
    pts: np.ndarray, arcs: list, r_out: float, k_arc: int
) -> np.ndarray:
    alpha = (0.5 * math.pi) / k_arc
    out = []
    for cx, cy, sx, sy, ids in arcs:
        ux = sx * (pts[:, 0] - cx)
        uy = sy * (pts[:, 1] - cy)
        dist = np.hypot(ux, uy)
        psi = np.arctan2(uy, ux)
        gam = np.arccos(np.clip(r_out / np.maximum(dist, 1e-12), -1.0, 1.0))
        for sg in (-1.0, 1.0):
            ph = (
                np.mod(
                    psi + sg * gam - 0.25 * math.pi + math.pi, 2.0 * math.pi
                )
                - math.pi
                + 0.25 * math.pi
            )
            j = np.floor(ph / alpha).astype(np.int64)
            for dj in range(-2, 3):
                out.append(ids[np.clip(j + dj, 0, k_arc - 1)])
    return np.stack(out, axis=1)


def _cand_weights(
    pts: np.ndarray, cands: np.ndarray, verts: np.ndarray, metric: str
) -> np.ndarray:
    cc = np.where(cands >= 0, cands, 0)
    q = verts[cc]
    pb = np.broadcast_to(pts[:, None, :], q.shape)
    ok = (cands >= 0) & CL.segment_free(GEOM, pb, q, VIS_TOL)
    return np.where(ok, _metric_norm(q - pb, metric), np.inf)


def shortest_path_waypoints(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    metric: str = 'linf',
    k_arc: int = K_ARC,
    outset: float = 0.25,
) -> np.ndarray:
    """Return shortest-path polyline vertices from start_xy to goal_xy."""
    a = np.asarray(start_xy, dtype=np.float64).reshape(2)
    b = np.asarray(goal_xy, dtype=np.float64).reshape(2)
    if bool(CL.segment_free(GEOM, a[None], b[None], VIS_TOL)[0]):
        return np.stack([a, b], axis=0)

    verts, arcs, r_out, vdist, pred = _visibility_graph_full(
        metric, k_arc, outset=outset
    )
    cb = _tangent_candidates(b[None], arcs, r_out, k_arc)
    wb = _cand_weights(b[None], cb, verts, metric)[0]
    ccb = np.where(cb[0] >= 0, cb[0], 0)
    tot_to_b = vdist[:, ccb] + wb[None, :]
    j_best = np.argmin(tot_to_b, axis=1)
    dg = tot_to_b[np.arange(len(verts)), j_best]
    last = ccb[j_best]

    ca = _tangent_candidates(a[None], arcs, r_out, k_arc)
    wa = _cand_weights(a[None], ca, verts, metric)[0]
    cca = np.where(ca[0] >= 0, ca[0], 0)
    tot = wa + dg[cca]
    u = int(cca[int(np.argmin(tot))])
    if not np.isfinite(tot.min()):
        return np.stack([a, b], axis=0)

    v = int(last[u])
    chain = [v]
    while chain[-1] != u and pred[u, chain[-1]] >= 0:
        chain.append(int(pred[u, chain[-1]]))
    chain.reverse()
    return np.asarray([a, *[verts[i] for i in chain], b], dtype=np.float64)


def _polyline_point(poly: np.ndarray, cum: np.ndarray, s: float) -> np.ndarray:
    s = min(max(s, 0.0), float(cum[-1]))
    k = min(int(np.searchsorted(cum, s, side='right') - 1), len(poly) - 2)
    k = max(k, 0)
    seg = cum[k + 1] - cum[k]
    t = 0.0 if seg <= 0 else (s - cum[k]) / seg
    return poly[k] + t * (poly[k + 1] - poly[k])


def _farthest_in_square(
    poly: np.ndarray,
    cum: np.ndarray,
    p: np.ndarray,
    s_from: float,
    half: float,
) -> float:
    best = s_from
    k0 = max(
        0,
        min(
            int(np.searchsorted(cum, s_from, side='right') - 1), len(poly) - 2
        ),
    )
    for k in range(k0, len(poly) - 1):
        seg_len = cum[k + 1] - cum[k]
        if cum[k] - s_from > 4.0 * half + 1.0:
            break
        pt_a, dv = poly[k], poly[k + 1] - poly[k]
        t_lo = (
            (s_from - cum[k]) / seg_len if (k == k0 and seg_len > 0) else 0.0
        )
        t_lo, t_hi = max(t_lo, 0.0), 1.0
        for axis in range(2):
            c = pt_a[axis] - p[axis]
            if dv[axis] == 0.0:
                if abs(c) > half:
                    t_hi = -1.0
                continue
            u, v = (-half - c) / dv[axis], (half - c) / dv[axis]
            t_lo, t_hi = max(t_lo, min(u, v)), min(t_hi, max(u, v))
        if t_hi >= t_lo:
            best = max(best, float(cum[k] + t_hi * seg_len))
    return best


def _walk_polyline(
    pos32: np.ndarray, poly: np.ndarray, n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    cum = np.concatenate(
        [[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))]
    )
    cur = pos32.copy()
    acts = np.zeros((n_steps, 2), dtype=np.float32)
    traj = [cur]
    s_done = 0.0
    half = SPEED * (1.0 - 1e-9)
    for t in range(n_steps):
        p64 = cur.astype(np.float64)
        s_far = _farthest_in_square(poly, cum, p64, s_done, half)
        tgt = _polyline_point(poly, cum, s_far)
        if not CL.segment_free(GEOM, p64[None], tgt[None], 0.0)[0]:
            lo, hi = s_done, s_far
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                pt_m = _polyline_point(poly, cum, mid)
                if CL.segment_free(GEOM, p64[None], pt_m[None], 0.0)[0]:
                    lo = mid
                else:
                    hi = mid
            s_far = lo
            tgt = _polyline_point(poly, cum, s_far)
        s_done = s_far
        act = np.clip((tgt - p64) / SPEED, -1.0, 1.0).astype(np.float32)
        cur = step_sim(cur[None], act[None], speed=SPEED)[0]
        acts[t] = act
        traj.append(cur)
    return acts, np.stack(traj, axis=0)


def walk_to_target(
    pos: np.ndarray, target: np.ndarray, n_steps: int = PLAN_STEPS
) -> np.ndarray:
    """Build a 25-step env action plan following shortest-path waypoints."""
    pos32 = np.asarray(pos, dtype=np.float32).reshape(2)
    route_start = (
        pos32.astype(np.float64)
        if bool(is_free(pos32[None])[0])
        else project_free(pos32)
    )
    tgt = np.asarray(target, dtype=np.float64).reshape(2)
    best_acts, best_gap = None, float('inf')

    for outset in ROUTE_OUTSETS:
        poly = shortest_path_waypoints(
            route_start, tgt, metric='linf', outset=outset
        )
        acts, traj = _walk_polyline(pos32, poly, n_steps)
        hit = np.flatnonzero(
            np.abs(traj.astype(np.float64) - tgt).max(axis=1) <= REACH_TOL
        )
        reached = int(hit[0]) if len(hit) else -1
        if reached >= 0:
            acts[reached:] = 0.0
        end_xy = rollout_sim(pos32[None], acts[None])[0, -1]
        gap = float(np.hypot(*(end_xy.astype(np.float64) - tgt)))
        if gap < best_gap:
            best_acts, best_gap = acts, gap
        if reached >= 0:
            break
    return best_acts


def geodesic_to_goal(
    xy: np.ndarray,
    goal_xy: np.ndarray,
    metric: str = 'linf',
    k_arc: int = K_ARC,
) -> np.ndarray:
    """Compute shortest-path distance from xy (N, 2) to goal_xy under metric."""
    pts = project_free(np.atleast_2d(np.asarray(xy, dtype=np.float64)))
    goal = project_free(np.asarray(goal_xy, dtype=np.float64).reshape(2))
    direct_ok = CL.segment_free(
        GEOM, pts, np.broadcast_to(goal, pts.shape), VIS_TOL
    )
    out = np.where(direct_ok, _metric_norm(goal - pts, metric), np.inf)

    need = np.flatnonzero(~direct_ok)
    if len(need):
        verts, arcs, r_out, vdist, _ = _visibility_graph_full(
            metric, k_arc, outset=0.0
        )
        cg = _tangent_candidates(goal[None], arcs, r_out, k_arc)
        wg = _cand_weights(goal[None], cg, verts, metric)[0]
        ccg = np.where(cg[0] >= 0, cg[0], 0)
        to_goal = np.min(vdist[:, ccg] + wg[None, :], axis=1)

        for s in range(0, len(need), 4096):
            idx = need[s : s + 4096]
            sub = pts[idx]
            cp = _tangent_candidates(sub, arcs, r_out, k_arc)
            wp = _cand_weights(sub, cp, verts, metric)
            out[idx] = np.min(wp + to_goal[np.where(cp >= 0, cp, 0)], axis=1)
    return out


def exact_steps_to_goal(
    xy: np.ndarray,
    goal_xy: np.ndarray,
    speed: float = SPEED,
    k_arc: int = K_ARC,
) -> np.ndarray:
    """Compute exact L_inf shortest-path step count D_inf(xy, goal) / speed."""
    return geodesic_to_goal(xy, goal_xy, metric='linf', k_arc=k_arc) / float(
        speed
    )
