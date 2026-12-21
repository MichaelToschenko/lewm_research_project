"""Two-Room geometry: vectorized swept physics, projection, and exact L_inf shortest paths."""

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

GEOM = CL.make_geometry(
    img=IMG,
    border=int(BORDER),
    radius=RADIUS,
    wall_axis=1,
    wall_center=int(WALL_C),
    wall_thickness=2 * WALL_HALF,
    doors=((int(DOOR_C), int(DOOR_S)),),
)

_ROUND_CORNERS = np.array(
    [
        [WALL_C - WALL_HALF, DOOR_C - DOOR_S - 1.0],
        [WALL_C + WALL_HALF, DOOR_C - DOOR_S - 1.0],
        [WALL_C - WALL_HALF, DOOR_C + DOOR_S + 1.0],
        [WALL_C + WALL_HALF, DOOR_C + DOOR_S + 1.0],
    ],
    dtype=np.float64,
)
_CORNER_ARCS = (
    (0.5 * math.pi, math.pi),
    (0.0, 0.5 * math.pi),
    (math.pi, 1.5 * math.pi),
    (1.5 * math.pi, 2.0 * math.pi),
)
_VIS_GRAPH_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def step_sim(pos: np.ndarray, act: np.ndarray, speed: float = SPEED) -> np.ndarray:
    """Vectorized TwoRoomEnv.step using swept collisions."""
    p = np.asarray(pos, dtype=np.float32).reshape(-1, 2)
    a = np.clip(np.asarray(act, dtype=np.float32).reshape(-1, 2), -1.0, 1.0)
    nxt = p + a * np.float32(speed)
    out, _ = CL.resolve_np(GEOM, p, nxt)
    return out


def rollout_sim(pos0: np.ndarray, actions: np.ndarray, speed: float = SPEED) -> np.ndarray:
    """Roll out actions (N, T, 2) from pos0 (N, 2), returning (N, T + 1, 2)."""
    traj = [np.asarray(pos0, dtype=np.float32).reshape(-1, 2)]
    for t in range(actions.shape[1]):
        traj.append(step_sim(traj[-1], actions[:, t], speed=speed))
    return np.stack(traj, axis=1)


def is_free(xy: np.ndarray) -> np.ndarray:
    """Return boolean mask of legal agent center positions."""
    p = np.asarray(xy, dtype=np.float64)
    return CL.is_legal_np(GEOM, p[..., 0], p[..., 1])


def project_free(xy: np.ndarray) -> np.ndarray:
    """Project points onto the nearest legal agent center position."""
    p = np.asarray(xy, dtype=np.float64).copy()
    single = p.ndim == 1
    pts = p.reshape(-1, 2)
    pts[:, 0] = np.clip(pts[:, 0], GEOM.lo, GEOM.hi)
    pts[:, 1] = np.clip(pts[:, 1], GEOM.lo, GEOM.hi)
    for x0, x1, y0, y1 in GEOM.rects:
        qx = np.clip(pts[:, 0], x0, x1)
        qy = np.clip(pts[:, 1], y0, y1)
        dx = pts[:, 0] - qx
        dy = pts[:, 1] - qy
        d2 = dx * dx + dy * dy
        inside = d2 < GEOM.rr
        if not np.any(inside):
            continue
        idx = np.flatnonzero(inside)
        for i in idx:
            x, y = CL._push_out(GEOM, float(pts[i, 0]), float(pts[i, 1]), CL.NUDGE)
            pts[i] = (x, y)
    return pts[0] if single else pts.reshape(p.shape)


def _circumscribed_vertices(k_arc: int = 32) -> np.ndarray:
    """Build circumscribed polygon vertices around the four rounded doorway corners."""
    alpha = (0.5 * math.pi) / k_arc
    r_out = RADIUS / math.cos(0.5 * alpha) + 1e-3
    verts = []
    for (cx, cy), (a0, a1) in zip(_ROUND_CORNERS, _CORNER_ARCS):
        angles = np.linspace(a0 + 0.5 * alpha, a1 - 0.5 * alpha, k_arc)
        pts = np.stack([cx + r_out * np.cos(angles), cy + r_out * np.sin(angles)], axis=1)
        verts.append(pts)
    return np.concatenate(verts, axis=0)


def _visibility_graph(k_arc: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute all-pairs L_inf shortest paths and next-hops between rounded corner vertices."""
    if k_arc in _VIS_GRAPH_CACHE:
        return _VIS_GRAPH_CACHE[k_arc]
    verts = _circumscribed_vertices(k_arc)
    m = len(verts)
    a = np.repeat(verts[:, None, :], m, axis=1)
    b = np.repeat(verts[None, :, :], m, axis=0)
    vis = CL.segment_free(GEOM, a, b)
    linf = np.maximum(np.abs(a[..., 0] - b[..., 0]), np.abs(a[..., 1] - b[..., 1]))
    dist = np.where(vis, linf, np.inf)
    np.fill_diagonal(dist, 0.0)
    nxt = np.where(vis, np.broadcast_to(np.arange(m, dtype=np.int32)[None, :], (m, m)), -1)
    np.fill_diagonal(nxt, np.arange(m, dtype=np.int32))
    for k in range(m):
        cand = dist[:, k : k + 1] + dist[k : k + 1, :]
        better = cand < dist
        dist = np.where(better, cand, dist)
        nxt = np.where(better, nxt[:, k : k + 1], nxt)
    _VIS_GRAPH_CACHE[k_arc] = (verts, dist, nxt)
    return verts, dist, nxt


def shortest_path_waypoints(start_xy: np.ndarray, goal_xy: np.ndarray, k_arc: int = 32) -> np.ndarray:
    """Return L_inf shortest-path waypoints (M, 2) from start_xy to goal_xy."""
    start = project_free(np.asarray(start_xy, dtype=np.float64).reshape(2))
    goal = project_free(np.asarray(goal_xy, dtype=np.float64).reshape(2))
    if bool(CL.segment_free(GEOM, start[None], goal[None])[0]):
        return goal[None]

    verts, vdist, nxt = _visibility_graph(k_arc)
    s_vis = CL.segment_free(GEOM, np.broadcast_to(start, verts.shape), verts)
    g_vis = CL.segment_free(GEOM, verts, np.broadcast_to(goal, verts.shape))
    s_linf = np.where(s_vis, np.maximum(np.abs(verts[:, 0] - start[0]), np.abs(verts[:, 1] - start[1])), np.inf)
    g_linf = np.where(g_vis, np.maximum(np.abs(verts[:, 0] - goal[0]), np.abs(verts[:, 1] - goal[1])), np.inf)
    total = s_linf[:, None] + vdist + g_linf[None, :]
    u, v = np.unravel_index(int(np.argmin(total)), total.shape)
    if not np.isfinite(total[u, v]):
        return goal[None]

    path = [verts[u]]
    cur = int(u)
    while cur != int(v) and cur >= 0:
        cur = int(nxt[cur, v])
        path.append(verts[cur])
    path.append(goal)
    return np.asarray(path, dtype=np.float64)


def exact_steps_to_goal(
    xy: np.ndarray,
    goal_xy: np.ndarray,
    speed: float = SPEED,
    k_arc: int = 32,
) -> np.ndarray:
    """Compute exact L_inf shortest-path step count D_inf(xy, goal) / speed."""
    pts = project_free(np.atleast_2d(np.asarray(xy, dtype=np.float64)))
    goal = project_free(np.asarray(goal_xy, dtype=np.float64).reshape(2))
    n = len(pts)
    g_rep = np.broadcast_to(goal, (n, 2))
    direct_ok = CL.segment_free(GEOM, pts, g_rep)
    direct = np.maximum(np.abs(pts[:, 0] - goal[0]), np.abs(pts[:, 1] - goal[1]))
    out = np.where(direct_ok, direct, np.inf)

    need = np.flatnonzero(~direct_ok)
    if len(need):
        verts, vdist, _ = _visibility_graph(k_arc)
        g_vis = CL.segment_free(GEOM, verts, np.broadcast_to(goal, verts.shape))
        g_linf = np.maximum(np.abs(verts[:, 0] - goal[0]), np.abs(verts[:, 1] - goal[1]))
        to_goal = np.min(vdist + np.where(g_vis, g_linf, np.inf)[None, :], axis=1)

        sub = pts[need]
        a = np.broadcast_to(sub[:, None, :], (len(sub), len(verts), 2))
        b = np.broadcast_to(verts[None, :, :], (len(sub), len(verts), 2))
        p_vis = CL.segment_free(GEOM, a, b)
        p_linf = np.maximum(np.abs(a[..., 0] - b[..., 0]), np.abs(a[..., 1] - b[..., 1]))
        cand = np.where(p_vis, p_linf, np.inf) + to_goal[None, :]
        out[need] = np.min(cand, axis=1)

    return out / float(speed)
