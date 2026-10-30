import math
import numpy as np

CUBE_H = 0.029


def _backproj(fr, us, vs, d):
    K, T = fr['K'], fr['T_cam_base']
    x = (us - K[0, 2]) / K[0, 0] * d
    y = (vs - K[1, 2]) / K[1, 1] * d
    pc = np.stack([x, y, d, np.ones_like(d)], axis=0)
    return (T @ pc)[:3].T


def _ray_plane(fr, us, vs, z0):
    K, T = fr['K'], fr['T_cam_base']
    dc = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1],
                   np.ones_like(us, dtype=float)], axis=0)
    db = T[:3, :3] @ dc
    o = T[:3, 3]
    t = (z0 - o[2]) / db[2]
    P = (o[:, None] + db * t).T
    P[t <= 0] = np.nan
    return P


def _red_mask(rgb):
    r = rgb[..., 0].astype(float)
    g = rgb[..., 1].astype(float)
    b = rgb[..., 2].astype(float)
    return (r > 80) & (r > 1.8 * g) & (r > 1.6 * b)


def _blue_mask(rgb):
    r = rgb[..., 0].astype(float)
    g = rgb[..., 1].astype(float)
    b = rgb[..., 2].astype(float)
    return (b > 150) & (r < 100) & (b > 1.6 * g) & (b > 2.5 * r)


def _in_ws(p):
    return ((p[:, 0] > 0.2) & (p[:, 0] < 0.75) & (np.abs(p[:, 1]) < 0.45)
            & np.all(np.isfinite(p), axis=1))


def _cube_points(cam):
    fr = get_rgbd(cam)
    m = _red_mask(fr['rgb'])
    vs, us = np.nonzero(m)
    if len(us) < 8:
        return None
    d = fr['depth'][vs, us]
    ok = np.isfinite(d) & (d > 0.07)
    if ok.sum() >= 8:
        pts = _backproj(fr, us[ok].astype(float), vs[ok].astype(float), d[ok].astype(float))
    else:
        pts = _ray_plane(fr, us.astype(float), vs.astype(float), CUBE_H)
    pts = pts[_in_ws(pts)]
    pts = pts[(pts[:, 2] > -0.02) & (pts[:, 2] < 0.06)]
    if len(pts) < 8:
        return None
    med = np.median(pts[:, :2], axis=0)
    pts = pts[np.linalg.norm(pts[:, :2] - med, axis=1) < 0.05]
    if len(pts) < 8:
        return None
    top = pts[pts[:, 2] > 0.022]
    if len(top) >= 8:
        return top
    return pts


def _yaw_from_pts(pts):
    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    best, besta = 1e9, 0.0
    for a in np.arange(0, 90, 1.0):
        t = math.radians(a)
        c, s = math.cos(t), math.sin(t)
        u = xy[:, 0] * c + xy[:, 1] * s
        v = -xy[:, 0] * s + xy[:, 1] * c
        area = (u.max() - u.min()) * (v.max() - v.min())
        if area < best:
            best, besta = area, a
    yaw = math.radians(besta)
    return (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4


def _mv(pos, quat=None):
    """move_ee split into <=0.35 m steps."""
    cur, _ = get_ee_pose()
    cur = np.array(cur, dtype=float)
    pos = np.array(pos, dtype=float)
    dist = np.linalg.norm(pos - cur)
    n = max(1, int(math.ceil(dist / 0.35)))
    for i in range(1, n + 1):
        p = cur + (pos - cur) * i / n
        move_ee(list(p), quat)


def _target_xy():
    fr = get_rgbd('shoulder')
    bm = _blue_mask(fr['rgb'])
    bv, bu = np.nonzero(bm)
    if len(bu) >= 20:
        bp = _ray_plane(fr, bu.astype(float), bv.astype(float), 0.002)
        bp = bp[_in_ws(bp)]
        if len(bp) >= 20:
            med = np.median(bp[:, :2], axis=0)
            near = bp[np.linalg.norm(bp[:, :2] - med, axis=1) < 0.09]
            if len(near) >= 20:
                t = near[:, :2].mean(axis=0)
                if np.all(np.isfinite(t)):
                    return t
    return np.array([0.45, 0.15])


def run():
    release()
    # ---- coarse perception from the shoulder camera ----
    tgt = _target_xy()
    pts = _cube_points('shoulder')
    cube = pts[:, :2].mean(axis=0) if pts is not None else np.array([0.45, -0.10])
    yaw = 0.0

    # ---- refine cube pose with the wrist camera from above ----
    q_top = (1.0, 0.0, 0.0, 0.0)
    for hz in (0.30, 0.22):
        _mv([cube[0], cube[1], hz], q_top)
        sleep(0.2)
        p = _cube_points('wrist')
        if p is not None and len(p) >= 15:
            c = p[:, :2].mean(axis=0)
            if np.linalg.norm(c - cube) < 0.08:
                cube = c
                yaw = _yaw_from_pts(p)
    q = (math.cos(yaw / 2), math.sin(yaw / 2), 0.0, 0.0)

    # ---- grasp ----
    grasp_z = 0.02  # pads span 1-3 cm: straddle the cube's upper part
    hover = 0.12
    _mv([cube[0], cube[1], hover], q)
    _mv([cube[0], cube[1], grasp_z], q)
    ok = grasp()
    if not ok or get_gripper_width() < 0.02:
        release()
        _mv([cube[0], cube[1], hover], q)
        return
    ee, qe = get_ee_pose()
    off = np.array([cube[0] - ee[0], cube[1] - ee[1]])  # cube offset in hand
    cube_dz = ee[2] - CUBE_H / 2  # EE height above cube centre
    _mv([ee[0], ee[1], hover], q)

    # ---- place on target, compensating in-hand offset ----
    ex, ey = tgt[0] - off[0], tgt[1] - off[1]
    _mv([ex, ey, hover], q)
    place_z = 0.002 + CUBE_H / 2 + cube_dz  # EE z when cube rests on marker
    _mv([ex, ey, place_z + 0.03], q)
    move_down_until_contact(0.045)
    release()
    sleep(0.3)
    p, _ = get_ee_pose()
    _mv([p[0], p[1], hover], q)
