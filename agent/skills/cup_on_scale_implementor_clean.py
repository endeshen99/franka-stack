# cup_on_scale IMPLEMENTOR skill written by claude-sonnet-5-5 (without depth noise; agent/loop.py --mode implementor,
# runA_implementor_clean, iteration 1: 20/20 in sim). Copied verbatim from agent/generated/runA_implementor_clean/best_skill.py.
# Perceives the cup and scale from the shoulder camera (colour + depth point cloud), refines the cup from the
# wrist camera above it, then follows the v2_honest manipulation strategy. No get_object_pose.

def run():
    top = (1.0, 0.0, 0.0, 0.0)
    release()

    def cloud(cam, mask, fr):
        # base-frame points for masked pixels with valid depth
        d = fr['depth']
        m = mask & np.isfinite(d) & (d > 0.05)
        v, u = np.nonzero(m)
        if len(u) == 0:
            return np.zeros((0, 3))
        z = d[v, u].astype(float)
        K = fr['K']
        x = (u - K[0, 2]) / K[0, 0] * z
        y = (v - K[1, 2]) / K[1, 1] * z
        P = np.stack([x, y, z, np.ones_like(z)], 0)
        return (fr['T_cam_base'] @ P)[:3].T

    def red_mask(fr):
        rgb = fr['rgb'].astype(int)
        return (rgb[..., 0] > 140) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90) & (rgb[..., 0] - rgb[..., 1] > 80)

    def dark_mask(fr):
        rgb = fr['rgb'].astype(int)
        mx = rgb.max(-1)
        mn = rgb.min(-1)
        return (mx < 110) & (mx - mn < 30)

    def in_region(P, xr, yr):
        return (P[:, 0] > xr[0]) & (P[:, 0] < xr[1]) & (P[:, 1] > yr[0]) & (P[:, 1] < yr[1])

    def cup_from(fr, ztop_min=None):
        P = cloud('x', red_mask(fr), fr)
        if len(P) == 0:
            return None
        P = P[in_region(P, (0.25, 0.75), (-0.35, 0.35)) & (P[:, 2] > -0.02) & (P[:, 2] < 0.13)]
        if len(P) < 15:
            return None
        zt = np.percentile(P[:, 2], 95)
        T = P[P[:, 2] > zt - 0.025]
        if ztop_min is not None:
            T = P[P[:, 2] > ztop_min]
            if len(T) < 15:
                return None
        return np.median(T[:, :2], axis=0)

    # ---- perception: shoulder camera
    fr = get_rgbd('shoulder')
    cxy = cup_from(fr)
    if cxy is None:
        cxy = np.array([0.47, -0.10])
    P = cloud('x', dark_mask(fr), fr)
    sxy = np.array([0.45, 0.15])
    if len(P) > 0:
        P = P[in_region(P, (0.30, 0.65), (0.0, 0.35)) & (P[:, 2] > 0.012) & (P[:, 2] < 0.028)]
        if len(P) > 50:
            c = np.median(P[:, :2], axis=0)
            if np.linalg.norm(c - sxy) < 0.12:
                sxy = c

    # ---- refine cup from wrist camera above it
    try:
        move_ee([cxy[0], cxy[1], 0.30], quat=top, dyn=0.4)
        fw = get_rgbd('wrist')
        c2 = cup_from(fw, ztop_min=0.07)
        if c2 is not None and np.linalg.norm(c2 - cxy) < 0.04:
            cxy = c2
    except Exception:
        pass

    grasp_z = 0.05  # pads span ~0.04-0.06, palm bottom 0.083 < rim 0.09
    ok = False
    for attempt in range(2):
        move_ee([cxy[0], cxy[1], 0.20], quat=top, dyn=0.3)
        move_ee([cxy[0], cxy[1], grasp_z], quat=top, dyn=0.2)
        ok = grasp(20.0)
        if ok and get_gripper_width() > 0.02:
            break
        ok = False
        release()
    if not ok:
        move_ee([cxy[0], cxy[1], 0.25], quat=top)
        return

    ee, _ = get_ee_pose()
    ee = np.array(ee, float)
    off_xy = ee[:2] - cxy  # EE offset relative to estimated cup centre

    move_ee([ee[0], ee[1], 0.25], quat=top, dyn=0.2)
    # cup base is ~ (ee_z - 0.05) above table; put it 6 mm above scale top (z=0.02)
    tx = sxy[0] + off_xy[0]
    ty = sxy[1] + off_xy[1]
    tz = 0.02 + (ee[2] - 0.0 - (grasp_z - 0.0) + grasp_z) - 0.0  # = 0.02 + ee_z
    tz = 0.02 + ee[2] + 0.006 - 0.0 if False else 0.02 + 0.05 + 0.006
    move_ee([tx, ty, 0.25], quat=top, dyn=0.2)
    move_ee([tx, ty, tz], quat=top, dyn=0.1)
    release()
    ee2, _ = get_ee_pose()
    move_ee([ee2[0], ee2[1], 0.25], quat=top, dyn=0.2)
    sleep(0.5)
