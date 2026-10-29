# cup_on_scale IMPLEMENTOR skill written by claude-sonnet-5-5 under --camera-jitter 0.01,1 (clean depth;
# agent/loop.py --mode implementor --trace-api, runD, iteration 4: 19/20). Copied verbatim from
# agent/generated/runD_implementor_jitter/best_skill.py. Compared with the clean skill it: offsets the hand 12 cm
# sideways before the wrist read so the hand does not occlude the cup and size-checks the detection; checks the
# gripper width after grasp (re-grasp once) and again after lifting (abort on drop); re-detects the HELD cup in
# the shoulder camera to measure the in-hand xy offset and corrects the placement by it.

def run():
    top = (1.0, 0.0, 0.0, 0.0)

    def cloud(f):
        d = np.asarray(f['depth'], float)
        K = np.asarray(f['K'], float)
        T = np.asarray(f['T_cam_base'], float)
        H, W = d.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        x = (u - K[0, 2]) * d / K[0, 0]
        y = (v - K[1, 2]) * d / K[1, 1]
        pc = np.stack([x, y, d], -1)
        pts = pc @ T[:3, :3].T + T[:3, 3]
        return pts, np.isfinite(d) & (d > 0)

    def cup_top(f, nmin=30, check_size=False):
        """xy centre of the red cup's top face (points near the highest red z)."""
        rgb = f['rgb'].astype(int)
        pts, ok = cloud(f)
        m = (rgb[..., 0] > 150) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90) & ok
        p = pts[m]
        p = p[(p[:, 2] > 0.05) & (p[:, 2] < 0.13)]
        if len(p) < nmin:
            return None
        zt = np.percentile(p[:, 2], 92)
        sel = p[p[:, 2] > zt - 0.006]
        if len(sel) < nmin:
            return None
        if check_size:
            for k in range(2):
                r = np.percentile(sel[:, k], 98) - np.percentile(sel[:, k], 2)
                if r < 0.05 or r > 0.075:
                    return None
        return np.array([np.mean(np.percentile(sel[:, 0], [5, 95])),
                         np.mean(np.percentile(sel[:, 1], [5, 95]))])

    def held_cup_xy(ee):
        """Cup centre xy while held (shoulder cam, visible side wall below the palm)."""
        f = get_rgbd('shoulder')
        rgb = f['rgb'].astype(int)
        pts, ok = cloud(f)
        T = np.asarray(f['T_cam_base'], float)
        m = (rgb[..., 0] > 150) & (rgb[..., 1] < 90) & (rgb[..., 2] < 90) & ok
        p = pts[m]
        p = p[(p[:, 2] > ee[2] - 0.055) & (p[:, 2] < ee[2] + 0.02)]
        p = p[np.linalg.norm(p[:, :2] - ee[:2], axis=1) < 0.12]
        if len(p) < 30:
            return None
        mean = np.mean(p[:, :2], axis=0)
        dirv = mean - T[:2, 3]
        dirv = dirv / (np.linalg.norm(dirv) + 1e-9)
        return mean + 0.018 * dirv  # visible half-cylinder centroid is ~2r/pi toward camera

    release()
    # --- scale from shoulder camera: dark pixels at scale-top height
    spos = np.array([0.45, 0.15])
    f = get_rgbd('shoulder')
    rgb = f['rgb'].astype(int)
    pts, ok = cloud(f)
    dark = (rgb.max(-1) < 110) & ((rgb.max(-1) - rgb.min(-1)) < 40) & ok
    p = pts[dark]
    p = p[(p[:, 2] > 0.016) & (p[:, 2] < 0.026) & (p[:, 0] > 0.25) & (p[:, 0] < 0.70)
          & (abs(p[:, 1]) < 0.35)]
    if len(p) > 50:
        spos = np.array([np.mean(np.percentile(p[:, 0], [3, 97])),
                         np.mean(np.percentile(p[:, 1], [3, 97]))])

    # --- cup: coarse from shoulder
    c = cup_top(f)
    if c is None:
        c = np.array([0.47, -0.10])
    # --- refine from wrist with the hand shifted so the cup is not occluded
    try:
        move_ee([c[0], c[1], 0.35], quat=top, dyn=0.4)
        fw = get_rgbd('wrist')
        T = np.asarray(fw['T_cam_base'], float)
        ax = T[:2, 0]
        ax = ax / (np.linalg.norm(ax) + 1e-9)
        e = np.array([c[0], c[1]]) - 0.12 * ax
        e[0] = min(max(e[0], 0.30), 0.68)
        move_ee([e[0], e[1], 0.35], quat=top, dyn=0.4)
        fw = get_rgbd('wrist')
        cw = cup_top(fw, nmin=100, check_size=True)
        if cw is not None and np.linalg.norm(cw - c) < 0.04:
            c = cw
    except Exception:
        pass

    grasp_z = 0.05  # pads ~0.04-0.06, palm bottom 0.083 < rim 0.09
    ok = False
    for attempt in range(2):
        move_ee([c[0], c[1], 0.20], quat=top, dyn=0.3)
        move_ee([c[0], c[1], grasp_z], quat=top, dyn=0.2)
        ok = grasp(20.0)
        if ok and 0.045 < get_gripper_width() < 0.075:
            break
        ok = False
        release()
    if not ok:
        move_ee([c[0], c[1], 0.25], quat=top)
        return

    ee, _ = get_ee_pose()
    ee = np.array(ee, float)
    move_ee([ee[0], ee[1], 0.25], quat=top, dyn=0.2)
    if not (0.045 < get_gripper_width() < 0.075):
        release()
        return  # dropped / bad grasp

    # --- measure where the cup really sits relative to the EE (in-hand offset)
    sleep(0.3)
    ee, _ = get_ee_pose()
    ee = np.array(ee, float)
    off = np.zeros(2)
    try:
        hc = held_cup_xy(ee)
        if hc is not None:
            o = hc - ee[:2]
            if np.linalg.norm(o) < 0.06:
                off = o
    except Exception:
        pass

    # place: cup centre over scale centre; cup base ~0.05 below EE
    tx, ty = spos[0] - off[0], spos[1] - off[1]
    tz = 0.02 + grasp_z + 0.004
    move_ee([tx, ty, 0.25], quat=top, dyn=0.2)
    move_ee([tx, ty, tz], quat=top, dyn=0.1)
    release()
    ee, _ = get_ee_pose()
    move_ee([ee[0], ee[1], 0.25], quat=top, dyn=0.2)
    sleep(0.5)
