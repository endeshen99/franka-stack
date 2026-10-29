# cup_on_scale IMPLEMENTOR skill written by claude-sonnet-5-5 (with --depth-noise; agent/loop.py --mode implementor,
# runB_implementor_noisy, iteration 1: 20/20 in sim). Copied verbatim from agent/generated/runB_implementor_noisy/best_skill.py.
# Perceives the cup and scale from the shoulder camera (colour + depth point cloud), refines the cup from the
# wrist camera above it, then follows the v2_honest manipulation strategy. No get_object_pose.

def run():
    top = (1.0, 0.0, 0.0, 0.0)
    release()

    def cloud(cam):
        f = get_rgbd(cam)
        d = f['depth'].astype(float)
        K = f['K']
        T = f['T_cam_base']
        h, w = d.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = d
        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        pc = np.stack([x, y, z], -1).reshape(-1, 3)
        pb = pc @ T[:3, :3].T + T[:3, 3]
        pb = pb.reshape(h, w, 3)
        return f['rgb'].astype(int), pb, np.isfinite(d) & (d > 0.05), T[:3, 3]

    def red_points(cam, zmin, zmax):
        rgb, pb, valid, cpos = cloud(cam)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        m = (r > 150) & (g < 80) & (b < 80) & valid
        pts = pb[m]
        if len(pts) == 0:
            return pts, cpos
        k = (pts[:, 2] > zmin) & (pts[:, 2] < zmax) & (pts[:, 0] > 0.25) & \
            (pts[:, 0] < 0.75) & (np.abs(pts[:, 1]) < 0.35)
        pts = pts[k]
        if len(pts) > 5:
            med = np.median(pts[:, :2], axis=0)
            pts = pts[np.linalg.norm(pts[:, :2] - med, axis=1) < 0.06]
        return pts, cpos

    # --- cup from shoulder cam: centroid of visible half-cylinder, shifted away from camera
    pts, cpos_cam = red_points('shoulder', -0.02, 0.12)
    if len(pts) < 10:
        cup = np.array([0.47, -0.10])
    else:
        c = pts[:, :2].mean(axis=0)
        dirv = c - cpos_cam[:2]
        dirv /= np.linalg.norm(dirv)
        cup = c + 0.024 * dirv

    # --- scale from shoulder cam: dark grey pixels at top height 0.02
    rgb, pb, valid, _ = cloud('shoulder')
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    m = valid & (mx < 110) & (mx - mn < 30)
    sp = pb[m]
    scale = np.array([0.45, 0.15])
    if len(sp) > 0:
        k = (sp[:, 2] > 0.008) & (sp[:, 2] < 0.032) & (sp[:, 0] > 0.3) & \
            (sp[:, 0] < 0.65) & (sp[:, 1] > -0.05) & (sp[:, 1] < 0.35)
        sp = sp[k]
        if len(sp) > 30:
            med = np.median(sp[:, :2], axis=0)
            sp = sp[np.linalg.norm(sp[:, :2] - med, axis=1) < 0.08]
            if len(sp) > 30:
                scale = sp[:, :2].mean(axis=0)

    # --- wrist refinement from above the cup (rim/interior points near the top)
    try:
        move_ee([cup[0], cup[1], 0.30], quat=top, dyn=0.4)
        wp, _ = red_points('wrist', 0.06, 0.12)
        if len(wp) >= 40:
            wc = wp[:, :2].mean(axis=0)
            if np.linalg.norm(wc - cup) < 0.03:
                cup = wc
    except Exception:
        pass

    grasp_z = 0.05  # pads ~0.04-0.06, palm bottom 0.083 < rim 0.09
    ok = False
    for attempt in range(2):
        move_ee([cup[0], cup[1], 0.20], quat=top, dyn=0.3)
        move_ee([cup[0], cup[1], grasp_z], quat=top, dyn=0.2)
        ok = grasp(20.0)
        w = get_gripper_width()
        if ok and 0.03 < w < 0.075:
            break
        ok = False
        release()
    if not ok:
        ee, _ = get_ee_pose()
        move_ee([ee[0], ee[1], 0.25], quat=top)
        return

    ee, _ = get_ee_pose()
    ee = np.array(ee, float)
    offx = ee[0] - cup[0]  # fingers centre the cup in y, so y offset ~0

    move_ee([ee[0], ee[1], 0.25], quat=top, dyn=0.2)
    tx, ty = scale[0] + offx, scale[1]
    move_ee([tx, ty, 0.25], quat=top, dyn=0.2)
    # cup base = EE z - 0.05; scale top 0.02 -> EE 0.07, leave 5 mm
    move_ee([tx, ty, 0.075], quat=top, dyn=0.1)
    release()
    ee, _ = get_ee_pose()
    move_ee([ee[0], ee[1], 0.25], quat=top, dyn=0.2)
    sleep(0.5)
