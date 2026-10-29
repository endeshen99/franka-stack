# cup_on_scale skill written by claude-sonnet-5-5 under --honest-grasp (agent/loop.py, run2, iteration 1:
# 20/20 in sim; also 20/20 re-scored). Copied verbatim from agent/generated/run2_honest_cup_on_scale/best_skill.py.
# Unlike v1 it computes the in-hand offset from the EE pose at grasp time, never re-reads the cup after lifting,
# verifies the grasp with grasp() + get_gripper_width(), and lowers to 8 mm above the resting height before release.

def run():
    top = (1.0, 0.0, 0.0, 0.0)
    release()
    cpos, _ = get_object_pose('cup')
    spos, _ = get_object_pose('scale')
    cpos = np.array(cpos, float)
    spos = np.array(spos, float)

    grasp_z = 0.05  # pads span ~0.04-0.06, palm bottom at 0.083 < rim 0.09
    ok = False
    for attempt in range(2):
        cpos, _ = get_object_pose('cup')
        cpos = np.array(cpos, float)
        move_ee([cpos[0], cpos[1], 0.20], quat=top, dyn=0.3)
        move_ee([cpos[0], cpos[1], grasp_z], quat=top, dyn=0.2)
        ok = grasp(20.0)
        if ok and get_gripper_width() > 0.02:
            break
        ok = False
        release()
    if not ok:
        move_ee([cpos[0], cpos[1], 0.25], quat=top)
        return

    ee, _ = get_ee_pose()
    ee = np.array(ee, float)
    off = ee - cpos  # EE position relative to cup center at grasp

    # lift straight up
    move_ee([ee[0], ee[1], 0.25], quat=top, dyn=0.2)

    # target cup center: above the scale top; cup bottom rests at scale top
    tgt_c = np.array([spos[0], spos[1], spos[2] + 0.01 + 0.045])
    tgt_ee = tgt_c + off
    move_ee([tgt_ee[0], tgt_ee[1], 0.25], quat=top, dyn=0.2)
    move_ee([tgt_ee[0], tgt_ee[1], tgt_ee[2] + 0.008], quat=top, dyn=0.1)
    release()
    # retreat straight up
    ee, _ = get_ee_pose()
    move_ee([ee[0], ee[1], 0.25], quat=top, dyn=0.2)
    sleep(0.5)
