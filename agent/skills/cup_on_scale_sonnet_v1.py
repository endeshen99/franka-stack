# cup_on_scale skill written by claude-sonnet-5-5 (agent/loop.py, run1, iteration 1: 20/20 in sim).
# Copied verbatim from agent/generated/run1_cup_on_scale/best_skill.py so it travels with the repo.
# NOTE: the post-grasp get_object_pose('cup') assumes in-hand tracking; in --real mode get_object_pose
# returns the typed pose, so `off` becomes (0, 0, cup_z - 0.22) and the release happens ~17 cm too high.

def run():
    cup, _ = get_object_pose('cup')
    scale, _ = get_object_pose('scale')
    quat = (1, 0, 0, 0)
    release()
    # go above cup with top-down orientation
    move_ee([cup[0], cup[1], 0.25], quat)
    # grasp height: EE 4 cm below the cup top (pads 4-6 cm above table)
    gz = cup[2] + 0.005
    move_ee([cup[0], cup[1], gz], quat)
    if not grasp(30.0):
        # retry once
        release()
        move_ee([cup[0], cup[1], gz], quat)
        grasp(30.0)
    # lift
    move_ee([cup[0], cup[1], 0.22], quat)
    # measure the cup offset relative to the EE after grasp
    ee, _ = get_ee_pose()
    c, _ = get_object_pose('cup')
    off = np.array(c) - np.array(ee)
    # target EE so the cup center sits above scale center
    top = scale[2] + 0.01
    tx = scale[0] - off[0]
    ty = scale[1] - off[1]
    tz_hover = 0.22
    move_ee([tx, ty, tz_hover], quat)
    # lower so the cup base is just above the scale (3 mm gap)
    tz = top + 0.045 - off[2] + 0.003
    move_ee([tx, ty, tz], quat, dyn=0.1)
    release()
    # retreat upward
    move_ee_relative([0, 0, 0.15])
    sleep(0.5)
