# Hand-written reference skill for cup_on_scale: top-down grasp, lift, move, lower, release.
# Uses only the skill API (agent/skills_api.py); run by tests/test_agent_loop.py as the loop's sanity check.

TOP_DOWN = (1.0, 0.0, 0.0, 0.0)   # quat_xyzw: fingers pointing down, EE x along base +x
CUP_H = 0.09
SCALE_HALF_H = 0.01
GRASP_ABOVE_CENTER = 0.02        # EE 2 cm above the cup center: pads mid-height, palm 1.3 cm above the rim
APPROACH = 0.12
PLACE_CLEARANCE = 0.005          # drop the cup from 5 mm above the scale top


def run():
    cup_pos, _ = get_object_pose("cup")
    scale_pos, _ = get_object_pose("scale")
    cx, cy, cz = cup_pos
    grasp_z = cz + GRASP_ABOVE_CENTER

    # approach from above, descend, grasp
    move_ee([cx, cy, grasp_z + APPROACH], TOP_DOWN)
    move_ee([cx, cy, grasp_z], TOP_DOWN)
    if not grasp():
        raise RuntimeError("grasp failed")

    # lift, carry over the scale
    move_ee([cx, cy, grasp_z + APPROACH])
    scale_top_z = scale_pos[2] + SCALE_HALF_H
    place_z = scale_top_z + CUP_H / 2 + GRASP_ABOVE_CENTER + PLACE_CLEARANCE   # EE height with the cup base on the scale
    move_ee([scale_pos[0], scale_pos[1], grasp_z + APPROACH])

    # lower, release, retreat straight up
    move_ee([scale_pos[0], scale_pos[1], place_z])
    release()
    move_ee([scale_pos[0], scale_pos[1], place_z + APPROACH])
