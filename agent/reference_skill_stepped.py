# Hand-written reference skill for cup_on_scale, STEPPED variant: every move stays under 0.30 m (waypoint above
# the cup, midpoint on the carry). agent/reference_skill.py is the original single-move version; both pass under
# the default --max-move-m 0.45. Kept to show what a skill looks like when written for a tighter cap.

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

    # approach from above, descend, grasp. Every move stays under the 0.30 m per-move cap: from home
    # (0.31, 0, 0.49) go to a waypoint 0.40 m above the table first, then down.
    move_ee([cx, cy, 0.40], TOP_DOWN)
    move_ee([cx, cy, grasp_z + APPROACH], TOP_DOWN)
    move_ee([cx, cy, grasp_z], TOP_DOWN)
    if not grasp():
        raise RuntimeError("grasp failed")

    # lift, carry over the scale (via the midpoint: cup-to-scale can exceed 0.30 m)
    move_ee([cx, cy, grasp_z + APPROACH])
    scale_top_z = scale_pos[2] + SCALE_HALF_H
    place_z = scale_top_z + CUP_H / 2 + GRASP_ABOVE_CENTER + PLACE_CLEARANCE   # EE height with the cup base on the scale
    move_ee([(cx + scale_pos[0]) / 2, (cy + scale_pos[1]) / 2, grasp_z + APPROACH])
    move_ee([scale_pos[0], scale_pos[1], grasp_z + APPROACH])

    # lower, release, retreat straight up
    move_ee([scale_pos[0], scale_pos[1], place_z])
    release()
    move_ee([scale_pos[0], scale_pos[1], place_z + APPROACH])
