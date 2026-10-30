import math
import numpy as np

def run():
    cube_p, cube_q = get_object_pose('cube')
    tgt_p, _ = get_object_pose('target')
    x, y, z, w = cube_q
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    # fold to [-45, 45] deg (cube is symmetric under 90 deg)
    yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    q = (math.cos(yaw / 2), math.sin(yaw / 2), 0.0, 0.0)

    grasp_z = 0.02  # pads span 1-3 cm, straddling the cube's upper part
    hover = 0.12
    release()
    move_ee([cube_p[0], cube_p[1], hover], q)
    move_ee([cube_p[0], cube_p[1], grasp_z], q)
    ok = grasp()
    if not ok or get_gripper_width() < 0.02:
        release()
        move_ee([cube_p[0], cube_p[1], hover], q)
        return
    ee, _ = get_ee_pose()
    off = np.array([cube_p[0] - ee[0], cube_p[1] - ee[1]])  # cube offset in hand
    cube_dz = ee[2] - cube_p[2]  # EE height above cube center at grasp
    move_ee([ee[0], ee[1], hover])

    # move over target, compensating the in-hand offset
    ex = tgt_p[0] - off[0]
    ey = tgt_p[1] - off[1]
    move_ee([ex, ey, hover])
    place_z = 0.0165 + cube_dz  # EE z when cube center rests on marker
    move_ee([ex, ey, place_z + 0.03])
    move_down_until_contact(0.045)
    release()
    sleep(0.3)
    p, _ = get_ee_pose()
    move_ee([p[0], p[1], hover])
