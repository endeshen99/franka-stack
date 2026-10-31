import math
import numpy as np


def _qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def _yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def run():
    cpos, cq = get_object_pose('cube')
    tpos, _ = get_object_pose('target')
    cpos = np.array(cpos, float)
    tpos = np.array(tpos, float)
    ee_pos, ee_q = get_ee_pose()
    ee_q = np.array(ee_q, float)

    # Fold cube yaw into +-45 deg of the current EE yaw
    d = _yaw(cq) - _yaw(ee_q)
    d = (d + math.pi / 4) % (math.pi / 2) - math.pi / 4
    qz = np.array([0, 0, math.sin(d / 2), math.cos(d / 2)])
    gq = _qmul(qz, ee_q)  # rotate about base z

    release()
    # Approach above the cube, aligned
    move_ee([cpos[0], cpos[1], 0.15], gq)
    # Descend: EE 2 cm above table so pads span 1-3 cm
    gz = 0.02
    move_ee([cpos[0], cpos[1], gz], gq)
    ok = grasp()
    if not ok or get_gripper_width() < 0.015 or get_gripper_width() > 0.05:
        release()
        move_ee([cpos[0], cpos[1], 0.15], gq)
        return
    # Cube centre offset relative to EE at grasp time (xy)
    ee_g, _ = get_ee_pose()
    off = cpos[:2] - np.array(ee_g[:2])

    move_ee([ee_g[0], ee_g[1], 0.12], gq)
    # Move so the cube centre is over the target centre
    goal = tpos[:2] - off
    move_ee([goal[0], goal[1], 0.12], gq)
    # Lower to just above the marker: EE z = marker top + cube half-edge + 5 mm offset + margin
    top = tpos[2] + 0.001
    move_ee([goal[0], goal[1], top + 0.04], gq)
    move_down_until_contact(0.012, force_n=3.0, dyn=0.03)
    release()
    pos, _ = get_ee_pose()
    move_ee([pos[0], pos[1], pos[2] + 0.1], gq)
