def _yaw(q):
    x, y, z, w = q
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw,
                     aw*bw - ax*bx - ay*by - az*bz])

def run():
    release()
    cpos, cq = get_object_pose('cube')
    tpos, _ = get_object_pose('target')
    epos, eq = get_ee_pose()
    # fold cube yaw into +-45 deg of the EE's current yaw
    d = _yaw(cq) - _yaw(eq)
    d = (d + math.pi / 4) % (math.pi / 2) - math.pi / 4
    qz = np.array([0.0, 0.0, math.sin(d / 2), math.cos(d / 2)])
    gq = _qmul(qz, np.array(eq))  # rotate about base z
    gq = gq / np.linalg.norm(gq)

    # approach above cube with aligned yaw, then descend: pads span 1-3 cm above table
    move_ee([cpos[0], cpos[1], 0.15], gq)
    move_ee([cpos[0], cpos[1], 0.02], gq)
    if not grasp() or get_gripper_width() < 0.015:
        release()
        move_ee([cpos[0], cpos[1], 0.15], gq)
        return
    move_ee([cpos[0], cpos[1], 0.12], gq)
    # carry over target (cube is centred between the pads)
    move_ee([tpos[0], tpos[1], 0.12], gq)
    # release EE height ~0.0225 (cube base on marker top 0.002); stop higher, then feel for contact
    move_ee([tpos[0], tpos[1], 0.055], gq)
    move_down_until_contact(0.05, force_n=1.5, dyn=0.03)
    release()
    pos, _ = get_ee_pose()
    move_ee([pos[0], pos[1], 0.15], gq)
