def run():
    cpos, cq = get_object_pose('cube')
    tpos, _ = get_object_pose('target')
    # cube yaw from quaternion, folded to [-45, 45] deg (cube symmetric by 90 deg)
    x, y, z, w = cq
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    q90 = math.pi / 2
    yaw = (yaw + q90 / 2) % q90 - q90 / 2
    quat = (math.cos(yaw / 2), math.sin(yaw / 2), 0.0, 0.0)

    release()
    # move above the cube with aligned yaw
    move_ee([cpos[0], cpos[1], 0.15], quat)
    # descend: EE 2 cm above table, pads span 1-3 cm
    ee_z = cpos[2] + 0.0055
    move_ee([cpos[0], cpos[1], ee_z], quat)
    ok = grasp()
    if not ok or get_gripper_width() < 0.02 or get_gripper_width() > 0.05:
        release()
        move_ee([cpos[0], cpos[1], 0.15], quat)
        return
    # lift
    move_ee([cpos[0], cpos[1], 0.12], quat)
    # transfer over target (cube centered between pads in xy)
    move_ee([tpos[0], tpos[1], 0.12], quat)
    # lower so cube base is ~4 mm above marker top (EE = base + 0.0145 + 0.0055)
    top = tpos[2] + 0.001
    move_ee([tpos[0], tpos[1], top + 0.020 + 0.004], quat)
    release()
    sleep(0.3)
    move_ee([tpos[0], tpos[1], 0.15], quat)
