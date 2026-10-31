# Hand-written reference for cube_on_target (privileged API, honest-grasp safe: nothing is re-read after the grasp).
# Heights: the cube is 29 mm tall and the EE sits between the finger pads (pads +-1 cm, palm 3.3 cm above), so the
# grasp EE height is 2 cm above the surface the cube stands on; the place height is the same above the marker top.
import math


def run():
    cube_pos, cube_quat = get_object_pose("cube")
    target_pos, _ = get_object_pose("target")
    edge = 0.029
    surface_z = cube_pos[2] - edge / 2              # the table top under the cube
    marker_top = target_pos[2] + 0.001              # plate centre + half thickness
    grasp_z = surface_z + 0.02                      # pads span 1-3 cm above the table, palm clears the 2.9 cm cube
    place_z = marker_top + 0.02
    hover = 0.10

    # align the fingers with the cube's faces: the cube is symmetric every 90 deg, so fold its yaw into
    # [-45, 45) deg of the gripper's CURRENT yaw (at home the arm faces the objects, robot.py WORKSPACE_YAW);
    # folding around base +x instead would wind joint 7 toward its limit
    def yaw_of(q):
        x, y, z, w = q
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    _, ee_quat = get_ee_pose()
    yaw_ee = yaw_of(ee_quat)
    yaw = yaw_ee + ((yaw_of(cube_quat) - yaw_ee + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    # top-down orientation is quat_xyzw (1, 0, 0, 0) = a half turn about x; rotating it about the base z axis by
    # yaw gives q = qz(yaw) * qx(pi) = (cos(yaw/2), sin(yaw/2), 0, 0) in xyzw
    c, s = math.cos(yaw / 2), math.sin(yaw / 2)
    quat = [c, s, 0.0, 0.0]

    move_ee([cube_pos[0], cube_pos[1], grasp_z + hover], quat, dyn=0.3)
    move_ee([cube_pos[0], cube_pos[1], grasp_z], quat, dyn=0.15)
    ok = grasp(force=10.0)
    width = get_gripper_width()
    if not ok or not (0.015 < width < 0.045):
        release()
        move_ee([cube_pos[0], cube_pos[1], grasp_z + 0.005], quat, dyn=0.1)
        ok = grasp(force=10.0)
        width = get_gripper_width()
        if not ok or not (0.015 < width < 0.045):
            release()
            return
    move_ee([cube_pos[0], cube_pos[1], grasp_z + hover], quat, dyn=0.3)
    move_ee([target_pos[0], target_pos[1], place_z + hover], quat, dyn=0.3)
    if get_gripper_width() < 0.015:                 # dropped on the way
        return
    move_ee([target_pos[0], target_pos[1], place_z + 0.02], quat, dyn=0.15)
    move_down_until_contact(0.04, force_n=3.0, dyn=0.05)
    release()
    move_ee_relative([0.0, 0.0, 0.10], dyn=0.3)
