# Perception limits (honest-grasp mode)

Object poses come from a camera. Once `grasp()` has been called, `get_object_pose()` keeps returning the pose observed at the moment of the grasp until `release()`: an object inside the hand is occluded and cannot be tracked. Plan the placement from that last observed pose plus geometry (where the end-effector was when it grasped, how far it has moved since), not from a re-measurement after lifting. Use `is_grasped()` and `get_gripper_width()` to verify the grasp and detect a drop.
