from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE_XML = REPO_ROOT / "xmls" / "scenes" / "motoman_vla_shelf.xml"

FPS = 10


TORSO_JOINT = "torso_joint_b1"
ARM_JOINTS = [
    "arm_right_joint_1_s",
    "arm_right_joint_2_l",
    "arm_right_joint_3_e",
    "arm_right_joint_4_u",
    "arm_right_joint_5_r",
    "arm_right_joint_6_b",
    "arm_right_joint_7_t",
]
GRIPPER_JOINT = "finger_joint"
MJ_PREFIX = "motoman_"


STATE_NAMES = ARM_JOINTS + [GRIPPER_JOINT]
ACTION_NAMES = ARM_JOINTS + [GRIPPER_JOINT]
STATE_DIM = ACTION_DIM = len(STATE_NAMES)


TORSO_POS = 1.25


REST_Q = np.array([-0.22, 1.16, 0.41, 1.82, -1.33, -1.51, 0.57])


HOME_Q = np.array([-0.40148, 1.21119, 0.76937, 2.12761, -1.36448, -1.67554, 0.26404])


GRIPPER_ACTUATOR = "2_2f85_fingers_actuator"
GRIPPER_CTRL_MAX = 255.0
GRIPPER_DRIVER_JOINTS = ["2_2f85_right_driver_joint", "2_2f85_left_driver_joint"]
GRIPPER_DRIVER_MAX = 0.8
EE_SITE = "2_2f85_pinch"


POLICY_CAMERAS = ["right_cam", "wrist_cam"]
IMAGE_HW = (256, 256)


CUBE_COLORS = {
    "red": (0.85, 0.12, 0.10),
    "green": (0.10, 0.65, 0.20),
    "blue": (0.10, 0.25, 0.85),
    "yellow": (0.95, 0.80, 0.10),
}
PLATE_COLORS = {
    "orange": (0.95, 0.50, 0.10),
    "purple": (0.55, 0.20, 0.70),
    "white": (0.92, 0.92, 0.92),
}
N_CUBES = 3
N_PLATES = 2
CUBE_HALF = 0.025
PLATE_RADIUS = 0.05
SHELF_FLOOR_Z = 1.251


SPAWN_X = (-0.12, 0.28)
SPAWN_Y = (0.78, 0.95)

STACK_SPAWN_X = (-0.10, 0.24)
STACK_SPAWN_Y = (0.74, 0.86)


MAX_JOINT_STEP = 0.25
