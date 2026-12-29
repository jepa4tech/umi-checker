"""UMI kit routing and the native GenRobot sensor profile."""

UMI_KITS = frozenset({"genrobot", "gopro_umi"})

PROFILE = "genrobot_umi_v1"
NS = 1_000_000_000
SIDECAR_SUFFIXES = frozenset({".yaml", ".yml", ".json", ".toml", ".xml", ".npz"})
# The immutable receipt and the worker's generation checks must stay bounded.
MAX_SIDECARS = 128
GRIPPERS = ("gripper_left", "gripper_right")
HEAD_CAMERAS = {index: "head" if index == 2 else f"head_cam{index}" for index in (2, 0, 1, 3, 4, 5)}
CAMERAS = (*HEAD_CAMERAS.values(), *GRIPPERS)
IMU_COLUMNS = tuple(f"{signal}_{axis}" for signal in ("accel", "gyro") for axis in "xyz")
REQUIRED_HZ = {
    **{(pos, "rgb"): 30 for pos in CAMERAS},
    **{(pos, "raw_imu"): 200 for pos in ("head", *GRIPPERS)},
    **{(pos, "encoder"): 50 for pos in GRIPPERS},
}


def raw_bytes(receipt: dict) -> int:
    """All objects prep reads from a registered recording, including calibration evidence."""
    return sum(obj["size"] for section in ("objects", "sidecars") for obj in receipt.get(section, {}).values())
