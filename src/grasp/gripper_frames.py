"""Bảng tay kẹp và phép đổi khung grasp → tool frame (hợp đồng v0.2 §9.7; QUYET_DINH Q13).

Module này là chủ DUY NHẤT của phép đổi khung: `motion` đọc `tool_poses.npy` và không nhân thêm phép quay nào.
Khung grasp của GraspGenX (franka_panda): gốc = gốc link `panda_hand`, +Z hướng tiến dọc ngón, +X hướng khép.
`T_base_hand = T_base_grasp @ Rz(+90°)`, tịnh tiến 0, nhân bên phải [graspgenx/runtime/ZMQ_PROTOCOL.md §5].
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

import numpy as np

RZ90 = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class GripperSpec:
    name: str
    tool_frame: str
    T_grasp_tool: np.ndarray  # (4, 4), nhân bên phải
    tcp_offset_m: float  # gốc khung grasp → điểm giữa hai đầu ngón, dọc +Z
    finger_end_m: float  # gốc khung grasp → mút ngón, dọc +Z
    max_opening_m: float
    symmetric: bool
    collision_points_frame: str
    collision_points_file: str  # trong grasp/data/, (M, 3) ở khung grasp
    sweep_volume_params: dict[str, Any] = field(default_factory=dict)  # gửi kèm infer_object

    def meta(self) -> dict[str, Any]:
        """Khóa `gripper` trong meta.json của handle `grasps` (hợp đồng §15), đúng bảng §9.7."""
        return {
            "name": self.name,
            "tool_frame": self.tool_frame,
            "T_grasp_tool": self.T_grasp_tool.tolist(),
            "tcp_offset_m": self.tcp_offset_m,
            "finger_end_m": self.finger_end_m,
            "max_opening_m": self.max_opening_m,
            "symmetric": self.symmetric,
            "collision_points_frame": self.collision_points_frame,
        }

    def tool_poses(self, grasps_raw: np.ndarray) -> np.ndarray:
        """(K, 4, 4) khung grasp → (K, 4, 4) float64 pose của tool frame (`panda_hand`) trong cùng hệ."""
        return np.asarray(grasps_raw, dtype=np.float64) @ self.T_grasp_tool

    def point_at(self, grasps_raw: np.ndarray, z: float) -> np.ndarray:
        """Điểm [0, 0, z] của khung grasp, đổi sang hệ base: (K, 3)."""
        g = np.asarray(grasps_raw, dtype=np.float64)
        return g[:, :3, 3] + g[:, :3, 2] * z

    def tcp(self, grasps_raw: np.ndarray) -> np.ndarray:
        return self.point_at(grasps_raw, self.tcp_offset_m)

    def finger_end(self, grasps_raw: np.ndarray) -> np.ndarray:
        return self.point_at(grasps_raw, self.finger_end_m)

    def collision_points(self) -> np.ndarray:
        """Điểm bề mặt tay kẹp ở KHUNG GRASP (biến đổi bằng grasps_raw, không bằng tool_poses)."""
        ref = resources.files(__package__) / "data" / self.collision_points_file
        with resources.as_file(ref) as path:
            return np.load(path).astype(np.float64)


FRANKA_PANDA = GripperSpec(
    name="franka_panda",
    tool_frame="panda_hand",
    T_grasp_tool=RZ90,
    tcp_offset_m=0.1034,
    finger_end_m=0.1137,
    max_opening_m=0.08,
    symmetric=True,
    collision_points_frame="grasp",
    collision_points_file="franka_panda_collision_points_2000.npy",
    sweep_volume_params={
        "extents_open": [0.08, 0.018, 0.018],
        "offset_open": [0.0, 0.0, 0.1034],
        "extents_mid": [0.04, 0.018, 0.018],
        "offset_mid": [0.0, 0.0, 0.1034],
        "gripper_type": 0,
        "fingertip_depth": 0.1034,
    },
)

GRIPPERS = {FRANKA_PANDA.name: FRANKA_PANDA}


def get_gripper(name: str | None = None) -> GripperSpec:
    """Tra bảng theo tên (mặc định `FRANKA_GRIPPER`, rồi `franka_panda`)."""
    key = name or os.environ.get("FRANKA_GRIPPER", "").strip() or "franka_panda"
    if key not in GRIPPERS:
        raise KeyError(f"tay kẹp {key!r} không có trong bảng §9.7; có: {sorted(GRIPPERS)}")
    return GRIPPERS[key]
