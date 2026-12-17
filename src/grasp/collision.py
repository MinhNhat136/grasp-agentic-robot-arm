"""Lọc va chạm tay kẹp với đám điểm cảnh (hợp đồng v0.2 §12.1 bước va chạm; ZMQ_PROTOCOL.md §4).

GraspGenX không lọc va chạm qua dây: client tự làm. 2000 điểm bề mặt tay kẹp nằm ở KHUNG GRASP, nên
biến đổi bằng `grasps_raw` (không bằng `tool_poses`: hai khung lệch Rz(90°), thân tay rộng 20 cm nằm trên
trục X của khung grasp). Khoảng hở của một grasp = khoảng cách nhỏ nhất từ các điểm tay kẹp tới điểm
cảnh gần nhất (cKDTree).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

UPPER_M = 0.05  # khoảng hở lớn hơn mức này trả inf: đủ cho mọi lề đang dùng (≤ 0,02 m), nhanh hơn nhiều


def hand_points(grasps_raw: np.ndarray, points_grasp: np.ndarray) -> np.ndarray:
    """(K, 4, 4) × (M, 3) ở khung grasp → (K, M, 3) ở hệ của grasp (base)."""
    G = np.asarray(grasps_raw, dtype=np.float64)
    return np.einsum("kij,mj->kmi", G[:, :3, :3], points_grasp) + G[:, None, :3, 3]


def min_clearance(
    grasps_raw: np.ndarray,
    scene_points: np.ndarray,
    points_grasp: np.ndarray,
    *,
    upper: float = UPPER_M,
    chunk: int = 64,
    tree: cKDTree | None = None,
) -> np.ndarray:
    """(K,) khoảng hở nhỏ nhất (m) giữa tay kẹp và cảnh; cảnh rỗng hoặc xa hơn `upper` → inf."""
    G = np.asarray(grasps_raw, dtype=np.float64)
    out = np.full(len(G), np.inf)
    if len(G) == 0 or len(scene_points) == 0:
        return out
    tree = tree or cKDTree(np.asarray(scene_points, dtype=np.float64))
    for s in range(0, len(G), chunk):
        W = hand_points(G[s : s + chunk], points_grasp)
        d = tree.query(W.reshape(-1, 3), k=1, distance_upper_bound=upper, workers=-1)[0]
        out[s : s + chunk] = d.reshape(len(W), -1).min(1)
    return out


class SceneCollision:
    """Một cKDTree dựng một lần cho đám điểm cảnh; dùng làm `clearance(grasps_raw)` của `run_funnel`."""

    def __init__(self, scene_points: np.ndarray, points_grasp: np.ndarray, upper: float = UPPER_M) -> None:
        self.scene = np.asarray(scene_points, dtype=np.float64).reshape(-1, 3)
        self.points_grasp = np.asarray(points_grasp, dtype=np.float64)
        self.upper = upper
        self.tree = cKDTree(self.scene) if len(self.scene) else None

    def __call__(self, grasps_raw: np.ndarray) -> np.ndarray:
        if self.tree is None:
            return np.full(len(grasps_raw), np.inf)
        return min_clearance(grasps_raw, self.scene, self.points_grasp, upper=self.upper, tree=self.tree)
