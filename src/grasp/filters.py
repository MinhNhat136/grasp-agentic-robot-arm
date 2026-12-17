"""Chuỗi lọc grasp của `generate_grasps` (hợp đồng v0.2 §12.1, kèm sửa đổi (a) của v0.2.2).

Thứ tự cố định, mỗi bước ghi số còn lại vào `funnel`:
  sinh → hướng tiến (gọi lại `dense-topandside` khi thiếu) → vùng làm việc → tin cậy (0,7 → 0,5 → top 20)
  → bề rộng (loại width_m ≥ 0,075 m; null giữ) → va chạm (lề 0,010 → 0,005 m) → xếp hạng (top 32).
Va chạm tính ở `collision.py`; ở đây chỉ nhận một hàm trả khoảng hở nhỏ nhất của từng grasp.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from grasp.gripper_frames import GripperSpec
from grasp.zmq_client import RawGrasps

APPROACH_KEEP = {"any": ("top", "oblique", "side"), "top": ("top",), "side": ("side",)}
WORKSPACE = {"x": (0.20, 0.85), "y": (-0.50, 0.50), "z_max": 0.60}  # §9.7; z min = table_z
FINGER_ABOVE_TABLE_M = 0.003
CONF_RELAXED = 0.5
MIN_CANDIDATES = 8
TOPK = 20
MAX_WIDTH_M = 0.075  # sửa đổi (a) v0.2.2
MARGIN_M, MARGIN_RELAXED_M = 0.010, 0.005
KEEP_MAX = 32
FUNNEL_KEYS = (
    "generated",
    "after_approach",
    "after_workspace",
    "after_confidence",
    "after_width",
    "after_collision",
    "kept",
)


def approach_theta_deg(grasps: np.ndarray) -> np.ndarray:
    """θ = góc giữa +Z của grasp (hướng tiến) và −Z của base, độ."""
    return np.degrees(np.arccos(np.clip(-np.asarray(grasps)[:, 2, 2], -1.0, 1.0)))


def approach_class(theta: np.ndarray) -> np.ndarray:
    """top θ ≤ 30°; oblique 30° < θ < 60°; side 60° ≤ θ ≤ 105°; below θ > 105° (luôn loại)."""
    cls = np.full(np.shape(theta), "side", dtype="<U7")
    cls[theta <= 30] = "top"
    cls[(theta > 30) & (theta < 60)] = "oblique"
    cls[theta > 105] = "below"
    return cls


def workspace_ok(grasps: np.ndarray, spec: GripperSpec, table_z: float, workspace=WORKSPACE) -> np.ndarray:
    """TCP trong vùng làm việc và mút ngón cao hơn mặt bàn ít nhất 3 mm."""
    tcp, tip = spec.tcp(grasps), spec.finger_end(grasps)
    (x0, x1), (y0, y1) = workspace["x"], workspace["y"]
    in_box = (
        (tcp[:, 0] >= x0)
        & (tcp[:, 0] <= x1)
        & (tcp[:, 1] >= y0)
        & (tcp[:, 1] <= y1)
        & (tcp[:, 2] >= table_z)
        & (tcp[:, 2] <= workspace["z_max"])
    )
    return in_box & (tip[:, 2] >= table_z + FINGER_ABOVE_TABLE_M)


def width_m(grasps: np.ndarray, obj: np.ndarray, spec: GripperSpec, chunk: int = 128) -> np.ndarray:
    """Bề rộng theo trục khép X của phần vật nằm trong hộp quét lúc mở; dưới 10 điểm → NaN (null)."""
    G = np.asarray(grasps, dtype=np.float64)
    P = np.asarray(obj, dtype=np.float64)
    half = np.asarray(spec.sweep_volume_params["extents_open"]) / 2
    center = np.asarray(spec.sweep_volume_params["offset_open"])
    out = np.full(len(G), np.nan)
    if len(P) == 0:
        return out
    for s in range(0, len(G), chunk):
        g = G[s : s + chunk]
        local = np.einsum("kji,knj->kni", g[:, :3, :3], P[None] - g[:, None, :3, 3])  # (k, N, 3) khung grasp
        inside = np.all(np.abs(local - center) <= half, axis=2)
        x = local[..., 0]
        w = np.where(inside, x, -np.inf).max(1) - np.where(inside, x, np.inf).min(1)
        out[s : s + chunk] = np.where(inside.sum(1) >= 10, w, np.nan)
    return out


@dataclass(frozen=True)
class Features:
    theta: np.ndarray
    cls: np.ndarray
    ws_ok: np.ndarray
    width: np.ndarray


def features(grasps: np.ndarray, obj: np.ndarray, spec: GripperSpec, table_z: float) -> Features:
    theta = approach_theta_deg(grasps)
    return Features(
        theta, approach_class(theta), workspace_ok(grasps, spec, table_z), width_m(grasps, obj, spec)
    )


@dataclass(frozen=True)
class FunnelResult:
    kept: np.ndarray  # chỉ số vào tập đã sinh, giảm dần theo confidence, tối đa 32
    funnel: dict[str, int]
    confidence_rule: str  # threshold | relaxed | topk
    threshold_used: float | None
    collision_margin_used: float
    densified: bool
    warnings: tuple[str, ...]


def confidence_step(cand: np.ndarray, conf: np.ndarray, min_confidence: float):
    """Giữ conf ≥ min_confidence; còn < 8 → 0,5; vẫn < 8 → 20 điểm cao nhất."""
    c = conf[cand]
    sel = cand[c >= min_confidence]
    if len(sel) >= MIN_CANDIDATES:
        return sel, "threshold", float(min_confidence)
    sel = cand[c >= CONF_RELAXED]
    if len(sel) >= MIN_CANDIDATES:
        return sel, "relaxed", CONF_RELAXED
    return cand[np.argsort(-c, kind="stable")[:TOPK]], "topk", None


def filter_chain(
    conf: np.ndarray,
    feats: Features,
    clearance_fn: Callable[[np.ndarray], np.ndarray],
    *,
    approach: str = "any",
    min_confidence: float = 0.7,
    max_width: float | None = MAX_WIDTH_M,
    densified: bool = False,
) -> FunnelResult:
    """Bước 2..6 trên tập đã sinh. `clearance_fn(chỉ số)` trả khoảng hở nhỏ nhất (m) của các grasp đó.
    `max_width=None` tắt bước bề rộng (đúng chuỗi v0.2.1, để so với số liệu derisk)."""
    conf = np.asarray(conf, dtype=np.float64)
    idx = np.arange(len(conf))
    fun = {"generated": len(conf)}
    warnings = ["densified"] if densified else []
    a = idx[np.isin(feats.cls, APPROACH_KEEP[approach])]
    fun["after_approach"] = len(a)
    w = a[feats.ws_ok[a]]
    fun["after_workspace"] = len(w)
    c, rule, threshold = confidence_step(w, conf, min_confidence)
    fun["after_confidence"] = len(c)
    if rule != "threshold":
        warnings.append(f"confidence_{rule}")
    if max_width is not None:
        too_wide = feats.width[c] >= max_width  # NaN (null) so sánh ra False: được giữ
        if too_wide.any():
            warnings.append("too_wide_removed")
        c = c[~too_wide]
    fun["after_width"] = len(c)
    clear = np.asarray(clearance_fn(c), dtype=np.float64) if len(c) else np.zeros(0)
    col, margin = c[clear >= MARGIN_M], MARGIN_M
    if len(col) < MIN_CANDIDATES:
        col, margin = c[clear >= MARGIN_RELAXED_M], MARGIN_RELAXED_M
        warnings.append("collision_margin_relaxed")
    fun["after_collision"] = len(col)
    kept = col[np.argsort(-conf[col], kind="stable")][:KEEP_MAX]
    fun["kept"] = len(kept)
    return FunnelResult(kept, fun, rule, threshold, margin, densified, tuple(warnings))


def run_funnel(
    generate: Callable[[int, str], RawGrasps],
    obj: np.ndarray,
    spec: GripperSpec,
    table_z: float,
    clearance: Callable[[np.ndarray], np.ndarray],
    *,
    approach: str = "any",
    min_confidence: float = 0.7,
    num_samples: int = 200,
    max_width: float | None = MAX_WIDTH_M,
) -> tuple[FunnelResult, RawGrasps]:
    """Bước 1..6. `generate(num_samples, density)` gọi bộ sinh; `clearance(grasps_raw)` trả khoảng hở.
    `approach ≠ any` mà lớp đó còn < 8 → gọi lại MỘT lần với `dense-topandside`, gộp, làm lại bước 1–2."""
    raw = generate(num_samples, "sparse")
    feats = features(raw.grasps, obj, spec, table_z)
    densified = False
    if approach != "any" and np.isin(feats.cls, APPROACH_KEEP[approach]).sum() < MIN_CANDIDATES:
        raw = RawGrasps.concat(raw, generate(num_samples, "dense-topandside"))
        feats = features(raw.grasps, obj, spec, table_z)
        densified = True
    result = filter_chain(
        raw.confidences,
        feats,
        lambda i: clearance(raw.grasps[i]),
        approach=approach,
        min_confidence=min_confidence,
        max_width=max_width,
        densified=densified,
    )
    return result, raw
