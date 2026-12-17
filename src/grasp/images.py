"""Ảnh chạc cho Claude (hợp đồng v0.2 §12.1, cột "Ảnh"): vẽ tối đa 8 grasp đầu lên ảnh `obs` tổ tiên.

Mỗi grasp là một hình chạc dựng từ `grasps_raw` (khung grasp, không phải `tool_poses`) và hình học tay
kẹp: cuống từ gốc tới lòng bàn tay (z = 0,0584, khớp ngón trong gripper.urdf), lòng bàn tay dọc trục khép X,
hai ngón ở x = ±max_opening/2 tới mút ngón (z = finger_end_m). Chiếu bằng `K` và `T_base_cam` (OpenCV).
Màu theo `confidence` (đỏ thấp → xanh lá cao), số `index` cạnh cuống.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from grasp.gripper_frames import GripperSpec

PALM_Z_M = 0.0584  # panda_finger_joint1/2: origin z = 0,0584 (GraspGenX gripper.urdf của franka_panda)
SHOWN = 8  # hợp đồng §12.1: tối đa 8 ứng viên đầu
IMAGE_SIZE = (640, 480)  # (rộng, cao), §9.6
FONT_FILE = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def project(points_base: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) điểm hệ base → (N, 2) pixel (u, v) và (N,) bool "nằm trước camera" (z_cam > 1 cm)."""
    P = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
    T_cam_base = np.linalg.inv(np.asarray(T_base_cam, dtype=np.float64))
    pc = P @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    front = pc[:, 2] > 0.01
    z = np.where(front, pc[:, 2], 1.0)
    K = np.asarray(K, dtype=np.float64)
    uv = np.stack([K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2]], axis=1)
    return uv, front


def fork_points(spec: GripperSpec) -> np.ndarray:
    """6 điểm của hình chạc ở khung grasp: gốc, lòng bàn tay (giữa, trái, phải), mút ngón trái, phải."""
    h, palm, tip = spec.max_opening_m / 2, PALM_Z_M, spec.finger_end_m
    return np.array([[0, 0, 0], [0, 0, palm], [-h, 0, palm], [h, 0, palm], [-h, 0, tip], [h, 0, tip]], float)


FORK_SEGMENTS = ((0, 1), (2, 3), (2, 4), (3, 5))  # cuống, lòng bàn tay, ngón trái, ngón phải


def fork_lines(grasps_raw: np.ndarray, spec: GripperSpec) -> np.ndarray:
    """(K, 4, 4) khung grasp → (K, 4, 2, 3): 4 đoạn thẳng của mỗi chạc, hệ base."""
    G = np.asarray(grasps_raw, dtype=np.float64).reshape(-1, 4, 4)
    pts = np.einsum("kij,mj->kmi", G[:, :3, :3], fork_points(spec)) + G[:, None, :3, 3]
    return np.stack([pts[:, [a, b]] for a, b in FORK_SEGMENTS], axis=1)


def confidence_color(conf: float) -> tuple[int, int, int]:
    """0,4 trở xuống: đỏ; 0,9 trở lên: xanh lá; giữa: nội suy qua vàng."""
    t = float(np.clip((conf - 0.4) / 0.5, 0.0, 1.0))
    red, green = np.array([230, 40, 40]), np.array([40, 210, 70])
    yellow = np.array([240, 200, 40])
    c = red + (yellow - red) * (t / 0.5) if t < 0.5 else yellow + (green - yellow) * ((t - 0.5) / 0.5)
    return tuple(int(round(v)) for v in c)


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(str(FONT_FILE), size)
    except OSError:
        return ImageFont.load_default(size)


LABEL_BOX = (14, 17)  # (rộng, cao) pixel của một nhãn 1 chữ số, cỡ chữ 15


def place_label(anchor: tuple[float, float], taken: list[tuple[float, float]]) -> tuple[float, float]:
    """Góc trên-trái của nhãn gần `anchor` (gốc cuống) nhất mà không đè nhãn đã đặt: thử lần lượt 8 hướng trên
    các vòng bán kính tăng dần 18, 36, 54… pixel."""
    w, h = LABEL_BOX
    x0, y0 = anchor[0] + 4, anchor[1] - 18
    for ring in range(12):
        r = 18.0 * ring
        for ang in (0, 45, 315, 90, 270, 135, 225, 180) if ring else (0,):
            x, y = x0 + r * np.cos(np.radians(ang)), y0 - r * np.sin(np.radians(ang))
            if all(abs(x - px) >= w or abs(y - py) >= h for px, py in taken):
                return (x, y)
    return (x0, y0)


def draw_forks(
    rgb: np.ndarray,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    grasps_raw: np.ndarray,
    confidences: np.ndarray,
    spec: GripperSpec,
    shown: int = SHOWN,
) -> tuple[np.ndarray, list[tuple[int, tuple[float, float]]]]:
    """Vẽ tối đa `shown` grasp đầu (đã xếp theo confidence giảm dần). Trả ảnh (H, W, 3) uint8 và danh sách
    (index, vị trí nhãn). Vẽ ngược thứ tự để chạc index 0 nằm trên cùng; nhãn trùng chỗ thì dịch sang phải."""
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _font(15)
    n = min(shown, len(grasps_raw))
    lines = fork_lines(np.asarray(grasps_raw)[:n], spec)
    visible, labels, leaders = {}, [], []
    for k in range(n):  # nhãn theo thứ tự index: index 0 được chỗ gần gốc cuống nhất
        uv, front = project(lines[k].reshape(-1, 3), K, T_base_cam)
        if not front.all():
            continue
        anchor = (float(uv[0, 0]), float(uv[0, 1]))
        spot = place_label(anchor, [p for _, p in labels])
        if np.hypot(spot[0] + 5 - anchor[0], spot[1] + 8 - anchor[1]) > 20:  # nhãn bị đẩy xa: kẻ đường dẫn
            leaders.append((k, anchor, (spot[0] + 5, spot[1] + 8)))
        visible[k] = uv
        labels.append((k, spot))
    for k in reversed(list(visible)):
        color = confidence_color(float(confidences[k]))
        for s in range(len(FORK_SEGMENTS)):
            a, b = visible[k][2 * s], visible[k][2 * s + 1]
            draw.line([tuple(a), tuple(b)], fill=(0, 0, 0), width=5)
            draw.line([tuple(a), tuple(b)], fill=color, width=3)
    for k, a, b in leaders:
        draw.line([a, b], fill=confidence_color(float(confidences[k])), width=1)
    for k, anchor in reversed(labels):
        color = confidence_color(float(confidences[k]))
        draw.text(anchor, str(k), fill=color, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    legend = f"{n} grasp đầu · màu: đỏ = tin cậy thấp, xanh lá = cao"
    draw.text((8, 8), legend, fill=(255, 255, 255), font=_font(13), stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(img), labels


def png_bytes(image: np.ndarray, size: tuple[int, int] = IMAGE_SIZE) -> bytes:
    """PNG đúng cỡ ảnh trả cho Claude (640×480); ảnh khác cỡ thì co giãn."""
    img = Image.fromarray(np.asarray(image, dtype=np.uint8))
    if img.size != size:
        img = img.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
