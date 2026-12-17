"""Client mỏng của GraspGenX ZMQ server: REQ/REP, msgpack, không import graspgenx hay torch.

Giao thức dây: graspgenx/runtime/ZMQ_PROTOCOL.md. Mỗi lời gọi một socket REQ mới (LINGER 0, có hết giờ),
nên một lần hết giờ không làm kẹt lời gọi sau. Mảng numpy đi theo quy ước msgpack-numpy; khi giải mã chỉ
nhận dtype số (`kind` rỗng), không bao giờ dùng pickle.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import msgpack
import msgpack_numpy
import numpy as np
import zmq

HEALTH_TIMEOUT_S = 3.0  # hợp đồng §9.3: GraspGenX không trả health trong 3 s → BACKEND_UNAVAILABLE
CALL_TIMEOUT_S = 60.0
DENSITIES = ("sparse", "dense", "dense-topandside")


class GraspGenXUnavailable(RuntimeError):
    """Server không trả lời trong thời hạn (tắt, sai cổng, hoặc đang bận quá lâu)."""


class GraspGenXError(RuntimeError):
    """Server trả {"error": ...} hoặc trả lời sai dạng."""


@dataclass(frozen=True)
class RawGrasps:
    """Mọi grasp bộ sinh trả về, chưa lọc, chưa xếp: khung grasp trong hệ của đám điểm gửi đi."""

    grasps: np.ndarray  # (K, 4, 4) float64
    confidences: np.ndarray  # (K,) float64
    branch: np.ndarray  # (K,) str: "diff" | "obb"
    infer_ms: float | None = None

    def __len__(self) -> int:
        return len(self.confidences)

    @staticmethod
    def concat(a: RawGrasps, b: RawGrasps) -> RawGrasps:
        return RawGrasps(
            np.concatenate([a.grasps, b.grasps]),
            np.concatenate([a.confidences, b.confidences]),
            np.concatenate([a.branch, b.branch]),
            (a.infer_ms or 0.0) + (b.infer_ms or 0.0),
        )


def pack(payload: dict[str, Any]) -> bytes:
    return msgpack.packb(payload, use_bin_type=True, default=msgpack_numpy.encode)


def _decode(obj: dict) -> Any:
    if b"nd" not in obj:
        return obj
    if obj.get(b"kind", b"") != b"":
        raise GraspGenXError("từ chối mảng dtype object/struct (msgpack-numpy sẽ dùng pickle)")
    data = np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"type"]))
    return data.reshape(obj[b"shape"]).copy() if obj[b"nd"] is True else data[0]


def unpack(raw: bytes) -> Any:
    return msgpack.unpackb(raw, raw=False, object_hook=_decode)


class GraspGenXClient:
    def __init__(self, addr: str = "tcp://127.0.0.1:5556", timeout_s: float = CALL_TIMEOUT_S) -> None:
        self.addr, self.timeout_s = addr, timeout_s

    def call(self, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        """Một request → một response. Lỗi phía server → GraspGenXError; hết giờ → GraspGenXUnavailable."""
        ms = int(1000 * (timeout_s or self.timeout_s))
        sock = zmq.Context.instance().socket(zmq.REQ)
        try:
            sock.setsockopt(zmq.LINGER, 0)
            sock.setsockopt(zmq.RCVTIMEO, ms)
            sock.setsockopt(zmq.SNDTIMEO, ms)
            sock.connect(self.addr)
            sock.send(pack(payload))
            resp = unpack(sock.recv())
        except zmq.error.Again as exc:
            raise GraspGenXUnavailable(f"GraspGenX {self.addr} không trả lời trong {ms} ms") from exc
        finally:
            sock.close(0)
        if not isinstance(resp, dict):
            raise GraspGenXError(f"trả lời không phải map msgpack: {type(resp).__name__}")
        if "error" in resp:
            raise GraspGenXError(str(resp["error"]))
        return resp

    def health(self) -> bool:
        try:
            timeout = min(self.timeout_s, HEALTH_TIMEOUT_S)
            return self.call({"action": "health"}, timeout).get("status") == "ok"
        except (GraspGenXUnavailable, GraspGenXError):
            return False

    def metadata(self) -> dict[str, Any]:
        return self.call({"action": "metadata"}, min(self.timeout_s, HEALTH_TIMEOUT_S))

    def infer_object(
        self,
        points: np.ndarray,
        sweep_volume_params: dict[str, Any],
        num_grasps: int = 200,
        density: str = "sparse",
        planner: str = "graspmoe",
    ) -> RawGrasps:
        """Action `infer_object`: server trả MỌI grasp (không lọc, không xếp). Không gửi grasp_threshold,
        topk_num_grasps, gripper_name (server từ chối các khóa này)."""
        pts = np.ascontiguousarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0 or not np.isfinite(pts).all():
            raise ValueError(f"points phải là (N, 3) hữu hạn, N > 0; nhận {pts.shape}")
        if density not in DENSITIES:
            raise ValueError(f"density phải thuộc {DENSITIES}, nhận {density!r}")
        t0 = time.perf_counter()
        resp = self.call(
            {
                "action": "infer_object",
                "point_cloud": pts,
                "sweep_volume_params": dict(sweep_volume_params),
                "planner": planner,
                "num_grasps": int(num_grasps),
                "moe_obb_density": density,
            }
        )
        grasps = np.asarray(resp["grasps"], dtype=np.float64).reshape(-1, 4, 4)
        conf = np.asarray(resp["confidences"], dtype=np.float64).reshape(-1)
        tags = resp.get("branch_tags") or ["diff"] * len(conf)
        if not (len(grasps) == len(conf) == len(tags)):
            raise GraspGenXError(
                f"số grasp {len(grasps)}, confidence {len(conf)}, branch {len(tags)} lệch nhau"
            )
        infer_ms = (resp.get("timing") or {}).get("infer_ms", 1000 * (time.perf_counter() - t0))
        return RawGrasps(grasps, conf, np.asarray(tags, dtype="<U4"), float(infer_ms))
