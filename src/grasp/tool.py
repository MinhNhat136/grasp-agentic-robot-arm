"""Tool `generate_grasps` (hợp đồng v0.2 §12.1, handle `grasps` §15, sửa đổi 0.2.2 và 0.2.5).

Đọc handle `cloud` (`points.npy`, `scene_points.npy`, `table_z`), gọi GraspGenX qua client mỏng, chạy
chuỗi lọc của `filters.run_funnel`, ghi handle `grasps` (nguyên tử, qua `RunStore` của bản chép
`contract_rt`), vẽ ảnh chạc lên ảnh `obs` tổ tiên. Lỗi có mã: `ToolError`; `contract_rt.contract_tool` gói
thành khung kết quả 0.2.
0.2.5 (Q42, quyết định D4): mỗi ứng viên có `closing_view_cos` (trục khép so với tia nhìn ngang của camera
của `obs` tổ tiên); `rank="view_closing"` xếp lại 32 grasp đã giữ theo nó (hàm `rank_kept`).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
from PIL import Image

from grasp import config
from grasp.collision import SceneCollision
from grasp.contract_rt import (
    ROBOT_BASE_FRAME,
    SHOWN_CANDIDATES,
    ErrorCode,
    RunStore,
    ToolError,
    ToolOutput,
    closing_view_cos,
    param_problems,
    rank_order,
)
from grasp.filters import approach_class, approach_theta_deg, run_funnel, width_m
from grasp.gripper_frames import GripperSpec, get_gripper
from grasp.images import draw_forks, png_bytes
from grasp.zmq_client import GraspGenXClient, GraspGenXError, GraspGenXUnavailable, RawGrasps

HINT_START = "người vận hành chạy graspgenx/runtime/start_server.sh rồi gọi lại đúng lời gọi này"


class Generator(Protocol):
    def health(self) -> bool: ...
    def metadata(self) -> dict[str, Any]: ...
    def infer_object(
        self, points: np.ndarray, sweep_volume_params: dict[str, Any], num_grasps: int, density: str
    ) -> RawGrasps: ...


def unavailable(message: str) -> ToolError:
    return ToolError(ErrorCode.BACKEND_UNAVAILABLE, message, HINT_START, details={"backend": "graspgenx"})


def _none_if_nan(v: float) -> float | None:
    return None if not np.isfinite(v) else float(v)


def rank_kept(
    tool_poses: np.ndarray, conf: np.ndarray, cam_xyz: np.ndarray, rank: str
) -> tuple[list[int], list[float]]:
    """§12.1 bước 7 (0.2.5): `closing_view_cos` của từng grasp đã giữ (theo thứ tự vào, tức tin cậy giảm
    dần) và thứ tự chỉ số theo `rank` (`rank_order` của contract_rt: `view_closing` = cos giảm dần, hòa thì
    tin cậy, rồi chỉ số)."""
    cos = [closing_view_cos(T, cam_xyz) for T in np.asarray(tool_poses, dtype=np.float64)]
    return rank_order(cos, np.asarray(conf, dtype=np.float64), rank), cos


class GraspTool:
    """Một đối tượng cho một server; đọc env (FRANKA_RUN_DIR, FRANKA_GRASPGENX_ADDR, FRANKA_GRIPPER)."""

    def __init__(self, env: Mapping[str, str] | None = None, client: Generator | None = None) -> None:
        self.env = os.environ if env is None else env
        self.client = client

    def _client(self) -> Generator:
        return self.client or GraspGenXClient(config.graspgenx_addr(self.env))

    def generate_grasps(
        self,
        cloud_id: str,
        approach: str = "any",
        min_confidence: float = 0.7,
        num_samples: int = 200,
        rank: str = "confidence",
    ) -> ToolOutput:
        params = {
            "approach": approach,
            "min_confidence": min_confidence,
            "num_samples": num_samples,
            "rank": rank,
        }
        problems = param_problems("generate_grasps", {"cloud_id": cloud_id, **params})
        if problems:
            raise ToolError(
                ErrorCode.INVALID_ARGUMENT,
                "; ".join(problems),
                "approach ∈ any | top | side; min_confidence ∈ [0,5; 0,95]; num_samples nguyên ∈ [50; 2000]; "
                "rank ∈ confidence | view_closing",
            )
        store = RunStore.from_env(self.env)
        cloud = store.open(cloud_id, kind="cloud")
        spec = get_gripper(config.gripper_name(self.env))
        client = self._client()
        if not client.health():
            raise unavailable(f"GraspGenX không trả lời health trong 3 s ({config.graspgenx_addr(self.env)})")
        try:
            fake = bool((client.metadata().get("model") or {}).get("fake"))
        except GraspGenXUnavailable as exc:
            raise unavailable(str(exc)) from None
        return self._run(store, cloud, spec, client, params, fake)

    def _run(self, store, cloud, spec: GripperSpec, client: Generator, params, fake: bool) -> ToolOutput:
        """Chuỗi lọc §12.1 trên đám điểm của handle `cloud`; không còn grasp nào → NO_GRASPS."""
        points = np.load(cloud.path / "points.npy").astype(np.float64)
        scene = np.load(cloud.path / "scene_points.npy").astype(np.float64)
        table_z = float(cloud.meta["table_z"])

        def generate(n: int, density: str) -> RawGrasps:
            try:
                return client.infer_object(points, spec.sweep_volume_params, n, density)
            except GraspGenXUnavailable as exc:
                raise unavailable(str(exc)) from None
            except GraspGenXError as exc:
                raise ToolError(ErrorCode.INTERNAL, f"GraspGenX báo lỗi: {exc}") from None

        result, raw = run_funnel(
            generate,
            points,
            spec,
            table_z,
            SceneCollision(scene, spec.collision_points()),
            approach=params["approach"],
            min_confidence=float(params["min_confidence"]),
            num_samples=int(params["num_samples"]),
        )
        funnel = {k: int(v) for k, v in result.funnel.items()}
        if len(result.kept) == 0:
            raise ToolError(
                ErrorCode.NO_GRASPS,
                "không còn grasp nào sau chuỗi lọc: " + ", ".join(f"{k}={v}" for k, v in funnel.items()),
                "xem details.funnel: bước nào về 0 thì làm theo bảng NO_GRASPS của skill",
                details={"funnel": funnel},
            )
        return self._write(store, cloud, spec, raw, result, funnel, points, params, fake)

    def _write(
        self, store, cloud, spec: GripperSpec, raw, result, funnel, points, params, fake
    ) -> ToolOutput:
        obs = store.ancestor(cloud.id, "obs")
        cam = json.loads((obs.path / "camera.json").read_text())
        cam_xyz = np.asarray(cam["T_base_cam"], dtype=np.float64)[:3, 3]
        G = np.asarray(raw.grasps[result.kept], dtype=np.float64)
        conf = np.asarray(raw.confidences[result.kept], dtype=np.float64)
        order, cos = rank_kept(spec.tool_poses(G), conf, cam_xyz, params["rank"])
        G, conf, branch = G[order], conf[order], np.asarray(raw.branch[result.kept])[order]
        cos = [cos[i] for i in order]
        classes = approach_class(approach_theta_deg(G))
        widths = [_none_if_nan(w) for w in width_m(G, points, spec)]
        cands = [
            {"approach": str(c), "branch": str(b), "width_m": w, "closing_view_cos": v}
            for c, b, w, v in zip(classes, branch, widths, cos, strict=True)
        ]
        meta = {
            "count": len(G),
            "generator": "mock" if fake else "graspgenx",
            "gripper": spec.meta(),
            "params": {
                "approach": params["approach"],
                "min_confidence": float(params["min_confidence"]),
                "num_samples": int(params["num_samples"]),
                "rank": params["rank"],
            },
            "confidence_rule": result.confidence_rule,
            "threshold_used": result.threshold_used,
            "collision_margin_used": result.collision_margin_used,
            "densified": bool(result.densified),
            "funnel": funnel,
            **{k: cloud.meta.get(k) for k in ("world_id", "seq", "table_z")},
        }
        with store.create(
            "grasps", created_by="grasp", parents=[cloud.id], frame_id=ROBOT_BASE_FRAME, **meta
        ) as h:
            np.save(h.path / "grasps_raw.npy", G)
            np.save(h.path / "tool_poses.npy", spec.tool_poses(G))
            np.save(h.path / "confidences.npy", conf.astype(np.float32))
            (h.path / "candidates.json").write_text(json.dumps(cands, indent=1))
        tcp = spec.tcp(G)
        shown = [
            {"index": k, "confidence": float(conf[k]), "tcp": tcp[k].tolist(), **cands[k]}
            for k in range(min(len(G), SHOWN_CANDIDATES))
        ]
        data = {
            "grasps_id": h.id,
            "cloud_id": cloud.id,
            "count": len(G),
            "confidence_max": float(conf.max()),
            "confidence_min": float(conf.min()),
            "confidence_rule": result.confidence_rule,
            "threshold_used": result.threshold_used,
            "collision_margin_used": result.collision_margin_used,
            "densified": bool(result.densified),
            "funnel": funnel,
            "candidates": shown,
            "gripper": spec.name,
            "generator": meta["generator"],
            "rank": params["rank"],
            "warnings": list(result.warnings),
        }
        rgb = np.asarray(Image.open(obs.path / "rgb.png").convert("RGB"))
        image = draw_forks(rgb, cam["K"], cam["T_base_cam"], G, conf, spec)[0]  # 8 chạc đầu theo thứ tự rank
        return ToolOutput(data, [png_bytes(image)])
