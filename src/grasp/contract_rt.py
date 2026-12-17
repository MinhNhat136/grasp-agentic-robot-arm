# contract_rt 0.2.5: hợp đồng tool 0.2 (TOOL_CONTRACT.md §8–§17)
# + giao thức sim daemon 1 (sim/notes/daemon_rpc.md)
# Sinh tự động bởi `make release-contract` trong supervisor/ từ supervisor/src/supervisor/contract/
# {envelope,store,schemas,handles,simrpc,seed}.py. KHÔNG sửa tay: lỗi thì báo S0, S0 phát hành bản kế tiếp.
"""contract_rt: khung kết quả 0.2, kho handle, schema 11 tool, bộ kiểm 7 loại handle,
client sim daemon, kho mồi. Bắt buộc: numpy. Tùy phần: jsonschema (kiểm schema), pillow (ảnh),
pyzmq (SimClient), mcp (gói kết quả).
"""

from __future__ import annotations

import base64
import functools
import inspect
import json
import math
import os
import re
import secrets
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from mcp_types import CallToolResult

CONTRACT_RT_VERSION = "0.2.5"

# ======================================== envelope.py

CONTRACT_VERSION = "0.2"


class ErrorCode(StrEnum):
    """Mã lỗi có kiểu (tập đóng, TOOL_CONTRACT.md §9.3): Claude và baseline chọn cách thử lại theo mã."""

    INVALID_ARGUMENT = "INVALID_ARGUMENT"  # đúng kiểu nhưng sai nghĩa, hoặc số ngoài miền (§11–§14)
    UNKNOWN_HANDLE = "UNKNOWN_HANDLE"  # handle không có trong kho của lần chạy
    WRONG_HANDLE_KIND = "WRONG_HANDLE_KIND"  # handle có, nhưng sai loại
    NO_DETECTION = "NO_DETECTION"  # không có vật nào khớp câu truy vấn
    EMPTY_MASK = "EMPTY_MASK"  # mô hình trả mask rỗng
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"  # model, sim daemon, GraspGenX, nguồn phát lại chưa sẵn sàng
    INTERNAL = "INTERNAL"  # lỗi không lường trước (bug); server vẫn phải sống
    SPARSE_CLOUD = "SPARSE_CLOUD"  # đám điểm của vật < 300 điểm sau khi lọc
    NO_GRASPS = "NO_GRASPS"  # chuỗi lọc grasp không còn ứng viên nào
    NO_FEASIBLE_PLAN = "NO_FEASIBLE_PLAN"  # không ứng viên nào lập được quỹ đạo
    START_BLOCKED = "START_BLOCKED"  # tư thế hiện tại va chạm, kể cả sau khi thử thoát
    STALE_HANDLE = "STALE_HANDLE"  # thế giới đã đổi từ lúc tạo handle
    UNSAFE_PLAN = "UNSAFE_PLAN"  # daemon kiểm lại plan trong thế giới hiện tại và từ chối
    ATTEMPT_LIMIT = "ATTEMPT_LIMIT"  # đã đủ 3 lần thử gắp trong lần chạy


class ToolError(Exception):
    """Tool ném lỗi này để trả một kết quả lỗi có mã; mọi ngoại lệ khác thành INTERNAL.

    `details` (chỉ truyền bằng tên) là dữ liệu có cấu trúc của từng mã (§9.3), vd. {"num_points": 120}.
    """

    def __init__(
        self, code: ErrorCode, message: str, hint: str = "", *, details: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.code, self.message, self.hint = ErrorCode(code), message, hint
        self.details = None if details is None else dict(details)


@dataclass(frozen=True)
class Envelope:
    """Khung kết quả của mọi tool: thành công thì có data, lỗi thì có error, không bao giờ cả hai."""

    ok: bool
    data: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    timing_ms: float = 0.0
    contract: str = CONTRACT_VERSION

    @classmethod
    def success(cls, data: dict[str, Any], timing_ms: float = 0.0) -> Envelope:
        return cls(True, dict(data), None, timing_ms)

    @classmethod
    def failure(cls, err: ToolError, timing_ms: float = 0.0) -> Envelope:
        error = {"code": str(err.code), "message": err.message, "hint": err.hint}
        if err.details is not None:  # không có details thì khung lỗi y như v0.1
            error["details"] = err.details
        return cls(False, None, error, timing_ms)

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "data": self.data,
            "error": self.error,
            "timing_ms": round(self.timing_ms, 1),
            "contract": self.contract,
        }


ENVELOPE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["ok", "data", "error", "timing_ms", "contract"],
    "additionalProperties": False,
    "properties": {
        "ok": {"type": "boolean"},
        "data": {"type": ["object", "null"]},
        "error": {
            "type": ["object", "null"],
            "required": ["code", "message", "hint"],
            "additionalProperties": False,
            "properties": {
                "code": {"enum": [c.value for c in ErrorCode]},
                "message": {"type": "string", "minLength": 1},
                "hint": {"type": "string"},
                "details": {"type": "object"},
            },
        },
        "timing_ms": {"type": "number", "minimum": 0},
        "contract": {"const": CONTRACT_VERSION},
    },
    "if": {"properties": {"ok": {"const": True}}},
    "then": {"properties": {"data": {"type": "object"}, "error": {"type": "null"}}},
    "else": {"properties": {"data": {"type": "null"}, "error": {"type": "object"}}},
}


BLOCKING_KINDS = (
    "table",
    "robot_stand",
    "bin",
    "object",
    "self",
    "finger_box",
)  # kind của daemon, không tên vật
FUNNEL_KEYS = (
    "generated",
    "after_approach",
    "after_workspace",
    "after_confidence",
    "after_width",  # 0.2.2 (QUYET_DINH Q26): loại width_m ≥ 0,075 m, giữa tin cậy và va chạm
    "after_collision",
    "kept",
)
REJECTED_KEYS = (
    "unreachable",
    "in_collision",
    "too_close",
    "advance_blocked",
    "lift_blocked",
    "workspace",
    "avoided",
    "excluded",
)
PLANNER_STATUSES = ("UNREACHABLE", "IN_COLLISION", "TOO_CLOSE", "START_IN_COLLISION", "PATH_FAILED")


def _closed(**props: Any) -> dict[str, Any]:
    """Object có đúng các khóa này, không thừa không thiếu."""
    return {"type": "object", "required": list(props), "additionalProperties": False, "properties": props}


_COUNT = {"type": "integer", "minimum": 0}
_KINDS = {"type": "array", "items": {"enum": list(BLOCKING_KINDS)}}
FUNNEL_SCHEMA = _closed(**{k: _COUNT for k in FUNNEL_KEYS})
REJECTED_SCHEMA = _closed(**{k: _COUNT for k in REJECTED_KEYS})
# §9.3, cột `details`. Mã không có ở đây thì không được có details.
DETAILS_SCHEMAS = {
    "BACKEND_UNAVAILABLE": _closed(
        backend={"enum": ["sim_daemon", "graspgenx", "replay", "run_dir", "model"]}
    ),
    "SPARSE_CLOUD": _closed(num_points=_COUNT),
    "NO_GRASPS": _closed(funnel=FUNNEL_SCHEMA),
    "NO_FEASIBLE_PLAN": {
        "oneOf": [
            _closed(
                tried=_COUNT,
                rejected=REJECTED_SCHEMA,
                blocking_kinds={
                    "type": "object",
                    "propertyNames": {"enum": list(BLOCKING_KINDS)},
                    "additionalProperties": _COUNT,
                },
            ),  # plan_grasp
            _closed(status={"enum": [*PLANNER_STATUSES, "WORKSPACE"]}),  # plan_motion
        ]
    },
    "START_BLOCKED": _closed(blocking_kinds=_KINDS),
    "STALE_HANDLE": _closed(reason={"enum": ["world", "seq", "start"]}),
    "UNSAFE_PLAN": _closed(
        segment={"type": "string", "minLength": 1},
        check={"enum": ["collision", "workspace"]},
        blocking_kinds=_KINDS,
    ),
    "ATTEMPT_LIMIT": _closed(attempts=_COUNT),
}
# Mã mới của v0.2 luôn kèm details (skill đọc chúng, §16.1);
# BACKEND_UNAVAILABLE thì tùy chọn (server v0.1 không có)
DETAILS_REQUIRED = frozenset(DETAILS_SCHEMAS) - {"BACKEND_UNAVAILABLE"}


def details_problems(code: str, details: Mapping[str, Any] | None) -> list[str]:
    """Chỗ sai của `error.details` so với bảng §9.3 cho mã `code`."""
    import jsonschema  # nhập muộn: contract_rt phải import được chỉ với numpy

    if details is None:
        return [f"{code}: thiếu error.details"] if code in DETAILS_REQUIRED else []
    if code not in DETAILS_SCHEMAS:
        return [f"{code}: mã này không có error.details (§9.3), nhận {sorted(details)}"]
    validator = jsonschema.Draft202012Validator(DETAILS_SCHEMAS[code])
    return [
        f"{code}: details/{'/'.join(map(str, e.path))}: {e.message}" for e in validator.iter_errors(details)
    ]


class WarningCode(StrEnum):
    """Giá trị được phép trong `data.warnings` (tập đóng, §9.4); thêm giá trị là đổi hợp đồng."""

    FEW_POINTS = "few_points"
    WORLD_UNVERIFIED = "world_unverified"
    ROBOT_ACTED_SINCE_OBSERVATION = "robot_acted_since_observation"
    CONFIDENCE_RELAXED = "confidence_relaxed"
    CONFIDENCE_TOPK = "confidence_topk"
    TOO_WIDE_REMOVED = "too_wide_removed"  # 0.2.2 (Q26): bước bề rộng đã loại ≥ 1 ứng viên
    COLLISION_MARGIN_RELAXED = "collision_margin_relaxed"
    DENSIFIED = "densified"
    RETREAT_INSERTED = "retreat_inserted"
    SLIP_DETECTED = "slip_detected"


# Cột "Tool" của bảng §9.4; tool không có tên ở đây chỉ được có danh sách rỗng
TOOL_WARNINGS = {
    "object_point_cloud": {"few_points"},
    "generate_grasps": {
        "confidence_relaxed",
        "confidence_topk",
        "too_wide_removed",
        "collision_margin_relaxed",
        "densified",
    },
    "plan_grasp": {"world_unverified", "robot_acted_since_observation"},
    "plan_motion": {"world_unverified", "retreat_inserted"},
    "execute_plan": {"world_unverified", "slip_detected"},
}
# Cột "Server" của bảng §9.3: mã chung cho mọi server và mã riêng của từng server
COMMON_ERRORS = ("INVALID_ARGUMENT", "UNKNOWN_HANDLE", "WRONG_HANDLE_KIND", "BACKEND_UNAVAILABLE", "INTERNAL")
SERVER_ERRORS = {
    "perception": ("NO_DETECTION", "EMPTY_MASK", "SPARSE_CLOUD"),
    "grasp": ("NO_GRASPS",),
    "motion": ("NO_FEASIBLE_PLAN", "START_BLOCKED", "STALE_HANDLE"),
    "execution": ("STALE_HANDLE", "UNSAFE_PLAN", "ATTEMPT_LIMIT"),
}


def warnings_problems(tool: str, warnings: Any) -> list[str]:
    """Chỗ sai của `data.warnings`: phải là danh sách, mỗi giá trị thuộc phần của `tool` trong §9.4."""
    if not isinstance(warnings, list):
        return [f"{tool}: warnings phải là danh sách, nhận {type(warnings).__name__}"]
    allowed = TOOL_WARNINGS.get(tool, set())
    return [
        f"{tool}: warning {w!r} không thuộc {sorted(allowed)} (§9.4)" for w in warnings if w not in allowed
    ]


def error_allowed(server: str, code: str) -> bool:
    return code in COMMON_ERRORS or code in SERVER_ERRORS.get(server, ())


def to_call_tool_result(envelope: Envelope, images: Sequence[bytes] = ()) -> CallToolResult:
    """Cùng một JSON ở khối chữ đầu và structuredContent; isError = not ok; ảnh PNG theo sau (video 01)."""
    from mcp_types import CallToolResult, ImageContent, TextContent  # nhập muộn (contract_rt)

    payload = envelope.to_json()
    content: list[TextContent | ImageContent] = [
        TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))
    ]
    content += [
        ImageContent(type="image", data=base64.b64encode(png).decode("ascii"), mime_type="image/png")
        for png in images
    ]
    return CallToolResult(content=content, structured_content=payload, is_error=not envelope.ok)


@dataclass(frozen=True)
class ToolOutput:
    """Kết quả thành công của một hàm tool: dữ liệu cho Claude, kèm ảnh PNG để Claude nhìn (tùy chọn)."""

    data: dict[str, Any]
    images: Sequence[bytes] = ()


def contract_tool(fn):
    """Bọc hàm tool: đo thời gian, đổi ToolError (kèm details) và mọi ngoại lệ thành Envelope lỗi, gói thành
    CallToolResult. Hàm gốc trả dict hoặc ToolOutput. Chữ ký tham số giữ nguyên để MCPServer sinh inputSchema.
    """
    from mcp_types import CallToolResult  # nhập muộn (contract_rt)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> CallToolResult:
        t0 = time.perf_counter()
        images: Sequence[bytes] = ()
        try:
            out = fn(*args, **kwargs)
            out = out if isinstance(out, ToolOutput) else ToolOutput(out)
            envelope, images = Envelope.success(out.data, _ms(t0)), out.images
        except ToolError as e:
            envelope = Envelope.failure(e, _ms(t0))
        except Exception as e:  # server không được sập vì một lời gọi hỏng
            envelope = Envelope.failure(ToolError(ErrorCode.INTERNAL, f"{type(e).__name__}: {e}"), _ms(t0))
        return to_call_tool_result(envelope, images)

    wrapper.__signature__ = inspect.signature(fn).replace(return_annotation=CallToolResult)
    return wrapper


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


class ContractViolation(AssertionError):
    """Kết quả tool không đúng hợp đồng; `problems` liệt kê từng chỗ sai."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def parse_call_tool_result(result: CallToolResult) -> Envelope:
    """Đọc lại Envelope từ một CallToolResult, kiểm luật gói, schema 0.2 và details theo mã; sai thì ném
    ContractViolation."""
    import jsonschema  # nhập muộn (contract_rt)

    problems = _packing_problems(result)
    structured = result.structured_content
    if structured is not None:
        validator = jsonschema.Draft202012Validator(ENVELOPE_SCHEMA)
        schema_errors = [f"sai schema: {e.message}" for e in validator.iter_errors(structured)]
        problems += schema_errors
        if isinstance(structured.get("ok"), bool) and bool(result.is_error) != (not structured["ok"]):
            problems.append(f"isError={result.is_error} nhưng ok={structured['ok']}")
        error = structured.get("error")
        if not schema_errors and isinstance(error, dict):
            problems += details_problems(error["code"], error.get("details"))
    if problems:
        raise ContractViolation(problems)
    return Envelope(**structured)


def _packing_problems(result: CallToolResult) -> list[str]:
    problems = []
    if result.structured_content is None:
        problems.append("thiếu structuredContent")
    first = result.content[0] if result.content else None
    if first is None or first.type != "text":
        return [*problems, "khối đầu tiên của content phải là chữ (JSON của khung kết quả)"]
    try:
        if json.loads(first.text) != result.structured_content:
            problems.append("JSON ở phần chữ khác structuredContent")
    except json.JSONDecodeError:
        problems.append("phần chữ không phải JSON")
    return problems


# ======================================== store.py

KINDS = ("obs", "obj", "mask", "cloud", "grasps", "plan", "exec")
HANDLE_RE = re.compile(rf"^({'|'.join(KINDS)})_[0-9a-f]{{8}}$")
RUN_DIR_ENV = "FRANKA_RUN_DIR"


@dataclass(frozen=True)
class Handle:
    """Một handle đã ghi xong: thư mục dữ liệu `path` và nội dung meta.json."""

    id: str
    kind: str
    path: Path
    meta: dict[str, Any]


class RunStore:
    """Kho handle của một lần chạy: mỗi handle là thư mục <root>/<handle>/ có meta.json.

    Ghi vào thư mục tạm `.tmp-<handle>` rồi đổi tên: handle chỉ xuất hiện khi đã ghi đủ, lỗi giữa chừng không
    để lại gì (đổi tên thư mục trong cùng một ổ đĩa là nguyên tử).
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> RunStore:
        """Kho của lần chạy hiện tại: mọi server của một lần chạy nhận cùng FRANKA_RUN_DIR."""
        if not env.get(RUN_DIR_ENV):
            raise ToolError(
                ErrorCode.BACKEND_UNAVAILABLE,
                f"server chưa được cấu hình biến môi trường {RUN_DIR_ENV} (thư mục kho của lần chạy)",
                "người vận hành cần đặt FRANKA_RUN_DIR trong cấu hình MCP rồi khởi động lại",
                details={"backend": "run_dir"},
            )
        return cls(Path(env[RUN_DIR_ENV]))

    @contextmanager
    def create(
        self,
        kind: str,
        *,
        created_by: str,
        parents: Sequence[str] = (),
        frame_id: str | None = None,
        **fields: Any,
    ) -> Iterator[Handle]:
        """Tạo handle mới; ghi file dữ liệu vào `handle.path` bên trong khối `with`."""
        if kind not in KINDS:
            raise ValueError(f"loại handle không có trong hợp đồng: {kind!r}")
        for parent in parents:
            self.open(parent)
        handle_id = f"{kind}_{secrets.token_hex(4)}"
        meta = {
            "handle": handle_id,
            "kind": kind,
            "created_by": created_by,
            "parents": list(parents),
            "frame_id": frame_id,
            "created_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "contract": CONTRACT_VERSION,
            **fields,
        }
        tmp = self.root / f".tmp-{handle_id}"
        tmp.mkdir()
        try:
            yield Handle(handle_id, kind, tmp, meta)
            (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            tmp.rename(self.root / handle_id)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def open(self, handle_id: str, kind: str | Sequence[str] | None = None) -> Handle:
        """Mở một handle đã ghi xong; `kind` là loại (hoặc các loại) mà tool chấp nhận."""
        meta_file = self.root / handle_id / "meta.json"
        if not HANDLE_RE.fullmatch(handle_id) or not meta_file.is_file():
            raise ToolError(
                ErrorCode.UNKNOWN_HANDLE,
                f"không có handle {handle_id!r} trong lần chạy này",
                "dùng đúng handle do một tool trước đó trả về (dạng obs_1a2b3c4d); không tự đặt handle",
            )
        meta = json.loads(meta_file.read_text())
        allowed = (kind,) if isinstance(kind, str) else tuple(kind or ())
        if allowed and meta["kind"] not in allowed:
            raise ToolError(
                ErrorCode.WRONG_HANDLE_KIND,
                f"{handle_id} là handle loại {meta['kind']}, tool này cần loại {' hoặc '.join(allowed)}",
                "xem lại tool nào trả về loại handle cần dùng",
            )
        return Handle(handle_id, meta["kind"], meta_file.parent, meta)

    def ancestor(self, handle_id: str, kind: str) -> Handle:
        """Tổ tiên gần nhất có loại `kind`, đi ngược theo `parents` (vd. ảnh gốc của một mask)."""
        todo = list(self.open(handle_id).meta["parents"])
        while todo:
            h = self.open(todo.pop(0))
            if h.kind == kind:
                return h
            todo += h.meta["parents"]
        raise LookupError(f"{handle_id} không có tổ tiên loại {kind}")


# ======================================== schemas.py

# ----------------------------------------------------------------------------- hằng số dùng chung (§9.7)
ROBOT_BASE_FRAME = "panda_link0"
CAMERAS = ("table_cam", "wrist_cam")
IMAGE_SIZE = (640, 480)  # (rộng, cao) của mọi ảnh trả cho Claude
HOME_Q_DEG = (0.0, -45.0, 0.0, -135.0, 0.0, 90.0, 45.0)
FINGER_OPEN_M = 0.04
SCENE_BOUNDS = (0.15, -0.55, -0.02, 0.95, 0.55, 0.60)
TABLE_Z_REPLAY_V1 = 0.003  # bàn trong bản export perception_rgbd_v1 cao hơn 3 mm
FINGER_ABOVE_TABLE_M = 0.003
SPARSE_CLOUD_MIN_POINTS = 300
FEW_POINTS_BELOW = 500
MAX_SCENE_POINTS = 50_000
MAX_GRASPS = 32
MAX_WIDTH_M = 0.075  # 0.2.2 (Q26): loại ứng viên width_m ≥ ngưỡng này (§12.1 bước 5)
SHOWN_CANDIDATES = 8
RANKS = ("confidence", "view_closing")  # 0.2.5 (Q42): cách xếp ứng viên của generate_grasps
HOLDING_GAP_M = (0.002, 0.078)
SLIP_WARN_M = 0.005
MAX_ATTEMPTS = 3
GRIPPERS = {
    "franka_panda": {
        "name": "franka_panda",
        "tool_frame": "panda_hand",
        "T_grasp_tool": [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "tcp_offset_m": 0.1034,
        "finger_end_m": 0.1137,
        "max_opening_m": 0.08,
        "symmetric": True,
        "collision_points_frame": "grasp",
    }
}


def workspace_box(table_z: float) -> tuple[float, ...]:
    """Vùng làm việc của TCP [xmin, ymin, zmin, xmax, ymax, zmax]; giá trị cuối do daemon trả trong `ping`."""
    return (0.20, -0.50, table_z, 0.85, 0.50, 0.60)


# ----------------------------------------------------------------------------- 11 tool trên 4 server (§8)
SERVER_TOOLS = {
    "perception": ("capture_observation", "detect_objects", "segment_object", "object_point_cloud"),
    "grasp": ("generate_grasps",),
    "motion": ("plan_grasp", "plan_motion"),
    "execution": ("execute_plan", "check_grasp", "set_gripper", "robot_state"),
}
TOOL_SERVER = {tool: server for server, tools in SERVER_TOOLS.items() for tool in tools}
# tham số theo đúng thứ tự trong chữ ký; tham số không có trong TOOL_DEFAULTS là bắt buộc
TOOL_PARAMS = {
    "capture_observation": ("camera",),
    "detect_objects": ("obs_id", "queries"),
    "segment_object": ("object_id",),
    "object_point_cloud": ("mask_id",),
    "generate_grasps": ("cloud_id", "approach", "min_confidence", "num_samples", "rank"),
    "plan_grasp": ("grasps_id", "prefer", "only", "exclude", "avoid_exec", "lift_m"),
    "plan_motion": ("target", "back_m"),
    "execute_plan": ("plan_id", "speed"),
    "check_grasp": ("hold_s", "camera"),
    "set_gripper": ("action",),
    "robot_state": (),
}
TOOL_DEFAULTS = {
    "capture_observation": {},
    "detect_objects": {},
    "segment_object": {},
    "object_point_cloud": {},
    "generate_grasps": {"approach": "any", "min_confidence": 0.7, "num_samples": 200, "rank": "confidence"},
    "plan_grasp": {"prefer": [], "only": False, "exclude": [], "avoid_exec": [], "lift_m": 0.15},
    "plan_motion": {"back_m": 0.10},
    "execute_plan": {"speed": 0.5},
    "check_grasp": {"hold_s": 1.0, "camera": "table_cam"},
    "set_gripper": {},
    "robot_state": {},
}
NO_IMAGE_TOOLS = ("plan_motion", "set_gripper", "robot_state")


def expected_images(tool: str, data: Mapping[str, Any]) -> int:
    """Số ảnh khi ok (§9.6): execute_plan có 0 ảnh khi và chỉ khi stop_reason = "backend_lost"."""
    if tool == "execute_plan":
        return 0 if data.get("stop_reason") == "backend_lost" else 1
    return 0 if tool in NO_IMAGE_TOOLS else 1


def _in(lo: float, hi: float, *, open_lo: bool = False) -> Any:
    return lambda v: isinstance(v, int | float) and (lo < v if open_lo else lo <= v) and v <= hi


_HANDLE_RE = re.compile(r"^(obs|obj|mask|cloud|grasps|plan|exec)_[0-9a-f]{8}$")
_INDEXES = lambda v: isinstance(v, list) and all(isinstance(i, int) and i >= 0 for i in v)  # noqa: E731
# miền của từng tham số (§11–§14); ngoài miền → INVALID_ARGUMENT
PARAM_DOMAINS = {
    ("capture_observation", "camera"): lambda v: v in CAMERAS,
    ("detect_objects", "queries"): lambda v: isinstance(v, list) and len(v) > 0,
    ("generate_grasps", "approach"): lambda v: v in ("any", "top", "side"),
    ("generate_grasps", "min_confidence"): _in(0.5, 0.95),
    ("generate_grasps", "num_samples"): lambda v: isinstance(v, int) and 50 <= v <= 2000,
    ("generate_grasps", "rank"): lambda v: v in RANKS,
    ("plan_grasp", "prefer"): _INDEXES,
    ("plan_grasp", "exclude"): _INDEXES,
    ("plan_grasp", "avoid_exec"): lambda v: (
        isinstance(v, list)
        and all(isinstance(h, str) and h.startswith("exec_") and _HANDLE_RE.match(h) for h in v)
    ),
    ("plan_grasp", "lift_m"): _in(0.13, 0.25),
    ("plan_motion", "target"): lambda v: v in ("home", "retreat"),
    ("plan_motion", "back_m"): _in(0.03, 0.20),
    ("execute_plan", "speed"): _in(0.0, 1.0, open_lo=True),
    ("check_grasp", "hold_s"): _in(0.0, 5.0, open_lo=True),
    ("check_grasp", "camera"): lambda v: v in CAMERAS,
    ("set_gripper", "action"): lambda v: v in ("open", "close"),
}


def param_problems(tool: str, args: Mapping[str, Any]) -> list[str]:
    """Tham số đúng kiểu nhưng ngoài miền của hợp đồng; server đổi danh sách khác rỗng thành INVALID_ARGUMENT.

    Kiểm phụ thuộc vào handle (index ngoài 0..count−1, avoid_exec không phải plan gắp) là việc của server.
    """
    merged = {**TOOL_DEFAULTS[tool], **args}
    problems = [f"{tool}: thiếu tham số {p}" for p in TOOL_PARAMS[tool] if p not in merged]
    for (t, name), ok in PARAM_DOMAINS.items():
        if t == tool and name in merged and not ok(merged[name]):
            problems.append(f"{tool}: {name} = {merged[name]!r} ngoài miền của hợp đồng")
    if tool == "plan_grasp" and merged.get("only") and not merged.get("prefer"):
        problems.append("plan_grasp: only = true thì prefer phải khác rỗng")
    return problems


def _h(kind: str) -> dict[str, Any]:
    return {"type": "string", "pattern": f"^{kind}_[0-9a-f]{{8}}$"}


def _req(**props: Any) -> dict[str, Any]:
    """Object phải có đủ các khóa liệt kê; server được thêm khóa khác (như v0.1)."""
    return {"type": "object", "required": list(props), "properties": props}


def _null(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


_NUM = {"type": "number"}
_COUNT0 = {"type": "integer", "minimum": 0}
_PROB = {"type": "number", "minimum": 0, "maximum": 1}
_VEC3 = {"type": "array", "items": _NUM, "minItems": 3, "maxItems": 3}
_PX_BOX = {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 4, "maxItems": 4}
_WARN = {"type": "array", "items": {"type": "string"}}
_APPROACH = {"enum": ["top", "oblique", "side"]}
_SEGMENT = _req(
    name={"type": "string", "minLength": 1},
    type={"enum": ["trajectory", "gripper", "wait"]},
    duration_s={"type": "number", "minimum": 0},
)
_GRIPPER_STATE = _req(gap_m=_NUM, holding={"type": "boolean"})
_GRASP_CHECK = _req(
    gap_after_close_m=_null(_NUM),
    gap_after_lift_m=_null(_NUM),
    gap_after_hold_m=_null(_NUM),
    slip_m=_null(_NUM),
    tcp_lift_m=_null(_NUM),
    expected_width_m=_null(_NUM),
    gap_vs_expected_m=_null(_NUM),
    holding={"type": "boolean"},
)
_EXEC_SEGMENT = _req(
    name={"type": "string"},
    started={"type": "boolean"},
    completed={"type": "boolean"},
    duration_s=_NUM,
    max_track_err_m=_null(_NUM),
    final_pos_err_m=_null(_NUM),
    gap_end_m=_null(_NUM),
)
_CANDIDATE_V01 = _req(object_id=_h("obj"), mark=_COUNT0, box=_PX_BOX, score=_PROB, query={"type": "string"})
DATA_SCHEMAS = {
    # ba tool của v0.1, giữ nguyên (§8)
    "capture_observation": _req(
        obs_id=_h("obs"),
        camera={"enum": list(CAMERAS)},
        width={"type": "integer", "minimum": 1},
        height={"type": "integer", "minimum": 1},
        frame_id={"const": ROBOT_BASE_FRAME},
    ),
    "detect_objects": _req(
        obs_id=_h("obs"),
        queries={"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1},
        candidates={"type": "array", "minItems": 1, "items": _CANDIDATE_V01},
    ),
    "segment_object": _req(
        mask_id=_h("mask"),
        object_id=_h("obj"),
        obs_id=_h("obs"),
        area_px={"type": "integer", "minimum": 1},
        box=_PX_BOX,
        mask_score=_PROB,
    ),
    # §11.2
    "object_point_cloud": _req(
        cloud_id=_h("cloud"),
        mask_id=_h("mask"),
        obs_id=_h("obs"),
        num_points={"type": "integer", "minimum": SPARSE_CLOUD_MIN_POINTS},
        centroid=_VEC3,
        bbox_min=_VEC3,
        bbox_max=_VEC3,
        extent=_VEC3,
        num_scene_points={"type": "integer", "minimum": 0, "maximum": MAX_SCENE_POINTS},
        frame_id={"const": ROBOT_BASE_FRAME},
        table_z=_NUM,
        warnings=_WARN,
    ),
    # §12.1
    "generate_grasps": _req(
        grasps_id=_h("grasps"),
        cloud_id=_h("cloud"),
        count={"type": "integer", "minimum": 1, "maximum": MAX_GRASPS},
        confidence_max=_PROB,
        confidence_min=_PROB,
        confidence_rule={"enum": ["threshold", "relaxed", "topk"]},
        threshold_used=_null(_PROB),
        collision_margin_used={"enum": [0.01, 0.005]},
        densified={"type": "boolean"},
        funnel=_req(**{k: _COUNT0 for k in FUNNEL_KEYS}),
        candidates={
            "type": "array",
            "maxItems": SHOWN_CANDIDATES,
            "items": _req(
                index=_COUNT0,
                confidence=_PROB,
                tcp=_VEC3,
                approach=_APPROACH,
                branch={"enum": ["diff", "obb"]},
                width_m=_null(_NUM),
                closing_view_cos=_PROB,  # 0.2.5 (Q42)
            ),
        },
        gripper={"type": "string"},
        generator={"enum": ["graspgenx", "heuristic", "mock"]},
        rank={"enum": list(RANKS)},  # 0.2.5 (Q42): tham số rank đã dùng
        warnings=_WARN,
    ),
    # §13.1
    "plan_grasp": _req(
        plan_id=_h("plan"),
        grasps_id=_h("grasps"),
        plan_kind={"const": "grasp"},
        grasp_index=_COUNT0,
        selection={"enum": ["preferred", "goalset"]},
        confidence=_PROB,
        flipped={"type": "boolean"},
        approach=_APPROACH,
        segments={"type": "array", "items": _SEGMENT},
        duration_s=_NUM,
        pregrasp_distance_m={"enum": [0.10, 0.15, 0.07]},
        lift_m={"type": "number", "minimum": 0.13, "maximum": 0.25},
        width_m=_null(_NUM),
        min_clearance_m=_NUM,
        tried={"type": "integer", "minimum": 1},
        rejected=_req(**{k: _COUNT0 for k in REJECTED_KEYS}),
        checks=_req(
            **{
                k: {"const": True}
                for k in ("workspace", "collision_free", "start_matches_robot", "finger_above_table")
            }
        ),
        warnings=_WARN,
    ),
    # §13.2
    "plan_motion": _req(
        plan_id=_h("plan"),
        plan_kind={"const": "move"},
        target={"enum": ["home", "retreat"]},
        segments={"type": "array", "minItems": 1, "items": _SEGMENT},
        duration_s=_NUM,
        min_clearance_m=_NUM,
        warnings=_WARN,
    ),
    # §14.1
    "execute_plan": _req(
        exec_id=_h("exec"),
        plan_id=_h("plan"),
        plan_kind={"enum": ["grasp", "move"]},
        completed={"type": "boolean"},
        stopped_at=_null({"type": "string"}),
        stop_reason={
            "enum": [None, "advance_blocked", "tracking_error", "segment_start_mismatch", "backend_lost"]
        },
        segments={"type": "array", "items": _EXEC_SEGMENT},
        gripper=_null(_GRIPPER_STATE),
        tcp_xyz=_null(_VEC3),
        tcp_height_m=_null(_NUM),
        attempt=_null({"type": "integer", "minimum": 1, "maximum": MAX_ATTEMPTS}),
        grasp_check=_null(_GRASP_CHECK),
        warnings=_WARN,
    ),
    # §14.2–§14.4
    "check_grasp": _req(
        exec_id=_h("exec"),
        holding={"type": "boolean"},
        gap_m=_NUM,
        gap_change_m=_NUM,
        tcp_xyz=_VEC3,
        tcp_height_m=_NUM,
        camera={"enum": list(CAMERAS)},
    ),
    "set_gripper": _req(
        exec_id=_h("exec"),
        action={"enum": ["open", "close"]},
        gap_m=_null(_NUM),
        holding=_null({"type": "boolean"}),
    ),
    "robot_state": _req(
        tcp_xyz=_VEC3,
        tcp_height_m=_NUM,
        gripper=_GRIPPER_STATE,
        at_home={"type": "boolean"},
        world_id={"type": "string", "minLength": 1},
        seq=_COUNT0,
    ),
}


RULES: dict[str, Any] = {}  # luật ngoài schema của từng tool, điền ở chu kỳ 4


def data_problems(tool: str, data: Mapping[str, Any]) -> list[str]:
    """Chỗ sai của `data` (kết quả thành công của `tool`): schema, rồi luật ngoài schema, rồi warnings."""
    import jsonschema  # nhập muộn (contract_rt)

    validator = jsonschema.Draft202012Validator(DATA_SCHEMAS[tool])
    problems = [
        f"{tool}: {'/'.join(map(str, e.path)) or 'data'}: {e.message}" for e in validator.iter_errors(data)
    ]
    if problems:
        return problems
    problems += [f"{tool}: {p}" for p in RULES.get(tool, lambda d: [])(data)]
    if "warnings" in data:  # tool không có trong TOOL_WARNINGS chỉ được có danh sách rỗng
        problems += warnings_problems(tool, data["warnings"])
    return problems


GRASP_CHAIN = (
    ("approach", "trajectory"),
    ("advance", "trajectory"),
    ("close", "gripper"),
    ("lift", "trajectory"),
    ("hold", "wait"),
)
RETREAT_CHAINS = (("back_out", "rise"), ("back_out",), ("rise",))


def _close(a: float, b: float, tol: float = 1e-4) -> bool:
    return math.isclose(a, b, abs_tol=tol)


def _duration_problems(d: Mapping[str, Any]) -> list[str]:
    total = sum(s["duration_s"] for s in d["segments"])
    return (
        []
        if _close(total, d["duration_s"], 1e-3)
        else [f"duration_s = {d['duration_s']} khác tổng các đoạn {total}"]
    )


def _flag(d: Mapping[str, Any], warning: str, expected: bool) -> list[str]:
    if (warning in d["warnings"]) == expected:
        return []
    return [f"warning {warning!r} {'thiếu' if expected else 'không được có'} theo dữ liệu"]


def _cloud_rules(d: Mapping[str, Any]) -> list[str]:
    problems = []
    if not all(
        _close(e, hi - lo) for e, lo, hi in zip(d["extent"], d["bbox_min"], d["bbox_max"], strict=True)
    ):
        problems.append("extent phải bằng bbox_max − bbox_min")
    if not all(
        lo - 1e-6 <= c <= hi + 1e-6
        for c, lo, hi in zip(d["centroid"], d["bbox_min"], d["bbox_max"], strict=True)
    ):
        problems.append("centroid phải nằm trong hộp bao")
    return problems + _flag(d, "few_points", d["num_points"] < FEW_POINTS_BELOW)


def _grasps_rules(d: Mapping[str, Any]) -> list[str]:
    f, problems = d["funnel"], []
    chain = [f[k] for k in FUNNEL_KEYS]
    if any(a < b for a, b in zip(chain, chain[1:], strict=False)):
        problems.append(f"funnel phải không tăng theo thứ tự {FUNNEL_KEYS}, nhận {chain}")
    if f["kept"] != d["count"]:
        problems.append(f"funnel.kept = {f['kept']} khác count = {d['count']}")
    cands = d["candidates"]
    if len(cands) != min(d["count"], SHOWN_CANDIDATES) or [c["index"] for c in cands] != list(
        range(len(cands))
    ):
        problems.append("candidates phải là min(count, 8) ứng viên đầu, index 0, 1, 2, ...")
    problems += _rank_rules(d)
    if d["confidence_min"] > d["confidence_max"]:
        problems.append("confidence_min > confidence_max")
    rule = d["confidence_rule"]
    if (rule == "topk") != (d["threshold_used"] is None) or (
        rule == "relaxed" and d["threshold_used"] != 0.5
    ):
        problems.append("threshold_used: null khi và chỉ khi topk; 0,5 khi relaxed")
    problems += _flag(d, "confidence_relaxed", rule == "relaxed") + _flag(
        d, "confidence_topk", rule == "topk"
    )
    problems += _flag(d, "collision_margin_relaxed", d["collision_margin_used"] == 0.005)
    return problems + _flag(d, "densified", d["densified"]) + _width_rules(d)


def closing_view_cos(tool_pose: Any, cam_xyz: Any) -> float:
    """0.2.5 (§12.1, Q42): |cos| giữa trục khép (trục Y của `panda_hand`) và tia nhìn NGANG từ camera tới TCP,
    hai vectơ chiếu xuống mặt phẳng xy của base; làm tròn 3 chữ số. Đúng công thức `xep_theo_tia()` của
    `eval/tich_hop/nen/chan_doan_L2.py`, cộng hai chốt chặn: tia ngang dài < 1e-9 (TCP ngay dưới camera) → 0,0
    (công thức gốc chia cho 0); kẹp vào [0, 1] trước khi làm tròn. `cam_xyz` = phần tịnh tiến của `T_base_cam`
    của `obs` tổ tiên."""
    T = np.asarray(tool_pose, float)
    tcp = T[:3, 3] + T[:3, 2] * GRIPPERS["franka_panda"]["tcp_offset_m"]
    ray = tcp - np.asarray(cam_xyz, float)
    ray[2] = 0.0
    n = float(np.linalg.norm(ray))
    if n < 1e-9:
        return 0.0
    k = T[:3, 1].copy()
    k[2] = 0.0
    value = abs(float(k @ (ray / n))) / max(float(np.linalg.norm(k)), 1e-9)
    return round(min(1.0, max(0.0, value)), 3)


def rank_order(cos: Any, conf: Any, rank: str) -> list[int]:
    """0.2.5 (§12.1 bước 7, Q42): thứ tự chỉ số theo `rank`. `confidence`: tin cậy giảm dần (hòa: chỉ số
    nhỏ trước); `view_closing`: `closing_view_cos` (đã làm tròn) giảm dần, hòa thì tin cậy giảm dần, rồi
    chỉ số."""
    if rank not in RANKS:
        raise ValueError(f"rank phải thuộc {RANKS}, nhận {rank!r}")
    n = len(conf)
    if rank == "confidence":
        return sorted(range(n), key=lambda i: (-float(conf[i]), i))
    return sorted(range(n), key=lambda i: (-float(cos[i]), -float(conf[i]), i))


def order_problems(cos: Any, conf: Any, rank: str) -> list[str]:
    """Danh sách (cos, conf) đã xếp có đúng thứ tự của `rank` không (dùng chung cho data, handle, bộ
    kiểm). Chỉ so từng cặp liền nhau, nên hòa hoàn toàn (cùng cos, cùng conf) theo thứ tự nào cũng được."""
    for i in range(len(conf) - 1):
        a = (float(conf[i]),) if rank == "confidence" else (float(cos[i]), float(conf[i]))
        b = (float(conf[i + 1]),) if rank == "confidence" else (float(cos[i + 1]), float(conf[i + 1]))
        if a < b:
            what = (
                "confidence giảm dần"
                if rank == "confidence"
                else "closing_view_cos giảm dần, hòa thì confidence"
            )
            return [f"rank = {rank!r}: ứng viên {i}, {i + 1} sai thứ tự ({what})"]
    return []


def _rank_rules(d: Mapping[str, Any]) -> list[str]:
    """0.2.5 (Q42): `candidates` theo thứ tự của `rank`; `closing_view_cos` làm tròn 3 chữ số; với
    `confidence` ứng viên 0 có `confidence_max`, với `view_closing` không ứng viên nào vượt nó."""
    cands, rank = d["candidates"], d["rank"]
    confs = [c["confidence"] for c in cands]
    problems = order_problems([c["closing_view_cos"] for c in cands], confs, rank)
    if [c["closing_view_cos"] for c in cands] != [round(c["closing_view_cos"], 3) for c in cands]:
        problems.append("closing_view_cos phải làm tròn 3 chữ số")
    if confs and rank == "confidence" and not _close(confs[0], d["confidence_max"], 1e-6):
        problems.append("rank = 'confidence': ứng viên 0 phải có confidence_max")
    if confs and max(confs) > d["confidence_max"] + 1e-6:
        problems.append("có ứng viên vượt confidence_max")
    return problems


def _width_rules(d: Mapping[str, Any]) -> list[str]:
    """0.2.2 (§12.1 bước 5, Q26): ứng viên trả về không rộng quá ngưỡng; too_wide_removed khi và chỉ khi
    bước bề rộng đã loại ứng viên (after_width < after_confidence)."""
    f = d["funnel"]
    wide = [c["index"] for c in d["candidates"] if c["width_m"] is not None and c["width_m"] >= MAX_WIDTH_M]
    problems = [f"ứng viên {wide} có width_m ≥ {MAX_WIDTH_M} (phải bị bước bề rộng loại)"] if wide else []
    return problems + _flag(d, "too_wide_removed", f["after_width"] < f["after_confidence"])


def _plan_grasp_rules(d: Mapping[str, Any]) -> list[str]:
    chain = tuple((s["name"], s["type"]) for s in d["segments"])
    if chain not in (GRASP_CHAIN, (("open", "gripper"), *GRASP_CHAIN)):
        return [
            f"chuỗi đoạn phải là [open,] approach, advance, close, lift, hold; nhận {[c[0] for c in chain]}"
        ]
    return _duration_problems(d)


def _plan_motion_rules(d: Mapping[str, Any]) -> list[str]:
    names = tuple(s["name"] for s in d["segments"])
    if any(s["type"] != "trajectory" for s in d["segments"]):
        return ["mọi đoạn của plan move là trajectory"]
    allowed = (
        RETREAT_CHAINS if d["target"] == "retreat" else (("home",), *((*c, "home") for c in RETREAT_CHAINS))
    )
    if names not in allowed:
        return [f"đoạn {list(names)} không hợp với target = {d['target']!r} (§13.2)"]
    inserted = d["target"] == "home" and len(names) > 1
    return _duration_problems(d) + _flag(d, "retreat_inserted", inserted)


def _execute_rules(d: Mapping[str, Any]) -> list[str]:
    problems = []
    if d["stop_reason"] == "backend_lost":
        unknown = ("gripper", "tcp_xyz", "tcp_height_m", "grasp_check")
        if d["completed"] or d["segments"] or any(d[k] is not None for k in unknown):
            problems.append(
                "backend_lost: completed = false, segments = [], gripper/tcp_xyz/tcp_height_m = null"
            )
    elif d["completed"] == (d["stop_reason"] is not None) or d["completed"] == (d["stopped_at"] is not None):
        problems.append("completed = true khi và chỉ khi stop_reason và stopped_at là null")
    if d["plan_kind"] == "move" and (d["attempt"] is not None or d["grasp_check"] is not None):
        problems.append("plan move: attempt và grasp_check phải là null")
    gc = d["grasp_check"]
    if gc is not None and gc["gap_after_hold_m"] is not None:
        lo, hi = HOLDING_GAP_M
        if gc["holding"] != (lo < gc["gap_after_hold_m"] < hi):
            problems.append(f"grasp_check.holding phải là {lo} < gap_after_hold_m < {hi}")
    slipped = gc is not None and gc["slip_m"] is not None and gc["slip_m"] > SLIP_WARN_M
    return problems + _flag(d, "slip_detected", slipped)


def _robot_state_rules(d: Mapping[str, Any]) -> list[str]:
    return [
        f"robot_state không trả giá trị khớp (khóa {k})"
        for k in ("q", "joints", "robot_q", "finger_q")
        if k in d
    ]


def _set_gripper_rules(d: Mapping[str, Any]) -> list[str]:
    return (
        []
        if (d["gap_m"] is None) == (d["holding"] is None)
        else ["gap_m và holding cùng null (hết giờ) hoặc cùng có"]
    )


RULES.update(
    {
        "object_point_cloud": _cloud_rules,
        "generate_grasps": _grasps_rules,
        "plan_grasp": _plan_grasp_rules,
        "plan_motion": _plan_motion_rules,
        "execute_plan": _execute_rules,
        "robot_state": _robot_state_rules,
        "set_gripper": _set_gripper_rules,
    }
)

# ======================================== handles.py

GROUND_TRUTH_KEYS = ("label_map", "gt_object_poses", "gt_prim_paths", "object_aliases", "obj_denylist")
GROUND_TRUTH_FILES = ("seg.png", "meta_data.json")
KIND_CREATOR = {
    "obs": "perception",
    "obj": "perception",
    "mask": "perception",
    "cloud": "perception",
    "grasps": "grasp",
    "plan": "motion",
    "exec": "execution",
}
PARENT_KIND = {
    "obs": None,
    "obj": "obs",
    "mask": "obj",
    "cloud": "mask",
    "grasps": "cloud",
    "plan": "grasps",
    "exec": "plan",
}
META_KEYS = ("handle", "kind", "created_by", "created_at", "parents", "frame_id", "contract")
LINEAGE_KEYS = ("world_id", "seq", "table_z")
# bộ kiểm file riêng của từng loại, điền dần ở các chu kỳ sau; test kiểm đủ 7 loại
KIND_CHECKS: dict[str, Any] = {}


def handle_problems(folder: Path, object_names: Sequence[str] = ()) -> list[str]:
    """Mọi chỗ sai của một thư mục handle theo hợp đồng 0.2 (§3, §5.3, §15): meta chung, cha và dòng dõi,
    ground truth bị lộ, rồi file và khóa riêng của loại. `object_names`: tên vật của scene (không được có).
    """
    folder = Path(folder)
    meta_file = folder / "meta.json"
    if not meta_file.is_file():
        return [f"{folder.name}: thiếu meta.json"]
    meta = json.loads(meta_file.read_text())
    kind = meta.get("kind")
    if kind not in KIND_CREATOR:
        return [f"{folder.name}: loại handle lạ {kind!r}"]
    problems = _meta_problems(folder, meta) + _leak_problems_v02(folder, object_names)
    problems += _lineage_problems(RunStore(folder.parent), meta)
    problems += KIND_CHECKS.get(kind, lambda folder, meta: [])(folder, meta)
    return [f"{folder.name}: {p}" for p in problems]


def _meta_problems(folder: Path, meta: dict[str, Any]) -> list[str]:
    problems = [f"meta.{k}: thiếu" for k in META_KEYS if k not in meta]
    kind = meta["kind"]
    if meta.get("handle") != folder.name:
        problems.append(f"meta.handle = {meta.get('handle')!r} khác tên thư mục")
    if meta.get("contract") != CONTRACT_VERSION:
        problems.append(f"meta.contract phải là {CONTRACT_VERSION!r}, nhận {meta.get('contract')!r}")
    if meta.get("created_by") != KIND_CREATOR[kind]:
        problems.append(f"meta.created_by của {kind} phải là {KIND_CREATOR[kind]!r}")
    if meta.get("frame_id") != ROBOT_BASE_FRAME:
        problems.append(f"meta.frame_id phải là {ROBOT_BASE_FRAME}")
    return problems + _parent_problems(RunStore(folder.parent), meta)


def _parent_problems(store: RunStore, meta: dict[str, Any]) -> list[str]:
    kind, parents = meta["kind"], meta.get("parents", [])
    orphan = (kind == "plan" and meta.get("plan_kind") == "move") or (
        kind == "exec" and meta.get("exec_kind") != "plan"
    )
    want = [] if orphan or PARENT_KIND[kind] is None else [PARENT_KIND[kind]]
    try:
        got = [store.open(p).kind for p in parents]
    except ToolError as e:
        return [f"meta.parents: {e.message}"]
    return [] if got == want else [f"meta.parents phải là {want} (theo loại), nhận {got}"]


def _lineage_problems(store: RunStore, meta: dict[str, Any]) -> list[str]:
    """obs và handle con chép world_id, seq, table_z của obs tổ tiên (§9.5)."""
    kind = meta["kind"]
    if kind == "exec" or (kind == "plan" and meta.get("plan_kind") == "move"):
        return []
    missing = [f"meta.{k}: thiếu" for k in LINEAGE_KEYS if k not in meta]
    if missing or kind == "obs":
        return missing
    try:
        obs = store.ancestor(meta["handle"], "obs")
    except (LookupError, ToolError):
        return ["không tìm được obs tổ tiên"]
    return [
        f"meta.{k} = {meta[k]!r} khác obs tổ tiên ({obs.meta.get(k)!r})"
        for k in LINEAGE_KEYS
        if meta[k] != obs.meta.get(k)
    ]


def _leak_problems_v02(folder: Path, object_names: Sequence[str]) -> list[str]:
    problems = [f"lộ ground truth: có file {f}" for f in GROUND_TRUTH_FILES if (folder / f).exists()]
    for f in sorted(folder.glob("*.json")):
        text = f.read_text()
        problems += [f"lộ ground truth: {f.name} có khóa {k}" for k in GROUND_TRUTH_KEYS if f'"{k}"' in text]
        if "/World/" in text:
            problems.append(f"lộ ground truth: {f.name} có đường dẫn prim /World/")
        problems += [f"lộ ground truth: {f.name} có tên vật {n!r}" for n in object_names if n in text]
    return problems


def _png_array(path: Path) -> np.ndarray:
    from PIL import Image  # nhập muộn (contract_rt)

    return np.asarray(Image.open(path))


def _rigid(T: Any) -> bool:
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]):
        return False
    R = T[:3, :3]
    return bool(np.allclose(R @ R.T, np.eye(3), atol=1e-4) and np.isclose(np.linalg.det(R), 1.0, atol=1e-4))


def _obs_check(folder: Path, meta: dict[str, Any]) -> list[str]:
    missing = [f for f in ("rgb.png", "depth.npy", "camera.json") if not (folder / f).is_file()]
    if missing:
        return [f"thiếu file {', '.join(missing)}"]
    rgb, depth = _png_array(folder / "rgb.png"), np.load(folder / "depth.npy")
    cam = json.loads((folder / "camera.json").read_text())
    h, w = rgb.shape[:2]
    problems = []
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        problems.append(f"rgb.png phải là ảnh RGB 8 bit, nhận {rgb.shape} {rgb.dtype}")
    if depth.dtype != np.float32 or depth.shape != (h, w):
        problems.append(f"depth.npy phải là float32 {h}x{w}, nhận {depth.dtype} {depth.shape}")
    if {(meta.get("width"), meta.get("height")), (cam.get("width"), cam.get("height"))} != {(w, h)}:
        problems.append("width/height trong meta.json và camera.json phải khớp rgb.png")
    K = np.asarray(cam.get("K", []), float)
    if K.shape != (3, 3) or K[2].tolist() != [0.0, 0.0, 1.0]:
        problems.append("camera.json: K phải là ma trận 3x3, hàng cuối [0, 0, 1]")
    if not _rigid(cam.get("T_base_cam", [])):
        problems.append("camera.json: T_base_cam phải là phép biến đổi cứng 4x4")
    return problems + _backend_problems(folder, meta, (h, w))


def _backend_problems(folder: Path, meta: dict[str, Any], size: tuple[int, int]) -> list[str]:
    backend = meta.get("backend", "replay")  # handle v0.1 thiếu khóa này: coi là replay (§15)
    if backend == "replay":
        ok = meta.get("world_id") is None and meta.get("seq") is None
        return [] if ok else ["obs replay phải có world_id = null, seq = null"]
    if backend != "sim":
        return [f"meta.backend phải là replay hoặc sim, nhận {backend!r}"]
    problems = [
        f"meta.{k}: thiếu (backend sim)"
        for k in ("stamp", "robot_q", "T_base_hand", "has_robot_mask")
        if k not in meta
    ]
    if problems:
        return problems
    if not isinstance(meta["world_id"], str) or not isinstance(meta["seq"], int):
        problems.append("obs sim phải có world_id (chuỗi) và seq (số nguyên)")
    if len(meta["robot_q"]) != 9 or not _rigid(meta["T_base_hand"]):
        problems.append("robot_q phải có 9 số; T_base_hand phải là phép biến đổi cứng 4x4")
    has_file = (folder / "robot_mask.png").is_file()
    if meta["has_robot_mask"] != has_file:
        return [*problems, "has_robot_mask phải khớp việc có file robot_mask.png"]
    if has_file:
        rm = _png_array(folder / "robot_mask.png")
        if rm.shape != size or rm.dtype != np.uint8 or not set(np.unique(rm).tolist()) <= {0, 255}:
            problems.append("robot_mask.png phải là ảnh xám 8 bit chỉ gồm 0 và 255, cùng cỡ ảnh")
    return problems


def _obj_check(folder: Path, meta: dict[str, Any]) -> list[str]:
    return [f"meta.{k}: thiếu" for k in ("box", "score", "query", "mark") if k not in meta]


def _mask_check(folder: Path, meta: dict[str, Any]) -> list[str]:
    if not (folder / "mask.png").is_file():
        return ["thiếu file mask.png"]
    mask = _png_array(folder / "mask.png")
    obs = RunStore(folder.parent).ancestor(meta["handle"], "obs")
    if mask.shape != (obs.meta["height"], obs.meta["width"]):
        return [f"mask.png {mask.shape} khác kích thước ảnh quan sát"]
    if mask.dtype != np.uint8 or not set(np.unique(mask).tolist()) <= {0, 255}:
        return ["mask.png phải là ảnh xám 8 bit chỉ gồm 0 và 255"]
    area = int((mask > 0).sum())
    return (
        []
        if area == meta.get("area_px")
        else [f"meta.area_px = {meta.get('area_px')}, mask.png có {area} pixel"]
    )


def _points(folder: Path, name: str, problems: list[str]) -> np.ndarray | None:
    if not (folder / name).is_file():
        problems.append(f"thiếu file {name}")
        return None
    arr = np.load(folder / name)
    if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
        problems.append(f"{name} phải là mảng N×3 float32 hữu hạn, nhận {arr.dtype} {arr.shape}")
        return None
    return arr


def _cloud_check(folder: Path, meta: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    pts, scene = _points(folder, "points.npy", problems), _points(folder, "scene_points.npy", problems)
    keys = ("num_points", "num_scene_points", "centroid", "bbox_min", "bbox_max", "extent", "scene_bounds")
    problems += [f"meta.{k}: thiếu" for k in keys if k not in meta]
    if problems or pts is None or scene is None:
        return problems
    if len(pts) < SPARSE_CLOUD_MIN_POINTS:
        problems.append(
            f"points.npy có {len(pts)} điểm, dưới {SPARSE_CLOUD_MIN_POINTS} (phải là SPARSE_CLOUD)"
        )
    if (
        meta["num_points"] != len(pts)
        or meta["num_scene_points"] != len(scene)
        or len(scene) > MAX_SCENE_POINTS
    ):
        problems.append("num_points / num_scene_points phải bằng số điểm trong file (cảnh ≤ 50 000)")
    lo, hi = pts.min(0), pts.max(0)
    stats = {"centroid": pts.mean(0), "bbox_min": lo, "bbox_max": hi, "extent": hi - lo}
    problems += [
        f"meta.{k} khác giá trị tính từ points.npy"
        for k, v in stats.items()
        if not np.allclose(meta[k], v, atol=1e-4)
    ]
    return problems


KIND_CHECKS.update({"obs": _obs_check, "obj": _obj_check, "mask": _mask_check, "cloud": _cloud_check})


def _array(folder: Path, name: str, dtype: str, shape: tuple[int | None, ...], problems: list[str]) -> Any:
    if not (folder / name).is_file():
        problems.append(f"thiếu file {name}")
        return None
    arr = np.load(folder / name)
    bad_shape = arr.ndim != len(shape) or any(
        s is not None and s != n for s, n in zip(shape, arr.shape, strict=False)
    )
    if arr.dtype != np.dtype(dtype) or bad_shape:
        problems.append(f"{name} phải là {dtype} hình {shape}, nhận {arr.dtype} {arr.shape}")
        return None
    return arr


def _grasps_order_problems(meta: dict[str, Any], conf: np.ndarray, cands: Any) -> list[str]:
    """0.2.5 (§15, Q42): thứ tự K grasp theo `meta.params.rank` (thiếu khóa = `confidence`, handle 0.2.4).
    `confidence`: `confidences.npy` giảm dần. `view_closing`: mọi mục của `candidates.json` có
    `closing_view_cos` trong [0, 1] và thứ tự theo `rank_order` (cos giảm dần, hòa thì tin cậy giảm dần)."""
    rank = (meta.get("params") or {}).get("rank", "confidence")
    if rank not in RANKS:
        return [f"meta.params.rank = {rank!r} phải thuộc {RANKS}"]
    if rank == "confidence":
        return ["confidences.npy phải giảm dần"] if np.any(np.diff(conf) > 0) else []
    if not isinstance(cands, list) or len(cands) != len(conf):
        return []  # đã báo ở trên
    cos = [c.get("closing_view_cos") if isinstance(c, dict) else None for c in cands]
    if not all(isinstance(v, int | float) and 0.0 <= v <= 1.0 for v in cos):
        return ["rank = 'view_closing': mọi mục candidates.json phải có closing_view_cos trong [0, 1]"]
    return [p.replace("ứng viên", "grasp") for p in order_problems(cos, conf.tolist(), rank)]


def _grasps_check(folder: Path, meta: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    tool = _array(folder, "tool_poses.npy", "float64", (None, 4, 4), problems)
    raw = _array(folder, "grasps_raw.npy", "float64", (None, 4, 4), problems)
    conf = _array(folder, "confidences.npy", "float32", (None,), problems)
    keys = (
        "count",
        "generator",
        "gripper",
        "params",
        "confidence_rule",
        "threshold_used",
        "collision_margin_used",
        "densified",
        "funnel",
    )
    problems += [f"meta.{k}: thiếu" for k in keys if k not in meta]
    if problems or tool is None or raw is None or conf is None:
        return problems
    cands = (
        json.loads((folder / "candidates.json").read_text())
        if (folder / "candidates.json").is_file()
        else None
    )
    k = len(raw)
    if not (1 <= k <= MAX_GRASPS) or len(tool) != k or len(conf) != k or meta["count"] != k:
        return [*problems, f"tool_poses, grasps_raw, confidences, count phải cùng K trong 1..{MAX_GRASPS}"]
    if not isinstance(cands, list) or len(cands) != k:
        problems.append("candidates.json phải có đúng K mục {approach, branch, width_m}")
    else:
        wide = [i for i, c in enumerate(cands) if (c.get("width_m") or 0.0) >= MAX_WIDTH_M]
        if wide:
            problems.append(f"candidates.json: ứng viên {wide} có width_m ≥ {MAX_WIDTH_M} (§12.1 bước 5)")
    gripper = GRIPPERS.get(meta["gripper"].get("name"))
    if gripper is None or meta["gripper"] != gripper:
        return [*problems, "meta.gripper phải đúng bảng tay kẹp của hợp đồng (§9.7)"]
    if not all(_rigid(T) for T in raw):
        problems.append("grasps_raw phải là các phép biến đổi cứng")
    if not np.allclose(tool, raw @ np.asarray(gripper["T_grasp_tool"]), atol=1e-6):
        problems.append("tool_poses phải bằng grasps_raw @ T_grasp_tool (Rz(+90°), nhân phải)")
    problems += _grasps_order_problems(meta, conf, cands)
    tips = (raw @ np.array([0.0, 0.0, gripper["finger_end_m"], 1.0]))[:, 2]
    low = meta["table_z"] + FINGER_ABOVE_TABLE_M - 1e-9
    if np.any(tips < low):
        problems.append(f"mút ngón của grasp {np.flatnonzero(tips < low).tolist()} dưới table_z + 0,003")
    return problems


def _plan_check(folder: Path, meta: dict[str, Any]) -> list[str]:
    common = (
        "plan_kind",
        "tool_frame",
        "segments",
        "duration_s",
        "start_q",
        "T_base_hand_goal",
        "min_clearance_m",
        "table_z",
        "world_id",
        "seq",
        "plan_seq",
    )
    per_kind = {
        "grasp": (
            "grasp_index",
            "selection",
            "confidence",
            "flipped",
            "approach",
            "pregrasp_distance_m",
            "lift_m",
            "width_m",
            "checks",
        ),
        "move": ("target",),
    }
    problems = [f"meta.{k}: thiếu" for k in common + per_kind.get(meta.get("plan_kind"), ()) if k not in meta]
    if not (folder / "plan.json").is_file():
        problems.append("thiếu file plan.json")
    if problems:
        return problems
    segments = json.loads((folder / "plan.json").read_text())["segments"]
    if meta["segments"] != [s["name"] for s in segments]:
        problems.append("meta.segments phải là tên các đoạn của plan.json, đúng thứ tự")
    if meta["tool_frame"] != "panda_hand" or not _rigid(meta["T_base_hand_goal"]):
        problems.append("tool_frame phải là panda_hand; T_base_hand_goal là phép biến đổi cứng")
    if not math.isclose(sum(s["duration_s"] for s in segments), meta["duration_s"], abs_tol=1e-3):
        problems.append("meta.duration_s phải bằng tổng duration_s của các đoạn")
    last_q = None
    for i, s in enumerate(segments):
        if s["type"] == "gripper" and s.get("action") not in ("open", "close"):
            problems.append(f"đoạn {s['name']}: gripper cần action open/close")
        if s["type"] == "wait" and not (0 < s.get("seconds", 0) <= 5):
            problems.append(f"đoạn {s['name']}: wait cần 0 < seconds ≤ 5")
        if s["type"] != "trajectory":
            continue
        if s.get("file") != f"seg_{i}_{s['name']}.npz":
            problems.append(f"đoạn {s['name']}: file phải là seg_{i}_{s['name']}.npz")
            continue
        problems += _trajectory_problems(
            folder / s["file"], s, last_q if last_q is not None else meta["start_q"]
        )
        last_q = np.load(folder / s["file"])["q"][-1] if (folder / s["file"]).is_file() else None
    return problems


def _trajectory_problems(path: Path, seg: dict[str, Any], start_q: Any) -> list[str]:
    if not path.is_file():
        return [f"thiếu file {path.name}"]
    z = np.load(path)
    if sorted(z.files) != ["q", "qd", "t", "tcp_xyz"]:
        return [f"{path.name} phải có đúng t, q, qd, tcp_xyz"]
    t, q, qd, tcp = z["t"], z["q"], z["qd"], z["tcp_xyz"]
    n = len(t)
    if any(a.dtype != np.float64 for a in (t, q, qd, tcp)) or (q.shape, qd.shape, tcp.shape) != (
        (n, 7),
        (n, 7),
        (n, 3),
    ):
        return [f"{path.name}: t (N,), q (N,7), qd (N,7), tcp_xyz (N,3), float64"]
    dt = np.diff(t)
    problems = []
    if (
        n < 2
        or t[0] != 0
        or np.any(dt <= 0)
        or np.any(dt > 1 / 60 + 1e-6)
        or not math.isclose(t[-1], seg["duration_s"], abs_tol=1e-6)
    ):
        problems.append(f"{path.name}: t phải lấy mẫu 60 Hz từ 0 tới đúng duration_s")
    if np.max(np.abs(q[0] - np.asarray(start_q))) > 1e-3:
        problems.append(f"{path.name}: điểm đầu không nối với điểm cuối đoạn trước / start_q (> 1e-3 rad)")
    return problems


EXEC_TOOL = {"plan": "execute_plan", "gripper": "set_gripper", "check": "check_grasp"}


def _exec_check(folder: Path, meta: dict[str, Any]) -> list[str]:
    keys = (
        "exec_kind",
        "plan_kind",
        "completed",
        "stopped_at",
        "stop_reason",
        "speed",
        "gap_m",
        "holding",
        "attempt",
        "close_started",
        "world_id",
        "seq_before",
        "seq_after",
    )
    problems = [f"meta.{k}: thiếu" for k in keys if k not in meta]
    if meta.get("exec_kind") not in EXEC_TOOL:
        return [*problems, f"meta.exec_kind phải thuộc {sorted(EXEC_TOOL)}"]
    if not (folder / "result.json").is_file():
        return [*problems, "thiếu file result.json"]
    tool = EXEC_TOOL[meta["exec_kind"]]
    result = json.loads((folder / "result.json").read_text())
    problems += [f"result.json: {p}" for p in data_problems(tool, result)]
    if result.get("exec_id") != meta.get("handle"):
        problems.append("result.json: exec_id phải là chính handle này")
    lost = meta.get("stop_reason") == "backend_lost"
    want_image = tool == "check_grasp" or (tool == "execute_plan" and not lost)
    if want_image != (folder / "after.png").is_file():
        problems.append(f"after.png {'thiếu' if want_image else 'không được có'} (ảnh đã trả cho Claude)")
    elif want_image and _png_array(folder / "after.png").shape[:2] != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
        problems.append("after.png phải cùng cỡ ảnh quan sát 640×480")
    if lost and meta.get("seq_after") is not None:
        problems.append("backend_lost: seq_after phải là null")
    return problems


KIND_CHECKS.update({"grasps": _grasps_check, "plan": _plan_check, "exec": _exec_check})

# ======================================== simrpc.py

PROTOCOL = 1
BLOB_DTYPES = ("<f4", "<f8", "|u1", "<i4", "<i8", "|b1")


class WireError(ValueError):
    """Frame hoặc thông điệp không đúng giao thức; phía daemon trả lỗi `PROTOCOL`."""

    code = "PROTOCOL"


def encode(message: Any) -> list[bytes]:
    """Thông điệp → frame: frame 0 là JSON gọn (UTF-8, không NaN, khóa theo thứ tự chèn), mỗi mảng numpy thành
    một tham chiếu `{"__blob__": i, "dtype", "shape"}` và dữ liệu thô ở frame 1 + i, đánh số theo thứ tự
    duyệt."""
    blobs: list[bytes] = []
    try:
        head = json.dumps(_pack(message, blobs), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as e:
        raise WireError(f"không mã hóa được thông điệp: {e}") from None
    return [head.encode("utf-8"), *blobs]


def _pack(obj: Any, blobs: list[bytes]) -> Any:
    if isinstance(obj, np.ndarray):
        dtype = obj.dtype.newbyteorder("<") if obj.dtype.byteorder == ">" else obj.dtype
        arr = np.ascontiguousarray(obj, dtype=dtype)
        if arr.dtype.str not in BLOB_DTYPES:
            raise WireError(f"dtype {arr.dtype.str} không có trong giao thức {BLOB_DTYPES}")
        blobs.append(arr.tobytes())
        return {"__blob__": len(blobs) - 1, "dtype": arr.dtype.str, "shape": list(arr.shape)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Mapping):
        if "__blob__" in obj or not all(isinstance(k, str) for k in obj):
            raise WireError("khóa phải là chuỗi; khóa __blob__ dành cho tham chiếu mảng")
        return {k: _pack(v, blobs) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_pack(v, blobs) for v in obj]
    return obj


def decode(frames: Sequence[bytes]) -> Any:
    """Frame → thông điệp; blob thành mảng numpy (bản sao ghi được). Sai thì WireError (PROTOCOL)."""
    if not frames:
        raise WireError("không có frame nào")
    try:
        head = json.loads(bytes(frames[0]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise WireError(f"frame 0 không phải JSON UTF-8: {e}") from None
    blobs, used = [bytes(f) for f in frames[1:]], []
    message = _unpack(head, blobs, used)
    if sorted(used) != list(range(len(blobs))):
        raise WireError(f"có {len(blobs)} frame dữ liệu nhưng tham chiếu {sorted(used)}")
    return message


def _unpack(obj: Any, blobs: list[bytes], used: list[int]) -> Any:
    if isinstance(obj, dict):
        if "__blob__" in obj:
            return _blob_array(obj, blobs, used)
        return {k: _unpack(v, blobs, used) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unpack(v, blobs, used) for v in obj]
    return obj


def _blob_array(ref: dict[str, Any], blobs: list[bytes], used: list[int]) -> np.ndarray:
    i, dtype, shape = ref.get("__blob__"), ref.get("dtype"), ref.get("shape")
    if (
        set(ref) != {"__blob__", "dtype", "shape"}
        or type(i) is not int
        or not 0 <= i < len(blobs)
        or i in used
    ):
        raise WireError(f"tham chiếu blob sai: {ref}")
    if (
        dtype not in BLOB_DTYPES
        or not isinstance(shape, list)
        or any(type(n) is not int or n < 0 for n in shape)
    ):
        raise WireError(f"dtype/shape của blob sai: {ref}")
    if len(blobs[i]) != math.prod(shape) * np.dtype(dtype).itemsize:
        raise WireError(f"blob {i}: {len(blobs[i])} byte, cần {math.prod(shape) * np.dtype(dtype).itemsize}")
    used.append(i)
    return np.frombuffer(blobs[i], dtype=dtype).reshape(shape).copy()


RPC_ERRORS = ("PROTOCOL", "UNKNOWN_VERB", "FORBIDDEN_VERB", "BAD_ARGS", "EXPIRED", "INTERNAL")
REQ_ID_RE = re.compile(r"^[0-9a-f]{16}$")
REPLY_KEYS = ("v", "req_id", "ok", "wall_s", "world_id", "seq", "sim_time_s")


def new_req_id() -> str:
    return secrets.token_hex(8)


def encode_request(
    verb: str, args: Mapping[str, Any] | None = None, *, req_id: str, deadline: float
) -> list[bytes]:
    """Request §1.1: `deadline` là giây Unix tuyệt đối (thời điểm gửi + thời gian chờ của verb)."""
    return encode(
        {"v": PROTOCOL, "req_id": req_id, "deadline": float(deadline), "verb": verb, "args": dict(args or {})}
    )


def decode_request(frames: Sequence[bytes]) -> dict[str, Any]:
    msg = decode(frames)
    if not isinstance(msg, dict) or any(k not in msg for k in ("v", "req_id", "deadline", "verb", "args")):
        raise WireError("request thiếu khóa bắt buộc v, req_id, deadline, verb, args")
    if msg["v"] != PROTOCOL:
        raise WireError(f"v = {msg['v']!r}; daemon chỉ hiểu v = {PROTOCOL}")
    if not isinstance(msg["req_id"], str) or not REQ_ID_RE.match(msg["req_id"]):
        raise WireError(f"req_id phải là 16 ký tự hex, nhận {msg['req_id']!r}")
    if isinstance(msg["deadline"], bool) or not isinstance(msg["deadline"], int | float):
        raise WireError("deadline phải là số giây Unix")
    if not isinstance(msg["verb"], str) or not isinstance(msg["args"], dict):
        raise WireError("verb phải là chuỗi, args phải là object")
    return msg


@dataclass(frozen=True)
class Reply:
    """Reply §1.2. `ok = false` chỉ cho lỗi tầng RPC; kết cục của lập/thực thi nằm trong `result.status`."""

    req_id: str | None
    ok: bool
    result: dict[str, Any] | None
    error: dict[str, str] | None
    wall_s: float
    world_id: str | None
    seq: int | None
    sim_time_s: float


def encode_reply(
    req_id: str | None,
    *,
    result: Mapping[str, Any] | None = None,
    error: tuple[str, str] | None = None,
    wall_s: float,
    world_id: str | None,
    seq: int | None,
    sim_time_s: float,
) -> list[bytes]:
    head: dict[str, Any] = {"v": PROTOCOL, "req_id": req_id, "ok": error is None}
    if error is None:
        head["result"] = dict(result or {})
    else:
        if error[0] not in RPC_ERRORS:
            raise WireError(f"mã lỗi tầng RPC {error[0]!r} không thuộc {RPC_ERRORS}")
        head["error"] = {"code": error[0], "message": error[1]}
    head |= {"wall_s": float(wall_s), "world_id": world_id, "seq": seq, "sim_time_s": float(sim_time_s)}
    return encode(head)


def decode_reply(frames: Sequence[bytes]) -> Reply:
    msg = decode(frames)
    if not isinstance(msg, dict) or any(k not in msg for k in REPLY_KEYS):
        raise WireError(f"reply phải có đủ {REPLY_KEYS}")
    if msg["v"] != PROTOCOL or not isinstance(msg["ok"], bool):
        raise WireError("reply: v phải là 1, ok phải là bool")
    if msg["ok"] and not isinstance(msg.get("result"), dict):
        raise WireError("reply ok phải có result (object)")
    err = msg.get("error")
    if not msg["ok"] and (
        not isinstance(err, dict) or err.get("code") not in RPC_ERRORS or "message" not in err
    ):
        raise WireError(f"reply lỗi phải có error.code thuộc {RPC_ERRORS} và error.message")
    return Reply(
        msg["req_id"],
        msg["ok"],
        msg.get("result"),
        err,
        msg["wall_s"],
        msg["world_id"],
        msg["seq"],
        msg["sim_time_s"],
    )


TOOL_VERBS = (
    "ping",
    "robot_state",
    "capture",
    "plan",
    "check_reachable",
    "execute",
    "run_plan",
    "gripper",
    "wait",
)
EVAL_VERBS = ("reset", "gt_state", "capture_gt", "marks", "record", "set_world_source", "shutdown")
DEFAULT_SIM_ADDR = "tcp://127.0.0.1:5570"  # kênh tool (FRANKA_SIM_ADDR)
DEFAULT_SIM_EVAL_ADDR = (
    "tcp://127.0.0.1:5571"  # kênh chấm (FRANKA_SIM_EVAL_ADDR): không bao giờ vào cấu hình MCP
)
# daemon_rpc §1.4; set_world_source và shutdown không có trong bảng, chọn 5 s
FIXED_TIMEOUTS = {
    "ping": 3.0,
    "robot_state": 5.0,
    "gt_state": 5.0,
    "marks": 5.0,
    "capture": 10.0,
    "gripper": 10.0,
    "plan": 15.0,
    "check_reachable": 15.0,
    "reset": 60.0,
    "capture_gt": 30.0,
    "record": 30.0,
    "set_world_source": 5.0,
    "shutdown": 5.0,
}


def channel_of(verb: str) -> str | None:
    """`tool` nếu verb có trên cả hai kênh, `eval` nếu chỉ có ở kênh chấm, None nếu verb lạ."""
    return "tool" if verb in TOOL_VERBS else "eval" if verb in EVAL_VERBS else None


def _end_time(t: Any) -> float:
    t = np.asarray(t, dtype=float)
    return float(t[-1]) if t.size else 0.0


def timeout_for(verb: str, args: Mapping[str, Any] | None = None) -> float:
    """Thời gian chờ (giây) của một lời gọi; client đặt `deadline` = bây giờ + giá trị này (§1.4)."""
    args = args or {}
    if verb == "wait":
        return float(args["seconds"]) + 5.0
    if verb == "execute":
        return _end_time(args["t"]) / float(args["speed"]) + 15.0
    if verb == "run_plan":
        segs = args["segments"]
        moving = sum(_end_time(s["t"]) for s in segs if s["type"] == "trajectory")
        waiting = sum(float(s["seconds"]) for s in segs if s["type"] == "wait")
        grippers = sum(1 for s in segs if s["type"] == "gripper")
        return moving / float(args["speed"]) + waiting + 4.0 * grippers + 25.0
    return FIXED_TIMEOUTS[verb]


_CAM = "enum:table_cam|wrist_cam"
_WS = "enum:sim_state|static_only"
_FING = "enum:current|open|closed"
_SC = "enum:strict|escape"
# "?" sau tên khóa: khóa tùy chọn; "?" sau kiểu: được null. Mảng "f8(*,7)": dtype + hình ("*" = bất kỳ)
VERB_SPECS: dict[str, tuple[dict[str, str], dict[str, str]]] = {
    "ping": (
        {},
        {
            "protocol": "int",
            "boot_id": "str",
            "uptime_s": "num",
            "vram_mib": "int",
            "cameras": "list",
            "world_source": _WS,
            "table_z": "num",
            "home_q": "f8(7)",
            "workspace": "f8(6)",
        },
    ),
    "robot_state": (
        {},
        {
            "q": "f8(7)",
            "finger_q": "f8(2)",
            "finger_gap_m": "num",
            "gripper_cmd": "enum:open|close",
            "holding": "bool",
            "T_base_hand": "f8(4,4)",
            "tcp_xyz": "f8(3)",
            "at_home": "bool",
        },
    ),
    "capture": (
        {"camera": _CAM},
        {
            "rgb": "u1(*,*,3)",
            "depth": "f4(*,*)",
            "robot_mask": "u1(*,*)",
            "K": "f8(3,3)",
            "T_base_cam": "f8(4,4)",
            "width": "int",
            "height": "int",
            "camera": _CAM,
            "stamp": "num",
            "q": "f8(9)",
            "T_base_hand": "f8(4,4)",
        },
    ),
    "plan": (
        {
            "mode": "enum:free|line",
            "poses?": "f8(*,4,4)",
            "joints?": "f8(7)",
            "named?": "enum:home",
            "start_q?": "f8(7)?",
            "ignore_aabb?": "f8(6)?",
            "start_contact?": _SC,
            "fingers?": _FING,
            "clearance?": "enum:default|contact",
            "diagnose?": "bool",
        },
        {
            "status": "enum:SUCCESS|UNREACHABLE|IN_COLLISION|TOO_CLOSE|START_IN_COLLISION|PATH_FAILED",
            "raw_status": "str",
            "target_index": "int",
            "t": "f8(*)",
            "q": "f8(*,7)",
            "qd": "f8(*,7)",
            "tcp_xyz": "f8(*,3)",
            "duration_s": "num",
            "start_q": "f8(7)",
            "end_q": "f8(7)?",
            "T_base_hand_end": "f8(4,4)?",
            "min_clearance_m": "num?",
            "plan_time_s": "num",
            "reasons": "list",
            "blocking": "list",
        },
    ),
    "check_reachable": (
        {"poses": "f8(*,4,4)", "ignore_aabb?": "f8(6)?", "fingers?": _FING},
        {"reasons": "list", "blocking_kinds": "list"},
    ),
    "execute": (
        {
            "t": "f8(*)",
            "q": "f8(*,7)",
            "qd": "f8(*,7)",
            "speed": "num",
            "ignore_aabb?": "f8(6)?",
            "start_contact?": _SC,
            "fingers?": _FING,
            "validate?": "bool",
            "start_tol_rad?": "num",
            "abort_track_err_m?": "num",
        },
        {
            "status": "enum:COMPLETED|ABORTED_TRACKING|REJECTED_STALE_START"
            "|REJECTED_COLLISION|REJECTED_WORKSPACE",
            "duration_s": "num",
            "max_track_err_m": "num?",
            "final_pos_err_m": "num?",
            "final_rot_err_deg": "num?",
            "T_base_hand": "f8(4,4)",
            "q": "f8(7)",
            "blocking?": "list",
        },
    ),
    "run_plan": (
        {
            "segments": "list",
            "speed": "num",
            "expect_world_id?": "str?",
            "expect_seq?": "int?",
            "start_tol_rad?": "num",
            "abort_track_err_m?": "num",
            "advance_tol_m?": "num",
            "after_capture?": _CAM + "?",
        },
        {
            "status": "enum:COMPLETED|STOPPED|REJECTED_STALE_WORLD|REJECTED_STALE_SEQ|REJECTED_STALE_START"
            "|REJECTED_COLLISION|REJECTED_WORKSPACE",
            "stop_reason": "enum:advance_blocked|tracking_error|segment_start_mismatch?",
            "stopped_at": "str?",
            "rejected_segment": "int?",
            "blocking": "list",
            "segments": "list",
            "q": "f8(7)",
            "T_base_hand": "f8(4,4)",
            "finger_gap_m": "num",
            "holding": "bool",
            "after": "dict?",
        },
    ),
    "gripper": ({"action": "enum:open|close"}, {"gap_m": "num", "holding": "bool", "settle_s": "num"}),
    "wait": ({"seconds": "num"}, {"sim_time_s": "num"}),
    "reset": (
        {
            "layout?": "enum:L0|L1|L2|L3",
            "poses?": "dict",
            "objects?": "dict",
            "physics?": "dict",
            "settle_s?": "num",
        },
        {"world_id": "str", "objects": "dict", "conditions": "dict", "conditions_sha256": "str"},
    ),
    "gt_state": (
        {},
        {
            "objects": "dict",
            "table_z": "num",
            "robot": "dict",
            "world_source": _WS,
            "conditions": "dict",
            "conditions_sha256": "str",
        },
    ),
    "capture_gt": ({"camera": _CAM, "save_dir": "str"}, {"save_dir": "str", "files": "list"}),
    "marks": ({"since?": "int"}, {"marks": "list", "next": "int"}),
    # 0.2.5 (Q43): force = true với start dừng bản đang quay rồi quay bản mới; stop bỏ qua force
    "record": (
        {"action": "enum:start|stop", "path?": "str", "force?": "bool"},
        {"path": "str", "frames": "int"},
    ),
    "set_world_source": ({"source": _WS}, {"source": _WS}),
    "shutdown": ({}, {"bye": "bool"}),
}
SEGMENT_ARG_SPECS = {
    "trajectory": {
        "name": "str",
        "type": "str",
        "t": "f8(*)",
        "q": "f8(*,7)",
        "qd": "f8(*,7)",
        "ignore_aabb?": "f8(6)?",
        "start_contact?": _SC,
        "fingers?": "enum:open|closed",
        "check_advance?": "bool",
    },
    "gripper": {"name": "str", "type": "str", "action": "enum:open|close"},
    "wait": {"name": "str", "type": "str", "seconds": "num"},
}
SEGMENT_RESULT_SPEC = {
    "name": "str",
    "type": "enum:trajectory|gripper|wait",
    "started": "bool",
    "completed": "bool",
    "duration_s": "num",
    "max_track_err_m": "num?",
    "final_pos_err_m": "num?",
    "gap_end_m": "num?",
    "tcp_xyz_end": "f8(3)",
}
AFTER_SPEC = {"rgb": "u1(*,*,3)", "K": "f8(3,3)", "T_base_cam": "f8(4,4)", "camera": _CAM, "stamp": "num"}
_ARRAY_RE = re.compile(r"^(f4|f8|u1|i4|i8|b1)\(([0-9*,]*)\)$")
_SCALARS = {"str": str, "int": int, "num": (int, float), "bool": bool, "list": list, "dict": dict}


def _value_problem(desc: str, v: Any, lists_ok: bool) -> str | None:
    if desc.endswith("?"):
        return None if v is None else _value_problem(desc[:-1], v, lists_ok)
    if desc.startswith("enum:"):
        return None if v in desc[5:].split("|") else f"phải thuộc {desc[5:]}, nhận {v!r}"
    m = _ARRAY_RE.match(desc)
    if m:
        if isinstance(v, np.ndarray):
            if v.dtype.str[1:] != m.group(1):
                return f"phải là mảng {m.group(1)}, nhận {v.dtype.str}"
        elif not (lists_ok and isinstance(v, list)):
            return f"phải là mảng numpy {desc}" + (" (hoặc list lồng nhau)" if lists_ok else "")
        shape, want = np.shape(v), m.group(2).split(",")
        if len(shape) != len(want) or any(w != "*" and int(w) != n for w, n in zip(want, shape, strict=True)):
            return f"hình phải là ({m.group(2)}), nhận {shape}"
        return None
    if isinstance(v, bool) and desc in ("int", "num"):
        return f"phải là {desc}, nhận bool"
    return None if isinstance(v, _SCALARS[desc]) else f"phải là {desc}, nhận {type(v).__name__}"


def _dict_problems(where: str, spec: Mapping[str, str], obj: Any, lists_ok: bool) -> list[str]:
    if not isinstance(obj, dict):
        return [f"{where}: phải là object"]
    keys = {k.rstrip("?"): k.endswith("?") for k in spec}
    problems = [f"{where}.{k}: thiếu" for k, optional in keys.items() if not optional and k not in obj]
    problems += [f"{where}.{k}: khóa lạ" for k in obj if k not in keys]
    for raw, desc in spec.items():
        k = raw.rstrip("?")
        if k in obj and (p := _value_problem(desc, obj[k], lists_ok)):
            problems.append(f"{where}.{k}: {p}")
    return problems


def check_args(verb: str, args: Mapping[str, Any]) -> list[str]:
    """Chỗ sai của args theo daemon_rpc §3–§4 (khác rỗng → BAD_ARGS). Mảng gửi blob hay list đều được."""
    problems = _dict_problems(f"{verb}.args", VERB_SPECS[verb][0], dict(args), lists_ok=True)
    if problems:
        return problems
    if verb == "plan":
        targets = [k for k in ("poses", "joints", "named") if args.get(k) is not None]
        if len(targets) != 1:
            problems.append(f"plan: cần đúng một đích trong poses/joints/named, nhận {targets}")
        elif args["mode"] == "line" and (targets != ["poses"] or len(args["poses"]) != 1):
            problems.append("plan: mode line cần poses với đúng một pose")
        if args.get("start_contact") == "escape" and args.get("start_q") is not None:
            problems.append("plan: escape chỉ hợp lệ khi start_q = null")
    if verb == "execute":
        problems += trajectory_problems("execute", args)
    if verb in ("execute", "run_plan") and not 0 < args["speed"] <= 1:
        problems.append(f"{verb}: speed phải trong (0; 1]")
    if verb == "wait" and not 0 < args["seconds"] <= 5:
        problems.append("wait: seconds phải trong (0; 5]")
    if verb == "reset" and ("layout" in args) == ("poses" in args):
        problems.append("reset: cần đúng một trong layout / poses")
    if verb == "run_plan":
        problems += _segments_problems(args["segments"])
    return problems


def trajectory_problems(where: str, traj: Mapping[str, Any]) -> list[str]:
    """Quỹ đạo lấy mẫu hỏng → BAD_ARGS (daemon_rpc §3.6, Q33): N = 0, `t`/`q`/`qd` khác số mẫu, giá trị không
    hữu hạn, `t` không tăng ngặt từ ≥ 0. Chỉ xét khi kiểu/hình đã đúng (lỗi kiểu do `_dict_problems` báo)."""
    try:
        t, q, qd = (np.asarray(traj[k], dtype=float) for k in ("t", "q", "qd"))
    except (KeyError, TypeError, ValueError):
        return []
    if t.ndim != 1 or q.ndim != 2 or qd.ndim != 2:
        return []
    if len(t) == 0:
        return [f"{where}: quỹ đạo không có mẫu nào"]
    if not len(t) == len(q) == len(qd):
        return [f"{where}: t, q, qd khác số mẫu ({len(t)}, {len(q)}, {len(qd)})"]
    if not (np.isfinite(t).all() and np.isfinite(q).all() and np.isfinite(qd).all()):
        return [f"{where}: có giá trị không hữu hạn"]
    if t[0] < 0 or np.any(np.diff(t) <= 0):
        return [f"{where}: t phải tăng ngặt từ ≥ 0"]
    return []


def _segments_problems(segments: list[Any]) -> list[str]:
    if not 1 <= len(segments) <= 8:
        return [f"run_plan: cần 1–8 đoạn, nhận {len(segments)}"]
    problems = []
    for i, s in enumerate(segments):
        spec = SEGMENT_ARG_SPECS.get(s.get("type") if isinstance(s, dict) else None)
        if spec is None:
            problems.append(f"run_plan.segments[{i}]: type phải là trajectory | gripper | wait")
            continue
        problems += _dict_problems(f"run_plan.segments[{i}]", spec, s, lists_ok=True)
        if s["type"] == "wait" and isinstance(s.get("seconds"), int | float) and not 0 < s["seconds"] <= 5:
            problems.append(f"run_plan.segments[{i}]: wait cần 0 < seconds ≤ 5")
        if s["type"] == "trajectory":
            problems += trajectory_problems(f"run_plan.segments[{i}]", s)
        if s["type"] == "trajectory" and s.get("start_contact") == "escape" and i > 0:
            problems.append(f"run_plan.segments[{i}]: đoạn escape chỉ được ở vị trí đầu tiên")
    return problems


def check_result(verb: str, result: Mapping[str, Any]) -> list[str]:
    """Chỗ sai của result (reply ok), daemon_rpc §3–§4: đủ khóa, không khóa lạ, mảng blob đúng dtype/hình."""
    problems = _dict_problems(f"{verb}.result", VERB_SPECS[verb][1], dict(result), lists_ok=False)
    if verb == "run_plan" and not problems:
        for i, s in enumerate(result["segments"]):
            problems += _dict_problems(
                f"run_plan.result.segments[{i}]", SEGMENT_RESULT_SPEC, s, lists_ok=False
            )
        if result["after"] is not None:
            problems += _dict_problems("run_plan.result.after", AFTER_SPEC, result["after"], lists_ok=False)
    if verb == "capture" and not problems and result["rgb"].shape[:2] != (result["height"], result["width"]):
        problems.append("capture: width/height khác hình của rgb")
    return problems


LEAK_KEYS = ("objects", "label_map", "seg", "prim", "aabb", "conditions")
LEAK_PREFIXES = ("gt_", "conditions")


def tool_reply_leaks(obj: Any, object_names: Sequence[str] = (), where: str = "result") -> list[str]:
    """Quét một reply của kênh tool (daemon_rpc §3, §7 mục 3): khóa ground truth, chuỗi /World/, tên vật."""
    if isinstance(obj, dict):
        problems = [
            f"{where}.{k}: khóa ground truth" for k in obj if k in LEAK_KEYS or k.startswith(LEAK_PREFIXES)
        ]
        for k, v in obj.items():
            problems += tool_reply_leaks(v, object_names, f"{where}.{k}")
        return problems
    if isinstance(obj, list):
        return [p for i, v in enumerate(obj) for p in tool_reply_leaks(v, object_names, f"{where}[{i}]")]
    if isinstance(obj, str) and ("/World/" in obj or any(n in obj for n in object_names)):
        return [f"{where}: chuỗi lộ ground truth {obj!r}"]
    return []


# ----------------------------------------------------------------------------- hộp ngón khi kẹp mở (§3.4.2)
# Bao lồi đo từ mesh ngón của Franka (stream A, `sim/notes/daemon_do_dac.md`; QUYET_DINH Q32), khung
# `panda_hand`: mỗi ngón 3 hộp bậc thang, x ∈ ±FINGER_HALF_X, |y| từ FINGER_Y_IN tới mặt ngoài của bậc, z theo
# bậc. Thay hộp một khối |y| ≤ 0,052 của văn bản 0.2 (hộp đó để lọt va chạm thật: khối xanh L1 bị xô 7,7 mm).
FINGER_HALF_X = 0.011
FINGER_Y_IN = 0.040
FINGER_BOX_STEPS = (  # (z từ, z tới, |y| mặt ngoài), m
    (0.058, 0.080, 0.0665),
    (0.080, 0.100, 0.0645),
    (0.100, 0.114, 0.0585),
)


def finger_box_parts() -> list[tuple[np.ndarray, np.ndarray]]:
    """Sáu hộp (tâm, nửa kích thước) trong khung `panda_hand`: ba bậc của ngón +y rồi ba bậc của ngón −y."""
    out = []
    for sign in (1.0, -1.0):
        for z0, z1, y_out in FINGER_BOX_STEPS:
            centre = np.array([0.0, sign * (FINGER_Y_IN + y_out) / 2, (z0 + z1) / 2])
            out.append((centre, np.array([FINGER_HALF_X, (y_out - FINGER_Y_IN) / 2, (z1 - z0) / 2])))
    return out


class SimError(RuntimeError):
    """Daemon trả lỗi tầng RPC (`ok = false`, mã thuộc RPC_ERRORS)."""

    def __init__(self, reply: Reply) -> None:
        self.reply, self.code = reply, reply.error["code"]
        super().__init__(f"{self.code}: {reply.error['message']}")


class SimTimeout(TimeoutError):
    """Hết thời gian chờ. Request ĐÃ gửi: daemon có thể vẫn chạy nó (vì vậy mới có deadline)."""

    def __init__(self, verb: str, timeout: float, req_id: str) -> None:
        super().__init__(f"{verb}: không có trả lời sau {timeout:.1f} s (req_id {req_id})")
        self.verb, self.timeout, self.req_id = verb, timeout, req_id


class SimClient:
    """Client tham chiếu của sim daemon (daemon_rpc §1.4): MỘT socket REQ cho MỖI lời gọi
    (connect → send → poll → recv → close, LINGER = 0), nên gọi song song từ nhiều luồng được."""

    def __init__(
        self, addr: str, *, clock: Callable[[], float] = time.time, new_id: Callable[[], str] = new_req_id
    ) -> None:
        self.addr, self._clock, self._new_id = addr, clock, new_id

    def call(
        self, verb: str, args: Mapping[str, Any] | None = None, *, timeout: float | None = None
    ) -> Reply:
        import zmq  # nhập muộn: contract_rt import được khi chưa có pyzmq

        timeout = timeout_for(verb, args) if timeout is None else timeout
        req_id = self._new_id()
        frames = encode_request(verb, args, req_id=req_id, deadline=self._clock() + timeout)
        sock = zmq.Context.instance().socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.connect(self.addr)
            sock.send_multipart(frames)
            if not sock.poll(int(timeout * 1000)):
                raise SimTimeout(verb, timeout, req_id)
            reply = decode_reply(sock.recv_multipart())
        finally:
            sock.close(linger=0)
        # reply PROTOCOL được mang req_id null (request hỏng không đọc được req_id; Q27): kiểm lỗi RPC TRƯỚC
        # req_id để client vẫn thấy mã PROTOCOL (0.2.4; trước đó thành WireError, stream D báo)
        if not reply.ok and (reply.req_id == req_id or reply.req_id is None):
            raise SimError(reply)
        if reply.req_id != req_id:
            raise WireError(f"reply cho req_id {reply.req_id}, đã gửi {req_id}")
        return reply

    def ping(self, timeout: float | None = None) -> Reply:
        return self.call("ping", timeout=timeout)


# ======================================== seed.py


def _window(mask: np.ndarray, r: int, reduce: Any, pad: bool) -> np.ndarray:
    h, w = mask.shape
    padded = np.pad(mask, r, constant_values=pad)
    out = mask.copy()
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out = reduce(out, padded[dy : dy + h, dx : dx + w])
    return out


def erode(mask: np.ndarray, r: int) -> np.ndarray:
    """Co mask r pixel (cửa sổ vuông (2r+1)²); ngoài ảnh tính là nền."""
    return _window(np.asarray(mask, bool), r, np.logical_and, False)


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Nới mask r pixel (cửa sổ vuông (2r+1)²)."""
    return _window(np.asarray(mask, bool), r, np.logical_or, False)


def backproject(depth: np.ndarray, mask: np.ndarray, K: Any, T_base_cam: Any) -> np.ndarray:
    """Pixel (u, v) trong mask có depth hữu hạn > 0 → điểm N×3 float32 trong panda_link0 (camera OpenCV)."""
    K, T = np.asarray(K, float), np.asarray(T_base_cam, float)
    v, u = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    z = depth[v, u].astype(float)
    cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
    return (cam @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


SEED_OBJECTS = ("mustard_bottle", "red_mug", "red_block", "blue_block", "tomato_soup_can")  # 5 vật nhỏ của L0
ROBOT_SEG_ID = 3  # id robot trong seg.png của bản export (0 nền, 2 bàn, 3 robot, vật từ 101)


@dataclass(frozen=True)
class SeedWorld:
    """Thế giới mà kho mồi gắn vào: `world_id`, `seq` của daemon đang dùng (từ `ping`)."""

    world_id: str
    seq: int
    stamp: float

    @classmethod
    def from_reply(cls, reply: Reply) -> SeedWorld:
        return cls(reply.world_id, reply.seq, reply.sim_time_s)


@dataclass(frozen=True)
class Seed:
    """Handle đã ghi: `obs`, và theo tên vật (chỉ bộ kiểm biết, kho thì không) {obj, mask, cloud}."""

    obs: str
    objects: dict[str, dict[str, str]]


def sample_scene(points: np.ndarray, limit: int, handle_id: str) -> np.ndarray:
    """Lấy mẫu tối đa `limit` điểm, seed = int(<8 hex của handle cloud>, 16) (§11.2), giữ thứ tự."""
    if len(points) <= limit:
        return points
    rng = np.random.default_rng(int(handle_id.split("_")[1], 16))
    return points[np.sort(rng.choice(len(points), limit, replace=False))]


def _box(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _png_bytes(array: np.ndarray) -> bytes:
    import io

    from PIL import Image  # nhập muộn (contract_rt)

    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


def seed_store(
    store: RunStore,
    fixture_dir: Path,
    *,
    world: SeedWorld | None = None,
    objects: Sequence[str] = SEED_OBJECTS,
    table_z: float = TABLE_Z_REPLAY_V1,
) -> Seed:
    """Kho mồi (§17): obs của fixture và obj/mask/cloud của từng vật, bằng mask GROUND TRUTH.

    `world` None: obs như ảnh phát lại (backend replay, world_id/seq null). Có `world` (từ `ping` của
    daemon đang dùng): backend sim, chép world_id, seq, kèm robot_q, T_base_hand, robot_mask.png.
    `table_z` mặc định 0,003 vì ảnh là bản export v1 (bàn cao hơn 3 mm). Ground truth chỉ được đọc ở đây;
    kho không chứa tên vật hay seg.png.
    """
    from PIL import Image  # nhập muộn (contract_rt)

    fixture_dir = Path(fixture_dir)
    meta = json.loads((fixture_dir / "meta_data.json").read_text())
    rgb = np.asarray(Image.open(fixture_dir / "rgb.png").convert("RGB"))
    depth = np.load(fixture_dir / "depth.npy").astype(np.float32)
    seg = np.asarray(Image.open(fixture_dir / "seg.png"))
    K, T = meta["intrinsics"], meta["camera_pose"]
    h, w = depth.shape
    lineage = {"world_id": None, "seq": None, "table_z": table_z}
    sim: dict[str, Any] = {"backend": "replay"}
    if world is not None:
        lineage |= {"world_id": world.world_id, "seq": world.seq}
        sim = {
            "backend": "sim",
            "stamp": world.stamp,
            "robot_q": meta["robot_joint_positions"],
            "T_base_hand": meta["T_base_hand"],
            "has_robot_mask": True,
        }
    robot = seg == ROBOT_SEG_ID
    common = {"created_by": "perception", "frame_id": ROBOT_BASE_FRAME, "kho_moi": True, **lineage}
    with store.create("obs", camera=meta["camera_name"], width=w, height=h, **common, **sim) as obs:
        (obs.path / "rgb.png").write_bytes(_png_bytes(rgb))
        np.save(obs.path / "depth.npy", depth)
        camera = {"camera": meta["camera_name"], "width": w, "height": h, "K": K, "T_base_cam": T}
        (obs.path / "camera.json").write_text(json.dumps(camera, indent=2))
        if world is not None:
            (obs.path / "robot_mask.png").write_bytes(_png_bytes(np.where(robot, 255, 0).astype(np.uint8)))
    valid = np.isfinite(depth) & (depth > 0)
    everything = backproject(depth, valid, K, T)
    lo, hi = np.array(SCENE_BOUNDS[:3]), np.array(SCENE_BOUNDS[3:])
    in_bounds = np.zeros((h, w), bool)
    in_bounds[np.nonzero(valid)] = np.all((everything >= lo) & (everything <= hi), axis=1)
    out = {}
    for mark, name in enumerate(objects):
        mask = seg == meta["label_map"][name]
        query = meta["object_aliases"][name][0]
        with store.create(
            "obj", parents=[obs.id], box=_box(mask), score=1.0, query=query, mark=mark, **common
        ) as obj:
            pass
        with store.create(
            "mask", parents=[obj.id], area_px=int(mask.sum()), box=_box(mask), mask_score=1.0, **common
        ) as m:
            (m.path / "mask.png").write_bytes(_png_bytes(np.where(mask, 255, 0).astype(np.uint8)))
        points = backproject(depth, erode(mask, 2), K, T)
        scene_mask = in_bounds & ~dilate(mask, 3) & ~dilate(robot, 3)
        with store.create("cloud", parents=[m.id], **{**common, "scene_bounds": list(SCENE_BOUNDS)}) as cloud:
            scene = sample_scene(backproject(depth, scene_mask, K, T), MAX_SCENE_POINTS, cloud.id)
            np.save(cloud.path / "points.npy", points)
            np.save(cloud.path / "scene_points.npy", scene)
            low, high = points.min(0).astype(float), points.max(0).astype(float)
            cloud.meta.update(
                num_points=len(points),
                num_scene_points=len(scene),
                centroid=points.mean(0).astype(float).tolist(),
                bbox_min=low.tolist(),
                bbox_max=high.tolist(),
                extent=(high - low).tolist(),
            )
        out[name] = {"obj": obj.id, "mask": m.id, "cloud": cloud.id}
    return Seed(obs.id, out)


def world_from_ping(client: SimClient) -> SeedWorld:
    """`world_id`, `seq` (và đồng hồ mô phỏng) của daemon đang dùng, đọc từ reply của `ping` (§17)."""
    return SeedWorld.from_reply(client.ping())
