"""Cấu hình của server `grasp`, đọc từ biến môi trường (hợp đồng v0.2 §10.2)."""

from __future__ import annotations

import os
from collections.abc import Mapping

DEFAULT_GRASPGENX_ADDR = "tcp://127.0.0.1:5556"
DEFAULT_GRIPPER = "franka_panda"


def _get(env: Mapping[str, str] | None, key: str, default: str) -> str:
    value = (os.environ if env is None else env).get(key, "").strip()
    return value or default


def graspgenx_addr(env: Mapping[str, str] | None = None) -> str:
    """Địa chỉ ZMQ của GraspGenX server (`FRANKA_GRASPGENX_ADDR`), chỉ nhận tcp://."""
    addr = _get(env, "FRANKA_GRASPGENX_ADDR", DEFAULT_GRASPGENX_ADDR)
    if not addr.startswith("tcp://"):
        raise ValueError(f"FRANKA_GRASPGENX_ADDR phải dạng tcp://host:port, nhận {addr!r}")
    return addr


def gripper_name(env: Mapping[str, str] | None = None) -> str:
    """Khóa bảng tay kẹp (`FRANKA_GRIPPER`, hợp đồng §9.7)."""
    return _get(env, "FRANKA_GRIPPER", DEFAULT_GRIPPER)
