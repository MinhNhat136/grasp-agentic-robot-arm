"""franka_grasp: server MCP `grasp` (hợp đồng tool v0.2 §12, chủ duy nhất của khung tay kẹp §9.7).

Không import torch hay graspgenx: GraspGenX chạy ở tiến trình riêng, nói chuyện qua ZMQ (msgpack).
"""

__version__ = "0.1.0"
