"""Server MCP `grasp` (stdio), hợp đồng tool 0.2 §10.1 (bản phát hành 0.2.5: tham số `rank`).

Chạy: `uv run --project /…/grasp python -m franka_grasp.mcp_server`. Một tool, `generate_grasps`. Khởi động
không cần GraspGenX sẵn sàng (§10.3 bước 4): thiếu backend thì từng lời gọi trả `BACKEND_UNAVAILABLE`.
Không đọc `FRANKA_SIM_EVAL_ADDR` (kênh chấm, Q12).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from mcp.server.mcpserver import MCPServer

from grasp.contract_rt import contract_tool
from grasp.tool import Generator, GraspTool

DESCRIPTION = (
    "Sinh tư thế kẹp 6-DoF cho đám điểm `cloud_id` (handle cloud_… của object_point_cloud) bằng "
    "GraspGenX, rồi lọc theo thứ tự: hướng tiến (approach: any | top | side), vùng làm việc, độ tin cậy "
    "(min_confidence, tự hạ về 0,5 rồi lấy 20 điểm cao nhất nếu thiếu), bề rộng (bỏ grasp kẹp vật rộng "
    "≥ 7,5 cm), va chạm với cảnh. Giữ tối đa 32 grasp tin cậy cao nhất. Mỗi ứng viên có "
    "closing_view_cos (0..1): |cos| giữa trục khép của tay và tia nhìn ngang của camera đã chụp ảnh; "
    "1 = hai ngón khép dọc tia nhìn (trước và sau vật), phần bị che của đám điểm nằm giữa hai ngón. "
    "rank: confidence (mặc định, tin cậy giảm dần) | view_closing (xếp lại 32 grasp theo closing_view_cos "
    "giảm dần, hòa thì tin cậy; dùng cho vật cao cùng approach=top rồi plan_grasp prefer 8 chỉ số đầu). "
    "Trả handle grasps_… theo thứ tự rank, 8 ứng viên đầu và một ảnh vẽ 8 chạc đầu có số index. Không còn "
    "grasp nào → NO_GRASPS, details.funnel cho biết bước nào về 0. GraspGenX lấy mẫu ngẫu nhiên: gọi lại "
    "cho kết quả khác."
)
INSTRUCTIONS = "Server grasp của PoC Franka: sinh và lọc grasp cho tay kẹp franka_panda (hợp đồng tool 0.2)."


def build_server(env: Mapping[str, str] | None = None, client: Generator | None = None) -> MCPServer:
    tool = GraspTool(os.environ if env is None else env, client)
    server = MCPServer("grasp", instructions=INSTRUCTIONS)
    server.add_tool(contract_tool(tool.generate_grasps), name="generate_grasps", description=DESCRIPTION)
    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
