# Lệnh làm việc của server MCP `grasp` (stream C). Chạy trong thư mục grasp/; `make` liệt kê các lệnh.
# Môi trường Python do uv quản lý (.venv, khóa phiên bản trong uv.lock). Không torch, không GPU:
# GraspGenX chạy ở tiến trình riêng (../graspgenx/runtime/start_server.sh, tcp://127.0.0.1:5556).

UV ?= uv
CODE := src tests recording

.DEFAULT_GOAL := help
.PHONY: help setup test lint format check lab graspgenx-status record record-all clean

help: ## Liệt kê các lệnh
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  make %-17s %s\n", $$1, $$2}'

setup: ## Cài môi trường đúng theo uv.lock (Python 3.12, mcp 2.3.0, công cụ dev)
	$(UV) sync --locked

test: ## Toàn bộ test (test cần GraspGenX thật tự bỏ qua khi server tắt)
	$(UV) run pytest -q

lint: ## Kiểm tra lint và định dạng code (ruff)
	$(UV) run ruff check $(CODE)
	$(UV) run ruff format --check $(CODE)

format: ## Tự sửa định dạng và lỗi lint sửa được
	$(UV) run ruff format $(CODE)
	$(UV) run ruff check --fix $(CODE)

check: lint test ## Chạy trước khi giao việc: lint rồi toàn bộ test

lab: ## Mở JupyterLab để xem các notebook
	$(UV) run jupyter lab

graspgenx-status: ## GraspGenX ZMQ server có đang chạy không (mã 0 = khỏe)
	../graspgenx/runtime/status.sh

clean: ## Xóa cache của pytest, ruff, Python (giữ .venv)
	rm -rf .pytest_cache .ruff_cache
	find $(CODE) -name __pycache__ -type d -prune -exec rm -rf {} +
