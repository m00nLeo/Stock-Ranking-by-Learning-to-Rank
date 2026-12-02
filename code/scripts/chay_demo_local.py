"""Chạy giao diện Gradio (S2) cục bộ, dùng dữ liệu THẬT đã đóng băng (`du_lieu_that=True`) — không
cần Google Colab (xác nhận chạy được cục bộ từ D134). Cần biến môi trường `GROQ_API_KEY` để tab
"Chatbot + RAG" hoạt động thật (lấy miễn phí tại https://console.groq.com); thiếu biến này, ba tab
còn lại (Xếp hạng, Xu hướng, Kết quả) vẫn chạy bình thường, chỉ tab chatbot báo rõ thiếu khoá.

Cách chạy (từ thư mục `code/`, venv đã kích hoạt):

    # PowerShell (Windows)
    $env:GROQ_API_KEY = "gsk_..."
    python scripts/chay_demo_local.py

    # Bash
    GROQ_API_KEY=gsk_... python scripts/chay_demo_local.py

Mở trình duyệt tại địa chỉ in ra (mặc định http://127.0.0.1:7860). Dừng bằng Ctrl+C — PHẢI dừng hẳn
(không chỉ đóng tab trình duyệt) trước khi chạy lại sau khi sửa code, nếu không server cũ còn sống
sẽ phục vụ code cũ (đã gặp nhiều lần, xem decision_log D140/D146)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.getcwd())  # chạy từ thư mục `code/` — cùng quy ước `chay_40_cau_that.py`

from vnrank.system.demo_gradio import build_app

if __name__ == "__main__":
    build_app(du_lieu_that=True).launch()
