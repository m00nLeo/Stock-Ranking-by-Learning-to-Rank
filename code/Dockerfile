# Dockerfile cho backend web demo — chỉ đóng gói lớp HTTP mỏng (`vnrank/api/app.py`) bọc ba hàm
# đọc + chatbot, KHÔNG đóng gói đường ống nghiên cứu (không cần lightgbm/xgboost/scikit-learn/gradio).
# Artefact phục vụ (CSV) đã xuất sẵn qua `scripts/xuat_artefact_phuc_vu.py` trước khi build image —
# xem `huong_dan_deploy.md`. Host: Render.com (Web Service, SDK Docker) — Render đặt biến môi
# trường $PORT lúc chạy, container phải lắng nghe đúng cổng đó (không cố định 7860 như trước, lúc
# còn nhắm tới Hugging Face Spaces).
FROM python:3.12-slim

WORKDIR /app

COPY requirements_api.txt .
RUN pip install --no-cache-dir -r requirements_api.txt

COPY vnrank/__init__.py vnrank/__init__.py
COPY vnrank/system vnrank/system
COPY vnrank/api vnrank/api
COPY config config
COPY docs docs
COPY data/export data/export
COPY data/processed/sector_mapping.csv data/processed/sector_mapping.csv

# 7860 chỉ là giá trị mặc định khi chạy cục bộ (`docker run -p 7860:7860 ...` không đặt PORT);
# Render.com ghi đè $PORT lúc chạy thật, câu lệnh dưới đọc biến này (dạng shell, không phải exec,
# để $PORT được shell thay giá trị).
EXPOSE 7860
ENV PORT=7860

CMD uvicorn vnrank.api.app:app --host 0.0.0.0 --port $PORT
