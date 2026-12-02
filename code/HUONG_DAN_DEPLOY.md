# Hướng dẫn deploy trang web demo (backend Render.com + frontend Vercel)

**Trạng thái: ĐÃ CHUẨN BỊ SẴN SÀNG DEPLOY THEO CÁCH 1 (WP-2, 02/12/2026) — chờ người dùng đẩy lên GitHub và bấm deploy.**
File này hướng dẫn từng bước để NGƯỜI DÙNG tự thao tác trên GitHub, Render.com và Vercel. Xem bối cảnh đầy đủ ở `00_Quan_ly_du_an/PLAN_hoan_thien_thuc_tap_2.md` (WP-2) và `03_Giai_doan_2_Cu_the_hoa/8_He_thong_minh_hoa/ke_hoach_trien_khai_web_demo.md`.

**[CẬP NHẬT, 02/12/2026, WP-2 Cách 1]:**
- Đã mở ngoại lệ hẹp trong `.gitignore` gốc cho đúng 7 file artefact đóng băng trong `code/data/export/` (~23,5 MB, lớn nhất 11,9 MB) và đúng 1 file `code/data/processed/sector_mapping.csv` (44,9 KB), giúp Render (Root Directory `code`) và Vercel (Root Directory `code/web`) deploy chung từ nhánh `main` duy nhất mà không xung đột nhánh; toàn bộ dữ liệu nghiên cứu nặng (~200 MB) vẫn bị chặn.
- Kho tài liệu RAG `code/docs/` (18 file, 154 chunks sau WP-1 và đánh giá lại) đã tự động được chép vào Docker image qua dòng `COPY docs docs` của `code/Dockerfile`.
- Đã đo thực tế mức chiếm dụng tài nguyên backend cục bộ: nạp 7 file CSV + 154 chunks RAG mất ~7,3 giây, chiếm **112,7 MB RAM** (dư nhiều dưới mức trần 512 MB gói Free của Render).

**[SỬA, 27/11/2026]** Bước 1 trước hướng dẫn deploy backend lên Hugging Face Spaces (SDK Docker).
Đến nay HF đã siết chính sách: chạy Space trên compute (Docker hoặc Gradio SDK), kể cả gói
"cpu-basic" vốn ghi là miễn phí trên trang pricing, nay cần tài khoản PRO trả phí (nhiều báo cáo
trùng khớp trên diễn đàn HF giữa 2026, trang pricing và tài liệu Hub hiện mâu thuẫn nhau về điểm
này). Đổi sang **Render.com** (Web Service, SDK Docker, gói Free, không cần thẻ) — `Dockerfile` đã
sửa để lắng nghe theo biến `$PORT` do Render cấp thay vì cố định cổng 7860 của HF Spaces.

Luồng Colab/Gradio hiện có (cơ sở nghiệm thu N1-N5/H1-H3) **không bị đụng tới** — đây chỉ là một lớp
trình bày bổ sung, demo cho hội đồng xem đẹp hơn, luôn truy cập được.

## 0. Trước khi bắt đầu

Chạy một lần (nếu `code/data/export/` chưa có hoặc artefact đã đổi):

```bash
cd code
python scripts/xuat_artefact_phuc_vu.py
```

In ra kích thước 6 bảng CSV (đã đo thực tế ~21,5MB tổng, D157) và ghi vào `code/data/export/`.

## 1. Backend — Render.com (Web Service, SDK Docker, gói Free)

1. Tạo tài khoản Render (nếu chưa có): https://dashboard.render.com/register — không cần thẻ tín
   dụng cho gói Free tại thời điểm viết hướng dẫn này (kiểm tra lại chính sách hiện hành lúc đăng
   ký, vì các nhà cung cấp hay đổi điều khoản gói free).
2. `code/` phải nằm trong một repo Git mà Render đọc được. Nếu đã đẩy `code/` lên GitHub cùng repo
   chính của dự án thì dùng luôn repo đó; Render cho chọn **Root Directory** nên không cần tách
   repo riêng như trước (khác HF Spaces, vốn bắt buộc một repo Git riêng cho mỗi Space).
3. Trên dashboard Render: **New → Web Service**, chọn **Build and deploy from a Git repository**,
   kết nối repo GitHub của dự án.
   - **Root Directory:** `code`
   - **Runtime:** Docker (Render tự nhận diện `Dockerfile` trong Root Directory)
   - **Instance Type:** Free
4. Mục **Environment** (biến môi trường), thêm:
   - `GROQ_API_KEY` = khóa API Groq Cloud (lấy miễn phí tại https://console.groq.com) — đánh dấu
     **Secret**, **không bao giờ ghi khóa này trong code hay commit vào repo.**
   - (Tùy chọn, siết CORS sau khi có URL Vercel ở bước 2) `VNRANK_ALLOWED_ORIGINS` =
     `https://ten-du-an.vercel.app`
5. **Create Web Service.** Render tự build Docker image từ `Dockerfile` (đã sửa để lắng nghe biến
   `$PORT` do Render cấp) và chạy `uvicorn`. Theo dõi log build/deploy ở tab **Logs**.
6. Sau khi service chạy (trạng thái "Live"), URL backend là dạng:
   `https://<ten-service>.onrender.com`
7. **Lưu ý "ngủ đông":** gói Free của Render tự tắt service sau khoảng 15 phút không có truy cập,
   và cần vài chục giây để "thức dậy" ở lần gọi đầu — giống đúng nhược điểm từng có với Hugging
   Face Spaces; giao diện frontend (`lib/api.ts`) đã có sẵn thông báo lỗi kết nối chung chung cho
   trường hợp này, thử gọi lại sau khi service thức dậy hẳn.

## 2. Frontend — Vercel

1. Đẩy thư mục `code/web/` lên một repo GitHub (có thể dùng chung repo chính của dự án, vì `code/`
   đã được theo dõi, hoặc một repo riêng).
2. Tạo tài khoản Vercel (nếu chưa có): https://vercel.com/signup
3. **Add New → Project**, chọn repo vừa đẩy, đặt **Root Directory** = `code/web`.
4. Mục **Environment Variables**, thêm:
   - `NEXT_PUBLIC_API_BASE_URL` = URL backend ở bước 1.6 (ví dụ
     `https://<ten-service>.onrender.com`)
5. Deploy. Vercel tự nhận diện Next.js, chạy `npm run build`.
6. Sau khi deploy xong, mở link Vercel thật, thử cả bốn khu vực (Xếp hạng, Xu hướng & Biểu đồ giá,
   Kết quả nghiên cứu, Chatbot) và dashboard cố định ở đầu trang.

## 3. Kiểm tra sau khi deploy xong (checklist)

- [ ] `https://<ten-service>.onrender.com/meta` trả JSON có `canh_bao` (câu cảnh báo pháp lý cố định).
- [ ] Frontend Vercel mở được, không lỗi CORS (nếu lỗi CORS, kiểm tra biến môi trường
      `VNRANK_ALLOWED_ORIGINS` ở Render — mặc định `"*"`, có thể giới hạn lại thành đúng domain Vercel
      sau khi deploy xong để siết CORS, ví dụ `VNRANK_ALLOWED_ORIGINS=https://ten-du-an.vercel.app`).
- [ ] Tab Xếp hạng: chọn ngày trên lịch (chỉ bấm được ngày trong giai đoạn test), đổi h/K/sàn/ngành.
- [ ] Tab Xu hướng & Biểu đồ giá: nhập một mã bất kỳ, xem chart và thông tin xác suất.
- [ ] Tab Kết quả nghiên cứu: đổi h/K/mức chi phí.
- [ ] Tab Chatbot: hỏi một câu trong phạm vi (ví dụ "Top 10 mã ngày gần nhất") — chờ service thức
      dậy nếu lần đầu chậm; xác nhận câu trả lời có câu cảnh báo pháp lý cố định.
- [ ] Đổi theme sáng/tối, xác nhận chuyển mượt, đúng bảng màu đã chốt (D157).

## 4. Việc CHƯA làm (để lại phiên sau, theo đúng ràng buộc đã nhận)

- Khóa truy cập (mật khẩu/đăng nhập) cho frontend/backend.
- Giới hạn CORS chặt hơn `"*"` (xem gợi ý `VNRANK_ALLOWED_ORIGINS` ở trên).
- Theo dõi chi phí/hạn mức Groq Cloud khi demo thật cho hội đồng (free-tier có giới hạn request).
