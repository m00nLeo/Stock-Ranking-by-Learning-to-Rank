# code/: mã nguồn luận văn (Giai đoạn 3-5, luồng S)

Đây là phần duy nhất của dự án `E:/Thạc sĩ/Internship2/` được đẩy lên GitHub. Mọi tài liệu luận văn
(đề cương, giao thức, quyết định, PDF gốc...) nằm ngoài thư mục này và bị `.gitignore` chặn ở gốc dự án,
xem `../README.md` và `../00_Quan_ly_du_an/` (chỉ trên máy cục bộ, không lên GitHub).

## Nguyên tắc

- Mọi hằng số đã chốt ở Giai đoạn 2 (mốc chia dữ liệu, h, K, M, chi phí, lưới mô hình...) nằm ở
  `config/config.yaml`. Code không được lặp lại các con số này; luôn đọc từ file cấu hình.
- Không chọn tham số trên test. Cấu hình chỉ chọn một lần trên validation (charter mục 5, điều 3 và 10).
- Mỗi module code có test đi kèm trong `tests/`; sau mỗi module mới, chạy thêm một lượt kiểm chứng
  riêng (look-ahead, rò rỉ giữa các tầng, nhất quán as-of) theo quy ước ở charter mục 8.
- Artefact mô hình (trong `artifacts/`) phải có tên phiên bản và log số lần thử.

## Cấu trúc thư mục

```
code/
├── config/           # config.yaml, mọi hằng số đã chốt (D54-D65)
├── vnrank/           # package Python lõi, chạy được cả cục bộ lẫn trên Colab
│   ├── data/         # tải, làm sạch dữ liệu: entrade_client.py (3.2, D71), làm sạch (3.3)
│   ├── universe/     # universe theo thời điểm (3.4)
│   ├── features/     # feature_registry (3.5)
│   ├── labels/       # nhãn lợi suất + relevance (3.6), nhãn xu hướng triple-barrier (3.10),
│   │                 # trạng thái thị trường (3.11)
│   ├── splits/       # chia train/val/test, purge, embargo (3.7)
│   ├── asof/         # pipeline chế độ as-of (3.12)
│   ├── costs/        # mô hình chi phí VN (2.6, dùng ở 3.6 và nhãn xu hướng)
│   ├── models/       # baseline B0-B4, hồi quy-rồi-topK R1-R3, ranking L1, phân loại xu hướng T2 (4.x)
│   ├── evaluation/   # harness đánh giá: Newey-West, bootstrap khối, Holm, DSR/PBO (2.4, 4.1)
│   └── system/       # ba hàm đọc `xep_hang`, `xu_huong`, `ket_qua`; chatbot (S1-S12);
│                     # rag.py (D91, tra cứu code/docs/), sector_analysis.py (D91/D92, S13)
├── notebooks/        # notebook chạy trên Google Colab: pipeline dữ liệu, huấn luyện, đánh giá, demo
├── tests/            # unit test cho vnrank/, test khung của bước 3.1
├── docs/             # báo cáo kiểm tra theo bước (ví dụ 3_2_kiem_tra_du_lieu.md)
├── data/             # dữ liệu cục bộ (raw/interim/processed), KHÔNG lên GitHub, chỉ giữ cấu trúc
├── artifacts/        # model artefact có tên phiên bản, KHÔNG lên GitHub
├── outputs/          # bảng, hình, log chạy ra, KHÔNG lên GitHub
├── requirements.txt
└── README.md         # file này
```

## Chạy ở đâu

Theo quyết định ở `00_Quan_ly_du_an/decision_log.md` (bước 3.1, sau Run 31): thực nghiệm và hệ thống
minh họa đều chạy trên **Google Colab**, để đồng nhất môi trường. `vnrank/` là package Python thuần,
import được cả từ notebook Colab lẫn khi chạy thử cục bộ (ví dụ chạy `pytest` trước khi đẩy lên Colab).

Quy trình dự kiến trên Colab:
1. Clone repo GitHub này vào Colab (`!git clone ...`), hoặc mount Google Drive nếu cần dữ liệu lớn.
2. `pip install -r code/requirements.txt`.
3. Chạy notebook tương ứng trong `notebooks/`, notebook gọi vào các hàm trong `vnrank/`.
4. Model artefact và log ghi ra Google Drive (D64), không ghi vào `artifacts/` của repo.

## Cài đặt cục bộ (tùy chọn, để chạy test nhanh trước khi đẩy lên Colab)

```bash
pip install -r requirements.txt
pytest
```

## Trạng thái

**[SỬA, 21/11/2026, S10]** Mục này trước dừng ở "Giai đoạn 4 đang làm, 134 test PASS" (từ bước
4.2), bị bỏ quên không làm mới qua toàn bộ Giai đoạn 4, Giai đoạn 5 và luồng S sau đó, cùng kiểu
lỗi quy trình đã phát hiện và sửa ở `BRIEF_phien_moi.md` (D90). Nội dung 3.1-3.9 cũ giữ nguyên bên
dưới (vẫn đúng), nối thêm phần còn lại cho khớp hiện trạng.

Khung dự án (3.1) xong. Bước 3.2 (kiểm tra nguồn dữ liệu) xong, có giới hạn: `vnrank/data/entrade_client.py`
gọi API công khai Entrade/DNSE thay cho `vnstock` (bị PyPI cách ly, xem `docs/3_2_kiem_tra_du_lieu.md` và
`decision_log.md` D71); KHÔNG có dữ liệu mã đã hủy niêm yết, chấp nhận làm giới hạn của luận văn. Bước 3.3
(làm sạch dữ liệu) xong: `vnrank/data/cleaning.py` xác nhận giá đã điều chỉnh, phát hiện khóa trần/sàn qua
OHLC suy biến (D73). Bước 3.4 (universe theo thời điểm) xong: `vnrank/universe/build_universe.py` dựng
$U_t$ hằng ngày (150 mã, 01/2023-11/2026), tra VN30 theo kỳ, ước lượng số mã thiếu do bỏ mã hủy niêm yết
(D74, xem `docs/3_4_universe.md`). Bước 3.5 (sổ đăng ký feature) xong: `vnrank/features/feature_registry.py`
sinh 11 đặc trưng và chuẩn hóa chéo theo ngày (D76); phát hiện và sửa lỗi nguồn Entrade trả trùng ngày ở
3 ngày cụ thể, ảnh hưởng 521 mã (D77, xem `docs/3_5_feature_registry.md`). Bước 3.6 (nhãn 5/10/21 ngày,
gộp cả nội dung 3.10) xong: `vnrank/labels/labeling.py` tính nhãn hồi quy, mức liên quan, nhãn xu hướng
triple-barrier, quy tắc khóa trần/sàn (D78, xem `docs/3_6_nhan.md`). Bước 3.7 (chia train/validation/test,
purge, embargo) xong: `vnrank/splits/split_protocol.py` xác định cụ thể `test_end` (02/10/2026) và cài đặt
purge theo $t^1$ (D79, xem `docs/3_7_chia_du_lieu.md`). Bước 3.8 (kiểm tra leakage) xong:
`vnrank/evaluation/leakage_checks.py` kiểm tra xáo trộn nhãn và nhãn ngẫu nhiên (Rank IC gần 0 trên
validation, mô hình Ridge chỉ để kiểm tra, không phải mô hình chính thức, D80, xem
`docs/3_8_kiem_tra_leakage.md`). Bước 3.9 (tài liệu dataset) xong: data card đầy đủ cho bốn bảng
universe/feature/label/split, `data/processed/README.md` và `MANIFEST.md` (phiên bản `v20261107-ce5d2e5c`,
D81, xem `docs/3_9_dataset_card.md`).

**Giai đoạn 3 (3.1-3.13) nay đã XONG HOÀN TOÀN** (D85): thêm nhãn xu hướng/kiểm tra rò rỉ cho nhãn
xu hướng (3.13, D83), trạng thái thị trường theo ngày (3.11, D84, lần đầu Cline làm), pipeline chế
độ as-of mô phỏng hệ thống chạy thật (3.12, D85).

**Giai đoạn 4 (4.1-4.14) nay đã XONG HOÀN TOÀN** (D118, 17/11/2026), đã kiểm chứng lại trên Python
3.13.18 thật (khớp Colab, D120): harness đánh giá (Rank IC/ICIR, Newey-West, bootstrap khối, Holm,
4.1, `vnrank/evaluation/harness.py`/`multiple_testing.py`); bốn baseline B0-B4 (4.2); ba mô hình
hồi quy rồi top-K R1-R3 (4.3); mô hình xếp hạng L1 LambdaRank và kiểm định H1 (4.4); gộp đa horizon
F0/F1/F2 và H2 (4.5); phân loại xu hướng T2 và H3 (4.10); phân tích độ nhạy RQ3 (4.8); ablation
tích hợp xu hướng A0-A4 và H4 (4.13); SHAP cho L1 (4.9); DSR và PBO cho hai nhóm tìm kiếm độc lập
(4.14). **Kết quả chính: cả bốn giả thuyết H1-H4 đều KHÔNG được dữ liệu thật ủng hộ** (bằng chứng
thiếu vắng, không phải bằng chứng tín hiệu không tồn tại); DSR thấp và PBO gần 0,5 ở cả hai nhóm
củng cố kết luận này. Chi tiết số liệu: `05_Giai_doan_4_Thuc_nghiem/` (ngoài `code/`, không lên
GitHub).

**Giai đoạn 5 (5.1-5.4 và 5.7) đã xong:** script sinh bảng/hình báo cáo (5.1, `vnrank/evaluation/report_figures.py`);
mục Thảo luận, Hạn chế, ba chương Phương pháp/Thực nghiệm/Kết luận của luận văn (5.2-5.4), và mục
"Hệ thống minh họa và chatbot" (5.7 bản 3, D132/D144/D166), nằm ngoài `code/` (không phải mã nguồn).
Còn **5.5** (demo tích hợp vào luận văn — bước hiện tại, D161/D165) và **5.6** (gói tái lập, slide
bảo vệ).

**Luồng S (hệ thống minh họa, S1-S13 trừ S5-S7/S11 đã bỏ) ĐÃ XONG HOÀN TOÀN:** kiến trúc hệ thống (S1);
khung giao diện Gradio bốn tab, Xếp hạng/Xu hướng/Kết quả/Chatbot + RAG kèm lịch tháng thật (S2,
`vnrank/system/demo_gradio.py`, `read_functions.py`, `lich_thang.py`); dịch vụ xếp hạng và xu hướng
thật mở rộng cả ba kỳ hạn $h\in\{5,10,21\}$ ở tầng minh họa (S3/S4, `vnrank/system/artifact_loader.py`,
D144); trang kết quả thật cho `ket_qua()` (S8, `vnrank/evaluation/system_results.py`); chatbot dùng
công cụ, gồm RAG tra cứu báo cáo kỹ thuật, hai công cụ nền tảng `gioi_thieu_he_thong`/`danh_sach_ma`,
kiểm tất định lọc sàn/ngành và dịch lỗi tự nhiên `lam_dep_loi` (S12, `vnrank/system/chatbot.py`,
`rag.py`, `deterministic_checks.py`, `messages.py` — chạy nền Groq Cloud, D135-D160; bộ 40 câu đã
đạt ngưỡng N1-N5 dưới Gemini D117/D124, chưa chạy lại dưới Groq); kiểm thử hệ thống đạt ba kiểm
H1-H3 (S9, `bao_cao_kiem_thu_he_thong.md`, ngoài `code/`); đóng gói và kịch bản demo (S10, D130);
phân tích/lọc cổ phiếu theo 11 nhóm ngành GICS trên toàn thị trường, 707/707 mã (S13, D91/D92/D147-D148,
`vnrank/system/sector_analysis.py`, `data/processed/sector_mapping.csv`).

**Lớp trình bày web bổ sung "Rankfolio" (D157-D158, khép lại D161):** backend FastAPI mỏng
(`vnrank/api/`) bọc lại cùng hàm đọc và chatbot + frontend Next.js 16 (`code/web/`), build và chạy
thử cục bộ thành công (chưa deploy công khai, xem `code/HUONG_DAN_DEPLOY.md`). Luồng Colab/Gradio
vẫn giữ nguyên làm cơ sở nghiệm thu chính.

**463/463 test PASS cục bộ** (cập nhật 02/12/2026, D170-D174, thêm 4 test hồi quy bộ dọn D0/D1/D2 ở D174; `code/.venv`, Python 3.12.10: thêm
4 test kiểm văn phong `WP-0` và 6 test chunking RAG phân cấp `WP-1`, kho RAG gồm 18 file / 154 chunks /
max 350 từ; trước đó: 449 test tại D169, 442 test tại D160, 350 test tại S10). Chi tiết đầy đủ từng
quyết định: `00_Quan_ly_du_an/decision_log.md` (ngoài `code/`, không lên GitHub cùng mọi tài liệu luận văn).

## Chạy demo (hệ thống minh họa)

Môi trường chính thức là Google Colab (xem "Chạy ở đâu" phía trên). Thứ tự chạy
`notebooks/07_system_demo.ipynb`:

1. Mount Google Drive (ô mục 1, tùy chọn, cần nếu muốn dùng dữ liệu thật).
2. Sửa `REPO_URL` thành URL repo GitHub thật, chạy ô clone và cài `requirements.txt` (ô mục 2).
3. Đồng bộ dữ liệu đã xử lý từ Drive (ô mục 2b), **chỉ cần nếu muốn xem dữ liệu THẬT**: tải các
   file `code/data/processed/*.csv` của máy cục bộ lên `MyDrive/vnrank/data_processed/` trước khi
   chạy ô này. Nếu bỏ qua bước này, ô mục 3 tự động dùng dữ liệu mẫu (mock, tất định, sinh bởi
   `read_functions.tao_du_lieu_mau()`/`nap_du_lieu_mau()`), đủ để xem khung giao diện mà không cần
   dữ liệu thật của dự án.
4. Chạy ô mục 3: `demo_gradio.build_app(du_lieu_that=DUNG_DU_LIEU_THAT)` rồi `.launch()`. Biến
   `DUNG_DU_LIEU_THAT` tự đặt theo kết quả đồng bộ Drive ở bước trên (thật nếu đồng bộ được, mock
   nếu không), không cần tự gọi `nap_artefact_that()` bằng tay. Giao diện mở một link chia sẻ tạm
   thời (`share=True`), có bốn tab: Xếp hạng, Xu hướng, Kết quả, Chatbot + RAG (xem kịch bản demo
   bên dưới).
5. (Tùy chọn, ô mục 6) Chạy lại bộ kiểm thử chatbot 40 câu: cần biến môi trường `GROQ_API_KEY`
   (lấy miễn phí tại https://console.groq.com — đổi từ Gemini sang Groq Cloud, D135, vì Gemini
   free-tier hay báo lỗi 503 quá tải). Có thể cần chạy qua nhiều ngày tùy hạn mức free-tier hiện
   hành của Groq (xem `decision_log.md` D112, D117, D135).

### Kịch bản demo (bốn tab Gradio)

- **Tab "Xếp hạng".** Nhập Ngày (`YYYY-MM-DD`, mặc định `2025-07-15`), chọn `h` (5, 10 hoặc 21) và
  `K`, bấm "Xem xếp hạng". Giao diện trả về ngày dữ liệu thật đã dùng (có thể khác ngày nhập, lấy
  ngày quyết định gần nhất không vượt quá ngày đã nhập), mã băm cấu hình, và bảng Top-`K` mã theo
  `diem_xep_hang` kèm `diem_xu_huong` (có thể lọc theo sàn HOSE/HNX và 11 nhóm ngành GICS).
  **[SỬA D144, D169]:** tầng minh họa nay hỗ trợ đầy đủ dữ liệu thật cho cả ba kỳ hạn `h ∈ {5, 10, 21}`
  (trước D144 chỉ `h=5`; mở rộng này CHỈ ở tầng minh họa, không làm đổi hay mở lại kết luận kiểm định
  H4 chính thức vốn khóa ở `h=5`).
- **Tab "Xu hướng".** Nhập Mã cổ phiếu (ví dụ `AAA`), Ngày, `h`, bấm "Xem xu hướng". Trả về xác
  suất tăng/ngang/giảm thô và `diem_xu_huong` (hiệu `p_tang - p_giam`), kèm chú thích bắt buộc
  "điểm của mô hình, không phải xác suất đã hiệu chuẩn" và hạng của mã theo điểm xếp hạng.
- **Tab "Kết quả".** Chọn `h`, `K`, mức chi phí (`thấp`/`cơ sở`/`cao`), bấm "Xem kết quả". Trả về
  bảng ba cấu hình (A1, B0, B2) với sáu thước đo: `rank_ic`, `precision_at_k`,
  `loi_suat_nam_hoa_rong`, `sharpe_rong`, `mdd`, `turnover`, trên toàn giai đoạn test đã đóng băng
  (không tính lại). Đây là số liệu minh họa cho hệ thống, không dùng để kết luận về các câu hỏi
  nghiên cứu chính (xem mục Hạn chế của luận văn và `bao_cao_kiem_thu_he_thong.md`).
- **Tab "Chatbot + RAG".** Nhập câu hỏi tiếng Việt, bấm "Gửi câu hỏi". Gọi `chatbot.tra_loi()` thật
  (cần `GROQ_API_KEY`) — dùng công cụ `xep_hang`/`xu_huong`/`ket_qua` cho câu hỏi số liệu, hoặc
  `tra_cuu_phuong_phap` (RAG trên `code/docs/`) cho câu hỏi về phương pháp. Từ chối câu hỏi ngoài
  phạm vi, không đưa khuyến nghị mua/bán/nắm giữ. Thiếu `GROQ_API_KEY` hoặc lỗi API (vd quá tải)
  hiển thị rõ ràng trên tab, không làm vỡ giao diện.

Mỗi tab đều hiển thị nguyên văn thông báo lỗi nếu tham số không hợp lệ hoặc chưa có dữ liệu cho
tổ hợp đã chọn, thay vì lỗi hệ thống.

**[D130, 22/11/2026]** Không làm video hay slide demo riêng (quyết định người dùng): kịch bản
demo bằng chữ ở trên đã đủ để tự chạy hoặc trình bày trực tiếp trên giao diện Gradio khi cần.
