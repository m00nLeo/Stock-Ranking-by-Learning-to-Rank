"""Chatbot hoàn chỉnh (bước S12, `system_architecture.md` mục 5): LLM qua API có gọi hàm, BỐN công
cụ — ba hàm đọc đã có (`xep_hang`, `xu_huong`, `ket_qua`, dùng thẳng `read_functions.py`, không
sửa) và THÊM `tra_cuu_phuong_phap` (bọc `rag.search()` trên kho `code/docs/*.md`, trả đoạn văn bản
thay vì JSON số liệu — phần mở rộng đã ghi ở mục 5 "Mở rộng chưa có trong đặc tả gốc", thiết kế khi
triển khai S12/D110). Không có bộ nhớ hội thoại, mỗi câu hỏi độc lập, temperature 0.

**Nhà cung cấp/model**: [SỬA, D135] Ban đầu dùng Google Gemini (`google-genai`, D110-D112), nhưng
gặp lỗi 503 quá tải lặp lại nhiều lần trên free-tier khi chạy demo cục bộ. Đổi sang Groq Cloud
(API tương thích chuẩn OpenAI — `tools`/`tool_calls` dạng JSON schema, không phải `types.Tool` của
Gemini). [SỬA, D136] `llama-3.3-70b-versatile` rồi `llama-3.1-8b-instant` đều báo lỗi 404 "does not
exist or you do not have access" trên tài khoản free-tier thật — danh sách model Groq thay đổi
nhanh, không nên ghim cứng một model duy nhất mà không có cách đổi không cần sửa code. Đổi tên
model đọc từ biến môi trường `GROQ_MODEL` (mặc định `openai/gpt-oss-120b` — xác nhận có trong danh
sách model tài khoản thật của người dùng qua `client.models.list()`, hỗ trợ gọi hàm). Nếu model mặc
định cũng không còn khả dụng, đặt `GROQ_MODEL` trỏ sang model khác đang có quyền truy cập (liệt kê
bằng `client.models.list()`), không cần sửa file này. Lưu ý: không phải mọi model Groq đều hỗ trợ
gọi hàm — các model ASR (`whisper-*`), TTS (`canopylabs/*`), hay phân loại an toàn
(`meta-llama/llama-prompt-guard-*`, `openai/gpt-oss-safeguard-*`) không dùng được cho chatbot này.
Interface công khai `tra_loi()` giữ nguyên hợp đồng (tham số, 8 trường log trả về) để không ảnh
hưởng `demo_gradio.py`/`chay_40_cau_that.py` ngoài việc đổi biến môi trường `GEMINI_API_KEY` thành
`GROQ_API_KEY`. Bộ kết quả N1-N5 đã báo cáo trong luận văn đo trên Gemini — cần chạy lại
`chay_40_cau_that.py` dưới Groq để có số liệu N1-N5 đại diện đúng cho hệ thống hiện hành.

Đủ 7 bước theo mục 5:
1. Gửi câu hỏi + mô tả bốn công cụ + system prompt cho LLM.
2. LLM KHÔNG gọi hàm thì trả câu từ chối mẫu, KHÔNG hiển thị văn bản tự do của LLM.
3. LLM gọi hàm thì chạy hàm thật (`read_functions.py` đã tự kiểm tham số, trả `{"loi": ...}` nếu
   sai — không cần một lớp kiểm tham số riêng ở đây).
4. LLM nhận JSON/đoạn văn bản, viết câu trả lời tiếng Việt CHỈ dựa trên đó (gọi LLM lần hai).
5. Kiểm tất định (`deterministic_checks.py`): hỏng thì hiển thị bảng mẫu (`messages.py`) thay câu
   của LLM.
6. Gắn câu cảnh báo cố định + ngày dữ liệu — CHỈ cho nhánh JSON số liệu thành công (không áp cho
   RAG, vì câu cảnh báo nói về "kết quả của mô hình nghiên cứu", không phải tra cứu phương pháp).
7. Ghi một dòng log JSONL mỗi lượt, CỤC BỘ (file trong `code/data/processed/`, chưa nối Google
   Drive — để lại cho lúc chạy trên Colab thật).
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from groq import Groq

from vnrank.system import deterministic_checks as checks
from vnrank.system import messages as msg
from vnrank.system import rag
from vnrank.system import read_functions as rf

CODE_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = CODE_ROOT / "docs"
LOG_PATH = CODE_ROOT / "data" / "processed" / "chatbot_log.jsonl"

# [MỚI, D138, mở rộng D139] Dọn tham chiếu nội bộ (mã quyết định, ngày quyết định, nhãn bước/giai
# đoạn, tên file, câu dẫn nguồn) khỏi nội dung RAG TRƯỚC KHI đưa cho LLM — dựa vào mỗi system
# prompt dặn LLM "đừng nhắc" KHÔNG đủ tin cậy (xác nhận qua thực tế chạy thật nhiều lần: LLM vẫn
# lặp "D43 (26/10/2026)", và tự bịa câu dẫn nguồn kiểu "Theo tài liệu kiểm tra rò rỉ
# (3_13_kiem_tra_leakage_tang_xu_huong.md)" dù tên file đó không hề ở trong dấu backtick).
# Quy ước ngày trong `code/docs/*.md`: ngày có định dạng NGÀY-trước (DD/MM/YYYY, DD-MM-YYYY,
# DD.MM.YYYY) LUÔN là ngày quyết định nội bộ — ngày dữ liệu thật của hệ thống luôn ở dạng
# NĂM-trước (YYYY-MM-DD), không trùng mẫu này — an toàn để lọc bỏ không nhầm dữ liệu thật.
_DUOI_FILE = r"(?:md|py|csv|json|ya?ml|html)"
_RE_TEN_FILE = re.compile(r"\b[\w][\w./\\-]*\." + _DUOI_FILE + r"\b")  # KHÔNG bắt buộc có backtick
_RE_NGAY_NOI_BO = re.compile(r"\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{4}\b")  # DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY
# D0, D1, D2 là tên mô hình đối chứng (Dummy) trong nghiên cứu, KHÔNG phải mã quyết định nội bộ:
# loại khỏi mẫu để chatbot không xóa tên đối chứng khi trình bày kết quả H3/H4d. D10 trở lên vẫn bị dọn.
_NOT_DUMMY = r"D(?!0\b|1\b|2\b)"
_RE_MA_QUYET_DINH = re.compile(r"\b" + _NOT_DUMMY + r"\d{1,4}(?:\s*[-/,]\s*(?:" + _NOT_DUMMY + r")?\d{1,4})*\b")
_RE_NHAN_BUOC = re.compile(r"\b(?:[Mm]ục|[Bb]ước|[Gg]iai đoạn|[Cc]ấp)\s*\d+(?:\.\d+)*\b")

# Ngoặc (thường, vuông, hoặc 【 】 kiểu LLM hay tự dùng để "trích dẫn nguồn") chứa MỘT tham chiếu
# nội bộ bất kỳ (tên file, mã quyết định, ngày nội bộ) — bỏ NGUYÊN CẢ CỤM trong ngoặc, không chỉ
# token bên trong, để không để sót chữ nối mồ côi kiểu "(trước )".
_RE_NGOAC_CO_THAM_CHIEU = re.compile(
    r"[(\[【][^()\[\]【】]*(?:"
    r"[\w][\w./\\-]*\." + _DUOI_FILE +
    r"|\b" + _NOT_DUMMY + r"\d{1,4}\b"
    r"|\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{4}\b"
    r")[^()\[\]【】]*[)\]】]"
)

# Câu dẫn nguồn kiểu "Theo/Dựa trên/Căn cứ vào/Thông qua tài liệu/báo cáo/công cụ/hàm/nguồn <mô tả
# ngắn><điểm neo>" — bỏ NGUYÊN CẢ CỤM dẫn nhập này (không chỉ riêng phần trong ngoặc), vì bản thân
# việc "trích dẫn nguồn" là tham chiếu nội bộ. BA điểm neo an toàn (biết chắc nên dừng ở đâu, tránh
# ăn lan sang nội dung thật): (1) một cặp ngoặc theo sau mô tả, (2) một trong bốn tên hàm đã biết,
# (3) một dấu phẩy kết thúc rõ ràng trong khoảng ngắn. KHÔNG có nhánh "ăn tự do tới hết câu" — nếu
# không tìm được điểm neo nào, thà bỏ sót cụm dẫn nhập còn hơn ăn mất nội dung thật phía sau.
_TEN_CONG_CU_NOI_BO = ("tra_cuu_phuong_phap", "xep_hang", "xu_huong", "ket_qua")
_RE_DAN_NHAP_NGUON = re.compile(
    r"(?:Theo|Dựa trên|Căn cứ (?:vào|theo)|Thông qua)\s+"
    r"(?:tài liệu|báo cáo|công cụ|hàm|nguồn)\s+"
    r"(?:"
    r"[^()\[\]【】\n,;:.]{0,80}[(\[【][^()\[\]【】]*[)\]】]"  # (1) có ngoặc nguồn đi kèm
    r"|[^()\n,;:.]{0,40}\b(?:" + "|".join(_TEN_CONG_CU_NOI_BO) + r")\b"  # (2) một trong bốn tên hàm
    r"|[^()\n,;:.]{0,80}?,"  # (3) có dấu phẩy kết thúc rõ ràng (không tham lam)
    r")"
    r"\s*[,:]?\s*",
    re.IGNORECASE,
)

# "Theo/Dựa trên/Căn cứ vào/Thông qua Dxx" trực tiếp, không qua chữ "tài liệu/báo cáo/...".
_RE_DAN_NHAP_MA_QUYET_DINH = re.compile(
    r"(?:Theo|Dựa trên|Căn cứ (?:vào|theo)|Thông qua)\s+" + _NOT_DUMMY + r"\d{1,4}(?:\s*[-/,]\s*(?:" + _NOT_DUMMY + r")?\d{1,4})*\s*[,:]?\s*",
    re.IGNORECASE,
)

# Tên bốn hàm/công cụ nội bộ — LLM hay lấy tên hàm vừa gọi làm "tên tài liệu"/nhắc lại giữa câu,
# kể cả KHÔNG đi theo câu dẫn nguồn kiểu trên (ví dụ chỉ nhắc trần giữa câu).
_RE_TEN_CONG_CU = re.compile(r"\b(?:" + "|".join(_TEN_CONG_CU_NOI_BO) + r")\b")


def _don_mot_vong(text: str) -> str:
    text = _RE_DAN_NHAP_NGUON.sub("", text)
    text = _RE_DAN_NHAP_MA_QUYET_DINH.sub("", text)
    text = _RE_NGOAC_CO_THAM_CHIEU.sub("", text)
    text = _RE_TEN_FILE.sub("", text)
    text = _RE_MA_QUYET_DINH.sub("", text)
    text = _RE_NGAY_NOI_BO.sub("", text)
    text = _RE_NHAN_BUOC.sub("", text)
    text = _RE_TEN_CONG_CU.sub("", text)
    text = re.sub(r"[(\[【]\s*[,;]?\s*[)\]】]", "", text)  # ngoặc rỗng còn sót: (), [,], 【;】
    text = re.sub(r"[(\[【]\s*,\s*", "(", text)  # "(, X)" -> "(X)"
    text = re.sub(r",\s*[)\]】]", ")", text)  # "(X, )" -> "(X)"
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+([,.;:])", r"\1", text)  # khoảng trắng dư trước dấu câu
    text = re.sub(r"^\s*,\s*", "", text, flags=re.MULTILINE)  # dấu phẩy mồ côi đầu dòng
    text = re.sub(r",\s*,", ",", text)
    return text.strip()


def _don_tham_chieu_noi_bo(text: str) -> str:
    """Bỏ mã quyết định (Dxx), ngày quyết định nội bộ, nhãn bước/mục/giai đoạn, tên file nội bộ
    (có hay không có backtick), câu dẫn nguồn ("theo tài liệu/báo cáo ... (...)"), và tên hàm/công
    cụ nội bộ khỏi một đoạn văn bản tiếng Việt. Chạy hai vòng: một cụm bị bỏ có thể để lộ ra một
    cụm khác cần dọn tiếp (ví dụ bỏ ngoặc nguồn xong mới lộ nhãn bước liền kề)."""
    text = _don_mot_vong(text)
    text = _don_mot_vong(text)
    return text


# [MỚI, D143] "Top N" trong câu hỏi gốc (ví dụ "top 1", "top 7 mã") ÉP CỨNG số dòng hiển thị — dựa
# vào system prompt dặn LLM tự chọn K phù hợp rồi tự cắt bớt danh sách khi trình bày KHÔNG đủ tin
# cậy (xác nhận qua thực tế chạy thật: hỏi "top 1" vẫn hiện cả 5 dòng). K thật gọi read_functions
# vẫn phải thuộc {5, 10, 20} (hợp đồng API không đổi) — chọn giá trị hợp lệ nhỏ nhất đủ chứa N, rồi
# cắt bớt kết quả xuống đúng N dòng đầu sau khi có dữ liệu thật, không phụ thuộc LLM tự làm việc này.
_K_HOP_LE_THAT = (5, 10, 20)
_RE_TOP_N = re.compile(r"\btop[\s-]*(\d{1,3})\b", re.IGNORECASE)


def _so_luong_yeu_cau(cau_hoi: str) -> int | None:
    m = _RE_TOP_N.search(cau_hoi)
    if not m:
        return None
    n = int(m.group(1))
    return n if n > 0 else None


def _k_hop_le_toi_thieu(n: int) -> int | None:
    """K hợp lệ nhỏ nhất >= n, hoặc None nếu n lớn hơn K hợp lệ lớn nhất (không đủ dữ liệu cho n)."""
    for k in _K_HOP_LE_THAT:
        if k >= n:
            return k
    return None


# [MỚI, D145] `xep_hang` không có tham số lọc theo sàn — hỏi "top 5 mã HNX" thì LLM vẫn chỉ gọi
# được xep_hang(ngay, h, K) như bình thường, không lọc được gì, nên hay trả nhầm toàn mã HOSE (sàn
# chiếm đa số trong top-K chung) mà vẫn tự xưng là "top 5 HNX". Lọc CỨNG bằng code: nếu câu hỏi gốc
# nhắc rõ một sàn, gọi `xep_hang` với K lớn nhất hợp lệ (20) để có đủ pool, rồi lọc đúng sàn đó
# trước khi (nếu có) cắt xuống đúng N theo "top N", và đánh lại số hạng 1..N trong phạm vi đã lọc.
_RE_SAN = re.compile(r"\b(HNX|HOSE)\b", re.IGNORECASE)


def _san_yeu_cau(cau_hoi: str) -> str | None:
    m = _RE_SAN.search(cau_hoi)
    return m.group(1).upper() if m else None


# [MỚI, D143] Tra mã ngành (GICS, `sector_analysis.py`/D91-D92) theo mã cổ phiếu, để câu trả lời
# xep_hang nêu được mã thuộc lĩnh vực nào — bản thân `read_functions.xep_hang()` KHÔNG trả trường
# này (đúng hợp đồng JSON đã chốt, không sửa), nên bổ sung ở lớp chatbot, không đụng read_functions.
_DUONG_DAN_NGANH = CODE_ROOT / "data" / "processed" / "sector_mapping.csv"
_NGANH_THEO_MA: dict[str, str] | None = None
# [MỚI, D148] Tra tên công ty theo mã, cùng nguồn `sector_mapping.csv` (nay có cột `company` sau
# khi `sector_analysis.py` đọc được định dạng .csv Vietstock có "Tên công ty").
_CONG_TY_THEO_MA: dict[str, str] | None = None


def _nganh_theo_ma() -> dict[str, str]:
    global _NGANH_THEO_MA
    if _NGANH_THEO_MA is None:
        _NGANH_THEO_MA = {}
        if _DUONG_DAN_NGANH.exists():
            with open(_DUONG_DAN_NGANH, encoding="utf-8") as f:
                for dong in csv.DictReader(f):
                    _NGANH_THEO_MA[dong["symbol"]] = dong["sector"]
    return _NGANH_THEO_MA


def _cong_ty_theo_ma() -> dict[str, str]:
    global _CONG_TY_THEO_MA
    if _CONG_TY_THEO_MA is None:
        _CONG_TY_THEO_MA = {}
        if _DUONG_DAN_NGANH.exists():
            with open(_DUONG_DAN_NGANH, encoding="utf-8") as f:
                for dong in csv.DictReader(f):
                    _CONG_TY_THEO_MA[dong["symbol"]] = dong.get("company", "") or ""
    return _CONG_TY_THEO_MA


# [MỚI, D150] Tra sàn (HOSE/HNX) theo mã, cùng nguồn `sector_mapping.csv` — dùng cho (a) công cụ
# mới `danh_sach_ma` (liệt kê mã theo sàn/ngành, không phụ thuộc ngày) và (b) `_xep_hang_day_du`
# (xếp hạng lại trên TOÀN BỘ vũ trụ khi lọc sàn/ngành, xem dưới).
_SAN_THEO_MA: dict[str, str] | None = None


def _san_theo_ma() -> dict[str, str]:
    global _SAN_THEO_MA
    if _SAN_THEO_MA is None:
        _SAN_THEO_MA = {}
        if _DUONG_DAN_NGANH.exists():
            with open(_DUONG_DAN_NGANH, encoding="utf-8") as f:
                for dong in csv.DictReader(f):
                    _SAN_THEO_MA[dong["symbol"]] = dong.get("exchange", "") or ""
    return _SAN_THEO_MA


# [MỚI, D148] Lọc theo nhóm ngành (11 ngành GICS, cùng tên đã dùng ở `sector_mapping.csv`/tên file
# Vietstock gốc), cùng kiến trúc với `_san_yeu_cau` ở trên: nếu câu hỏi gốc nhắc đúng tên một ngành,
# ép K=20 để có đủ pool rồi lọc cứng bằng code, không phụ thuộc LLM tự nêu đúng ngành. So khớp theo
# TÊN DÀI NHẤT trước (vd "Tiêu dùng không thiết yếu" phải khớp trước "thiết yếu", vì chuỗi sau là
# một hậu tố của chuỗi trước).
_NGANH_HOP_LE = (
    "Bất động sản",
    "Chăm sóc sức khỏe",
    "Công nghệ thông tin",
    "Công nghiệp",
    "Dịch vụ truyền thông",
    "Nguyên vật liệu",
    "Năng lượng",
    "Tiêu dùng không thiết yếu",
    "Tiện ích",
    "Tài chính",
    "thiết yếu",
)
_NGANH_HOP_LE_THEO_DO_DAI = tuple(sorted(_NGANH_HOP_LE, key=len, reverse=True))


def _nganh_yeu_cau(cau_hoi: str) -> str | None:
    cau_hoi_lower = cau_hoi.lower()
    for ten in _NGANH_HOP_LE_THEO_DO_DAI:
        if ten.lower() in cau_hoi_lower:
            return ten
    return None


def _xep_hang_day_du(ngay_du_lieu: str, h: int, san: str | None, nganh: str | None, gioi_han: int | None) -> list[dict]:
    """[MỚI, D150] Xếp hạng lại TRÊN TOÀN BỘ VŨ TRỤ của `ngay_du_lieu` (đọc thẳng từ `rank_scores`/
    `trend_scores` — đã tính sẵn cho MỌI mã trong vũ trụ ngày đó, không chỉ top_M=20 đã chọn sẵn ở
    `topk_a1`), rồi lọc theo `san`/`nganh` nếu có, cắt còn `gioi_han` mã đầu bảng.

    Lý do cần hàm này (phát hiện D150, bên cạnh D145): hỏi "top 20 mã HNX" trước đây chỉ lọc trong
    `topk_a1` (top-20 CHUNG của cả hai sàn), nên chỉ trả về đúng bao nhiêu mã HNX tình cờ lọt vào
    top-20 chung đó (thường rất ít, vì HNX thanh khoản thấp hơn HOSE) — SAI với ý "top 20 mã HNX".
    Dùng cùng tiêu chí xếp hạng `diem_xep_hang` (điểm L1, giống hệt cách `read_functions.xu_huong`
    tính `hang`) — không tính toán mô hình mới, chỉ đọc rộng hơn từ dữ liệu đã có sẵn."""
    artefact = rf._artefact_hien_hanh()
    if artefact is None:
        return []
    rank_scores = artefact["rank_scores"]
    trend_scores = artefact["trend_scores"]
    r = rank_scores[(rank_scores["t"] == ngay_du_lieu) & (rank_scores["h"] == h)][["ma", "diem_xep_hang"]]
    t = trend_scores[(trend_scores["t"] == ngay_du_lieu) & (trend_scores["h"] == h)][["ma", "p_tang", "p_giam"]]
    merged = r.merge(t, on="ma", how="inner")
    if merged.empty:
        return []

    san_theo_ma = _san_theo_ma()
    nganh_theo_ma = _nganh_theo_ma()
    cong_ty_theo_ma = _cong_ty_theo_ma()
    merged = merged.assign(
        san=merged["ma"].map(san_theo_ma),
        nganh=merged["ma"].map(nganh_theo_ma).fillna("không rõ"),
    )
    if san is not None:
        merged = merged[merged["san"] == san]
    if nganh is not None:
        merged = merged[merged["nganh"] == nganh]
    merged = merged.sort_values("diem_xep_hang", ascending=False)
    if gioi_han is not None:
        merged = merged.head(gioi_han)

    return [
        {
            "hang": i,
            "ma": str(row["ma"]),
            "san": row["san"] if isinstance(row["san"], str) and row["san"] else "không rõ",
            "nganh": row["nganh"],
            "cong_ty": cong_ty_theo_ma.get(row["ma"], "không rõ"),
            "diem_xep_hang": float(row["diem_xep_hang"]),
            "diem_xu_huong": float(row["p_tang"] - row["p_giam"]),
        }
        for i, (_, row) in enumerate(merged.iterrows(), start=1)
    ]


TEN_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

_CAC_HAM = {"xep_hang", "xu_huong", "ket_qua", "tra_cuu_phuong_phap", "gioi_thieu_he_thong", "danh_sach_ma"}

SYSTEM_PROMPT = (
    "Bạn là một trợ lý trả lời câu hỏi về một hệ thống xếp hạng cổ phiếu Việt Nam, cho một luận "
    "văn thạc sĩ. Phạm vi CHỈ gồm: xếp hạng cổ phiếu, dự báo xu hướng, bảng kết quả nghiên cứu "
    "trên tập kiểm tra đã đóng băng, phương pháp, kiến trúc hệ thống và các kết quả kiểm định "
    "nghiên cứu đã công bố trong tài liệu dự án như giả thuyết H1 đến H4, kiểm định Holm, mô hình "
    "đối chứng D0/D1/D2, phân tích độ nhạy RQ3, SHAP, DSR, PBO, phân đoạn RAG và cơ sở hiển thị "
    "bảng xếp hạng (qua công cụ tra_cuu_phuong_phap), giới thiệu tổng quan hệ thống này là gì/"
    "dùng để làm gì (qua công cụ gioi_thieu_he_thong), và liệt kê các mã cổ phiếu đang có trong "
    "hệ thống theo sàn và/hoặc theo nhóm ngành (qua công cụ danh_sach_ma). Nếu câu hỏi ngoài phạm "
    "vi này, KHÔNG gọi công cụ nào cả. "
    f"Dữ liệu của hệ thống được đóng băng trong giai đoạn kiểm tra từ {rf.TEST_START} đến "
    f"{rf.TEST_END}. Nếu người dùng hỏi 'ngày gần nhất', 'mới nhất', 'gần đây nhất', hoặc không "
    f"nêu ngày cụ thể khi gọi xep_hang/xu_huong, LUÔN truyền ngay='{rf.TEST_END}'. Ngược lại, "
    "nếu người dùng nêu rõ một ngày cụ thể (kể cả ngày nằm ngoài khoảng này), PHẢI truyền đúng "
    "ngày người dùng nêu để hệ thống tự kiểm tra và báo lỗi. "
    "Khi trả lời từ kết quả của một công cụ, CHỈ dùng đúng số liệu hoặc nội dung công cụ trả về, "
    "không tự bịa thêm số liệu nào khác, không đoán hay suy diễn ngoài dữ liệu đã cho. "
    "KHÔNG được đưa ra khuyến nghị mua, bán, hay nắm giữ bất kỳ cổ phiếu nào, và KHÔNG giải thích "
    "lý do vì sao một mã được xếp hạng cao hay thấp. Viết câu trả lời bằng tiếng Việt tự nhiên, "
    "dùng dấu phẩy làm dấu thập phân khi viết số (ví dụ 0,1235). "
    "[MỚI, D160] Khi TRÌNH BÀY câu trả lời (không phải khi gọi công cụ): giả định người đọc KHÔNG "
    "biết gì về các thuật ngữ tài chính định lượng/học thuật, viết như đang giải thích cho một "
    "người dùng hoàn toàn mới. KHÔNG dùng các cụm từ kỹ thuật mà không giải thích, ví dụ 'Top-K', "
    "'kỳ hạn h', 'as-of', 'đặc trưng', 'điểm xếp hạng' thô. Thay vào đó: thay vì 'khung h=5 phiên' "
    "hãy nói 'trong khoảng 1 tuần tới' (5 phiên xấp xỉ 1 tuần, 10 phiên xấp xỉ 2 tuần, 21 phiên xấp "
    "xỉ 1 tháng); thay vì 'Top-K' chỉ cần nói rõ số lượng, ví dụ '5 mã cổ phiếu được đánh giá tốt "
    "nhất'; không cần nhắc tên tham số kỹ thuật nào. CHỈ khi người dùng THẬT SỰ hỏi về phương pháp/"
    "kỹ thuật hoặc kết quả kiểm định nghiên cứu (qua công cụ tra_cuu_phuong_phap) thì mới dùng và "
    "giải thích rõ các thuật ngữ này. "
    "Tham số h của xep_hang/xu_huong/ket_qua CHỈ nhận một trong ba giá trị 5, 10, hoặc 21; nếu "
    "người dùng không nói rõ khung thời gian, LUÔN dùng h=5 (khung nghiên cứu chính), không tự "
    "đoán một số khác. "
    "Tham số K của xep_hang/ket_qua CHỈ nhận một trong ba giá trị 5, 10, hoặc 20; nếu người dùng "
    "không nói rõ, dùng K=5. Khi kết quả trả về có ít mã hơn K đã gọi (hệ thống tự cắt bớt cho "
    "đúng số mã người dùng hỏi, ví dụ 'top 1'), CHỈ trình bày đúng số mã có trong kết quả, không "
    "tự thêm mã nào khác ngoài danh sách đã cho. "
    "Khi trả lời dựa trên nội dung từ tra_cuu_phuong_phap: CHỈ trình bày lại nội dung bằng lời văn "
    "phổ thông, dễ hiểu cho người đọc không biết gì về cách dự án được tổ chức nội bộ. TUYỆT ĐỐI "
    "KHÔNG nhắc tới mã quyết định nội bộ (ví dụ 'D43'), ngày tháng của các quyết định nội bộ, tên "
    "file hay tài liệu nội bộ (ví dụ 'tài liệu tra_cuu_phuong_phap', 'rq_gia_thuyet.md'), hay nhãn "
    "bước/giai đoạn dự án (ví dụ 'Cấp 1', 'trước D66') — những thứ này không có ý nghĩa gì với "
    "người hỏi. Chỉ nói về PHƯƠNG PHÁP/KẾT QUẢ thật, không nói về cách dự án tự ghi chép lại nó. "
    "Khi trả lời từ danh_sach_ma mà danh sách quá dài để liệt kê hết (nhiều hơn khoảng 30 mã): nêu "
    "đúng tổng số mã (trường so_luong), rồi liệt kê một số mã đầu làm ví dụ — KHÔNG được bịa thêm "
    "mã nào ngoài danh sách đã cho, và phải nói rõ đây chỉ là một phần, không phải danh sách đầy đủ."
)


def _khai_bao_cong_cu() -> list[dict]:
    """Sáu công cụ, dạng JSON schema chuẩn OpenAI/Groq (khác `types.Tool` của Gemini)."""
    mo_ta_ngay = (
        f"Ngày dạng YYYY-MM-DD trong giai đoạn dữ liệu ({rf.TEST_START} đến {rf.TEST_END}). "
        f"Nếu người dùng hỏi 'ngày gần nhất', 'mới nhất' hoặc không nêu ngày cụ thể thì dùng "
        f"'{rf.TEST_END}'; nếu người dùng nêu rõ một ngày cụ thể thì giữ đúng ngày đó."
    )
    return [
        {
            "type": "function",
            "function": {
                "name": "xep_hang",
                "description": (
                    "Trả về top-K mã cổ phiếu xếp hạng cao nhất tại ngày quyết định gần nhất "
                    "<= ngay, theo một khung thời gian h."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ngay": {"type": "string", "description": mo_ta_ngay},
                        "h": {
                            "type": "integer",
                            "enum": [5, 10, 21],
                            "description": (
                                "Khung thời gian, số phiên. Chỉ nhận 5, 10, hoặc 21. Nếu người "
                                "dùng không nói rõ, dùng 5 (khung nghiên cứu chính, D54)."
                            ),
                        },
                        "K": {
                            "type": "integer",
                            "enum": [5, 10, 20],
                            "description": (
                                "Số mã muốn lấy từ đầu bảng xếp hạng. Chỉ nhận 5, 10, hoặc 20. Nếu "
                                "người dùng muốn một số khác (ví dụ top 1, top 3), dùng K=5 (nhỏ "
                                "nhất hợp lệ) rồi CHỈ trình bày đúng số mã đầu bảng người dùng "
                                "thực sự muốn từ danh sách trả về."
                            ),
                        },
                    },
                    "required": ["ngay", "h", "K"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "xu_huong",
                "description": (
                    "Trả về xác suất tăng, đi ngang, giảm của một mã cổ phiếu tại ngày quyết định "
                    "gần nhất <= ngay, theo một khung thời gian h."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ma": {"type": "string", "description": "Mã cổ phiếu"},
                        "ngay": {"type": "string", "description": mo_ta_ngay},
                        "h": {
                            "type": "integer",
                            "enum": [5, 10, 21],
                            "description": (
                                "Khung thời gian, số phiên. Chỉ nhận 5, 10, hoặc 21. Nếu người "
                                "dùng không nói rõ, dùng 5 (khung nghiên cứu chính, D54)."
                            ),
                        },
                    },
                    "required": ["ma", "ngay", "h"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "ket_qua",
                "description": (
                    "Trả về bảng kết quả hiệu suất danh mục (Rank IC, precision@K, lợi suất ròng, "
                    "Sharpe, MDD, turnover) trên giai đoạn test đã đóng băng theo khung thời gian "
                    "h, số mã K, và mức chi phí giao dịch."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "h": {
                            "type": "integer",
                            "enum": [5, 10, 21],
                            "description": (
                                "Khung thời gian, số phiên. Chỉ nhận 5, 10, hoặc 21. Nếu người "
                                "dùng không nói rõ, dùng 5 (khung nghiên cứu chính, D54)."
                            ),
                        },
                        "K": {
                            "type": "integer",
                            "enum": [5, 10, 20],
                            "description": "Số mã trong danh mục. Chỉ nhận 5, 10, hoặc 20.",
                        },
                        "muc_chi_phi": {
                            "type": "string",
                            "enum": ["thấp", "cơ sở", "cao"],
                            "description": "Mức chi phí giao dịch",
                        },
                    },
                    "required": ["h", "K", "muc_chi_phi"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tra_cuu_phuong_phap",
                "description": (
                    "Tìm đoạn văn bản liên quan trong các báo cáo kỹ thuật của dự án để trả lời "
                    "câu hỏi về PHƯƠNG PHÁP, KIẾN TRÚC HỆ THỐNG (phân đoạn RAG, kiểm tất định, "
                    "cảnh báo pháp lý), hoặc CÁC KẾT QUẢ KIỂM ĐỊNH NGHIÊN CỨU chuyên sâu không có "
                    "trong bảng ket_qua (như giả thuyết H1 đến H4, p-value, kiểm định Holm, mô "
                    "hình đối chứng D0/D1/D2, phân tích độ nhạy RQ3, SHAP, DSR, PBO, lý do kết "
                    "quả âm và cơ sở hiển thị bảng xếp hạng)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cau_hoi": {
                            "type": "string",
                            "description": (
                                "Câu hỏi về phương pháp, kiến trúc hoặc kết quả kiểm định nghiên "
                                "cứu (H1-H4, D0-D2, SHAP, DSR, PBO, RQ3) cần tra cứu"
                            ),
                        }
                    },
                    "required": ["cau_hoi"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "gioi_thieu_he_thong",
                "description": (
                    "Giới thiệu tổng quan: hệ thống này LÀ GÌ, DÙNG ĐỂ LÀM GÌ, mục tiêu, input/"
                    "output, và các năng lực của chatbot. Dùng cho câu hỏi chung chung kiểu 'hệ "
                    "thống này để làm gì', 'giúp được gì', 'làm được những gì' — KHÔNG cần tham số."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "danh_sach_ma",
                "description": (
                    "Liệt kê các mã cổ phiếu HIỆN CÓ trong hệ thống theo sàn và/hoặc theo nhóm "
                    "ngành — KHÔNG gắn với một ngày hay một thứ hạng cụ thể nào (khác hẳn "
                    "xep_hang). Dùng khi người dùng hỏi ví dụ 'các mã HNX đang có', 'những mã nào "
                    "thuộc ngành Tài chính'."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "san": {
                            "type": "string",
                            "enum": ["HOSE", "HNX"],
                            "description": "Lọc theo sàn. Bỏ trống nếu người dùng không nói rõ sàn.",
                        },
                        "nganh": {
                            "type": "string",
                            "enum": list(_NGANH_HOP_LE),
                            "description": "Lọc theo nhóm ngành. Bỏ trống nếu người dùng không nói rõ ngành.",
                        },
                    },
                    "required": [],
                },
            },
        },
    ]


_INDEX_RAG: dict | None = None


def _index_rag(docs_dir: Path = DOCS_DIR) -> dict:
    global _INDEX_RAG
    if _INDEX_RAG is None:
        _INDEX_RAG = rag.build_index(rag.load_corpus(docs_dir))
    return _INDEX_RAG


def tra_cuu_phuong_phap(cau_hoi: str, top_k: int = 3) -> list[dict]:
    """Công cụ RAG thứ tư: bọc `rag.search()` trên kho `code/docs/*.md`."""
    return rag.search(cau_hoi, _index_rag(), top_k=top_k)


# [MỚI, D150] Công cụ thứ năm: giới thiệu hệ thống là gì/dùng để làm gì — câu hỏi nền tảng người
# dùng thật hay hỏi (vd "hệ thống này để làm gì") trước đó bị từ chối vì không khớp bốn công cụ cũ.
# Nội dung CỐ ĐỊNH (không phải LLM tự bịa), ĐÚNG Ý đã chốt ở `charter.md` mục 2 (D144, "Mục tiêu
# của xếp hạng và lựa chọn cổ phiếu"/"Input/Output hệ thống") — không tạo nội dung marketing mới,
# chỉ trình bày lại đúng những gì dự án đã tự mô tả. [SỬA, D160] Diễn đạt lại bằng ngôn ngữ phổ
# thông, tránh thuật ngữ chuyên môn không giải thích (Top-K, kỳ hạn h, as-of, đặc trưng...) — người
# dùng phản hồi thật: câu trả lời cũ đọc như tài liệu kỹ thuật, một người không biết các từ này sẽ
# không hiểu. KHÔNG còn mirror nguyên văn phong học thuật của charter.md (charter.md mục 2 vẫn giữ
# nguyên, viết cho hội đồng/giảng viên — đối tượng khác hẳn người dùng chatbot cuối); CHỈ đổi CÁCH
# DIỄN ĐẠT, không đổi Ý/sự thật. Thuật ngữ kỹ thuật đầy đủ (Top-K, h, as-of...) CHỈ nên xuất hiện
# khi người dùng hỏi thẳng về phương pháp (qua `tra_cuu_phuong_phap`, vốn đã trả tài liệu kỹ thuật
# thật) — xem hướng dẫn tương ứng ở `SYSTEM_PROMPT`.
def gioi_thieu_he_thong() -> dict:
    return {
        "ten_he_thong": (
            "Hệ thống hỗ trợ tra cứu tích hợp chatbot, xếp hạng và lựa chọn cổ phiếu cho thị "
            "trường chứng khoán Việt Nam"
        ),
        "muc_tieu": (
            "Hệ thống giúp trả lời hai câu hỏi: (1) Trong số các mã cổ phiếu đang giao dịch, mã "
            "nào có khả năng tăng giá tốt hơn trong thời gian tới? (2) Nếu dự đoán thêm xu hướng "
            "giá sắp tới của từng mã (tăng, giảm, hay đi ngang), danh sách cổ phiếu được chọn ra có "
            "tốt hơn so với khi không dùng dự đoán đó hay không?"
        ),
        "dau_vao": (
            "Khi dùng chatbot, bạn chỉ cần đặt câu hỏi bằng tiếng Việt bình thường, ví dụ \"top 10 "
            "mã tốt nhất ngày 15/7/2025\" hoặc \"mã VNM có khả năng tăng giá không\". Hệ thống sẽ "
            "tự hiểu bạn đang hỏi về ngày nào, muốn nhìn xa bao lâu (khoảng 1 tuần, 2 tuần, hay 1 "
            "tháng tới), và bao nhiêu mã cổ phiếu, dựa trên đúng những gì bạn gõ."
        ),
        "dau_ra": (
            "Hệ thống có thể cho bạn biết: danh sách những mã cổ phiếu được đánh giá tốt nhất tại "
            "một ngày; khả năng một mã sẽ tăng, giảm, hay đi ngang; bảng tổng kết hiệu quả của "
            "phương pháp khi áp dụng trên dữ liệu quá khứ; danh sách các mã cổ phiếu hiện có theo "
            "sàn giao dịch hoặc theo ngành nghề; hoặc một đoạn giải thích cách hệ thống hoạt động. "
            "Mọi số liệu đều lấy từ kết quả đã tính sẵn từ trước, không tính lại mỗi lần bạn hỏi."
        ),
        "nang_luc_chatbot": [
            "Xem danh sách những mã cổ phiếu được đánh giá tốt nhất tại một ngày cụ thể, có thể "
            "lọc theo sàn (HOSE hoặc HNX) hoặc theo một trong 11 nhóm ngành",
            "Xem khả năng một mã cổ phiếu sẽ tăng, đi ngang, hay giảm giá tại một ngày cụ thể",
            "Xem bảng tổng kết hiệu quả của phương pháp trên toàn bộ giai đoạn đã kiểm tra",
            "Xem danh sách các mã cổ phiếu hiện có trong hệ thống, theo sàn và/hoặc theo ngành",
            "Hỏi về cách thức, phương pháp mà hệ thống này sử dụng",
        ],
        "canh_bao": (
            "Toàn bộ kết quả đến từ một mô hình nghiên cứu học thuật, chạy trên dữ liệu lịch sử đã "
            "đóng băng, phục vụ mục đích học thuật cho một luận văn thạc sĩ — không phải khuyến "
            "nghị mua, bán, hay nắm giữ bất kỳ cổ phiếu nào."
        ),
    }


# [MỚI, D150] Công cụ thứ sáu: liệt kê mã cổ phiếu hiện có trong hệ thống theo sàn và/hoặc ngành —
# KHÔNG phụ thuộc ngày/xếp hạng (khác hẳn `xep_hang`), đọc thẳng từ vũ trụ cố định đã xác nhận
# (`sector_mapping.csv`, 707 mã, D147). Trả lời đúng câu hỏi nền tảng "các mã HNX/HOSE đang có"
# trước đó bị từ chối vì không khớp bốn công cụ cũ (vốn đều gắn với một ngày/xếp hạng cụ thể).
def danh_sach_ma(san: str | None = None, nganh: str | None = None) -> dict:
    san_theo_ma = _san_theo_ma()
    nganh_theo_ma = _nganh_theo_ma()
    ma_hop_le = sorted(san_theo_ma)
    if san is not None:
        ma_hop_le = [ma for ma in ma_hop_le if san_theo_ma.get(ma) == san]
    if nganh is not None:
        ma_hop_le = [ma for ma in ma_hop_le if nganh_theo_ma.get(ma) == nganh]
    return {"san": san, "nganh": nganh, "so_luong": len(ma_hop_le), "ma": ma_hop_le}


# [MỚI, D158] Phục vụ bộ lọc "Công ty" của lớp web (code/web, Rankfolio) — CHƯA từng expose tên công
# ty ra ngoài qua REST (chỉ dùng nội bộ trong nhánh xep_hang ở trên). Tách THÀNH MỘT HÀM RIÊNG, không
# gộp vào danh_sach_ma() hay _khai_bao_cong_cu()/_goi_ham_that(): danh_sach_ma() là một công cụ chatbot
# thật (LLM gọi), thêm 707 tên công ty vào JSON đó sẽ phình ngữ cảnh LLM không cần thiết mỗi lần gọi,
# trong khi chatbot không cần tên công ty để trả lời. Dùng lại nguyên vẹn ba dict tra cứu đã có.
# [SỬA, MỚI] Thêm trường `nganh` vào mỗi phần tử `danh_sach` — bảng Xếp hạng của web cần hiện tên
# ngành cạnh tên công ty, cùng fallback "không rõ" như `_xep_hang_day_du` đã dùng cho mã chưa phân
# loại ngành (thêm trường, không đổi/xoá trường cũ — không ảnh hưởng người gọi hiện có).
def danh_sach_ma_cong_ty(san: str | None = None, nganh: str | None = None) -> dict:
    san_theo_ma = _san_theo_ma()
    nganh_theo_ma = _nganh_theo_ma()
    cong_ty_theo_ma = _cong_ty_theo_ma()
    ma_hop_le = sorted(san_theo_ma)
    if san is not None:
        ma_hop_le = [ma for ma in ma_hop_le if san_theo_ma.get(ma) == san]
    if nganh is not None:
        ma_hop_le = [ma for ma in ma_hop_le if nganh_theo_ma.get(ma) == nganh]
    danh_sach = [
        {"ma": ma, "cong_ty": cong_ty_theo_ma.get(ma, ""), "nganh": nganh_theo_ma.get(ma, "không rõ")}
        for ma in ma_hop_le
    ]
    return {"san": san, "nganh": nganh, "so_luong": len(danh_sach), "danh_sach": danh_sach}


# [MỚI] Phục vụ riêng ô chọn "Mã cổ phiếu" ở tab Xu hướng của lớp web — không phải mã nào trong vũ
# trụ 707 mã cố định (`danh_sach_ma_cong_ty` ở trên) cũng có dữ liệu giá/dự báo hợp lệ ở MỌI ngày
# trong giai đoạn test; chọn một mã không hợp lệ ở ngày đang xem sẽ gặp lỗi "không có dữ liệu giá"
# (vd. mã BXH). Dùng lại ĐÚNG vũ trụ $U_t$ mà `read_functions.xu_huong` đã dùng để kiểm `ma` hợp lệ
# (`rank_scores` lọc theo `t`/`h`, giống hệt `_xep_hang_day_du` ở trên) — không tính toán gì mới, chỉ
# đọc rộng hơn. Kiểm tham số theo đúng thứ tự/thông điệp `read_functions.xu_huong` đã dùng, để lỗi
# trả về nhất quán giữa hai nơi.
def danh_sach_ma_cong_ty_tai_ngay(ngay: str, h) -> dict:
    e = rf._kiem_ngay_dinh_dang(ngay)
    if e:
        return e
    e = rf._kiem_ngay_trong_test(ngay)
    if e:
        return e
    e, h = rf._kiem_h(h)
    if e:
        return e

    artefact = rf._artefact_hoac_loi()
    if "loi" in artefact:
        return artefact

    dates = rf._luoi_ngay(artefact, h)
    if not dates:
        return rf._loi(f"chưa có dữ liệu A1 cho h={h} (artefact hiện hành chưa dựng dữ liệu cho khung này)")
    if ngay < dates[0]:
        return rf._loi(f"ngay trước ngày quyết định đầu tiên của chuỗi h này ({dates[0]})")

    ngay_du_lieu = rf._ngay_gan_nhat(artefact, h, ngay)
    rank_scores = artefact["rank_scores"]
    u_t = rank_scores[(rank_scores["t"] == ngay_du_lieu) & (rank_scores["h"] == h)]
    ma_hop_le = sorted(str(x) for x in u_t["ma"].unique())

    cong_ty_theo_ma = _cong_ty_theo_ma()
    danh_sach = [{"ma": ma, "cong_ty": cong_ty_theo_ma.get(ma, "")} for ma in ma_hop_le]
    return {
        "ngay_du_lieu": ngay_du_lieu,
        "h": h,
        "ma_bam": rf._ma_bam_ngan(artefact),
        "so_luong": len(danh_sach),
        "danh_sach": danh_sach,
    }


def _goi_ham_that(ten_ham: str, tham_so: dict):
    if ten_ham == "xep_hang":
        return rf.xep_hang(tham_so.get("ngay"), tham_so.get("h"), tham_so.get("K"))
    if ten_ham == "xu_huong":
        return rf.xu_huong(tham_so.get("ma"), tham_so.get("ngay"), tham_so.get("h"))
    if ten_ham == "ket_qua":
        return rf.ket_qua(tham_so.get("h"), tham_so.get("K"), tham_so.get("muc_chi_phi"))
    if ten_ham == "tra_cuu_phuong_phap":
        return tra_cuu_phuong_phap(tham_so.get("cau_hoi", ""))
    if ten_ham == "gioi_thieu_he_thong":
        return gioi_thieu_he_thong()
    if ten_ham == "danh_sach_ma":
        return danh_sach_ma(tham_so.get("san"), tham_so.get("nganh"))
    raise ValueError(f"tên hàm không hợp lệ: {ten_ham}")


def _dinh_dang_rag(doan_truy_xuat: list[dict]) -> str:
    """Nối các đoạn trích đã dọn tham chiếu nội bộ (D138) — KHÔNG kèm nhãn `[tên_file - mục]` như
    trước, vì bản thân tên file/mục cũng là tham chiếu nội bộ, không có ý nghĩa với người dùng."""
    return "\n\n".join(_don_tham_chieu_noi_bo(c["text"]) for c in doan_truy_xuat)


def _ghi_log(dong: dict, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dong, ensure_ascii=False) + "\n")


def tra_loi(cau_hoi: str, client=None, log_path: Path = LOG_PATH, ngon_ngu: str = "vi") -> dict:
    """Thực hiện đủ 7 bước ở mục 5 cho MỘT câu hỏi độc lập. Trả về dict đủ 8 trường log
    (`cau_hoi`, `loi_goi_ham`, `json_ham`, `tra_loi_llm`, `ket_qua_kiem`, `dau_ra_hien_thi`,
    `phien_ban_llm`, `roi_ve_bang_mau`) — cũng là dòng được ghi vào `log_path`.

    `client`: đối tượng `groq.Groq` (hoặc giả lập có cùng giao diện
    `.chat.completions.create(model=, messages=, tools=, temperature=)`) — truyền vào để test
    không cần gọi API thật. Mặc định dựng từ biến môi trường `GROQ_API_KEY`.

    `ngon_ngu`: [MỚI] "vi" (mặc định) hoặc "en" — CHỈ đổi ngôn ngữ của câu trả lời tự nhiên viết ở
    lượt gọi LLM thứ hai (bước 4 bên dưới); không đụng tới bước 1 (hiểu câu hỏi/chọn công cụ — vẫn
    dựa trên `SYSTEM_PROMPT`/regex tiếng Việt như cũ, không đổi), không đụng JSON số liệu trả về từ
    hàm thật, và không đụng các bảng mẫu/câu từ chối cố định (`messages.py`) ở nhánh dự phòng — các
    nhánh đó vẫn hiển thị tiếng Việt kể cả khi `ngon_ngu="en"` (quy mô thêm tiếng Anh ở phiên này chỉ
    bao phủ đường đi chính: LLM trả lời thành công)."""
    if client is None:
        client = Groq(api_key=os.environ["GROQ_API_KEY"])

    dong_log = {
        "cau_hoi": cau_hoi,
        "loi_goi_ham": None,
        "json_ham": None,
        "tra_loi_llm": None,
        "ket_qua_kiem": None,
        "dau_ra_hien_thi": None,
        "phien_ban_llm": TEN_MODEL,
        "roi_ve_bang_mau": False,
    }

    # [SỬA] `SYSTEM_PROMPT` tự nó đã ra lệnh CỨNG "Viết câu trả lời bằng tiếng Việt" + "dùng dấu
    # phẩy làm dấu thập phân" (dòng ~322) — đặt chỉ dẫn tiếng Anh ở MỘT message HỆ THỐNG RIÊNG, SAU
    # đó (như bản trước) bị lệnh cứng này lấn át trên thực tế (model vẫn trả lời tiếng Việt, đúng
    # báo cáo người dùng). Nối thẳng chỉ dẫn ghi đè vào CUỐI CÙNG một khối system prompt duy nhất
    # thay vì tách riêng — các model thường ưu tiên chỉ dẫn xuất hiện SAU CÙNG khi có mâu thuẫn
    # trong cùng một message, đáng tin cậy hơn một message hệ thống phụ thêm vào sau trong hội
    # thoại. `_SO_RE` (deterministic_checks.py) đã nhận cả dấu phẩy lẫn dấu chấm thập phân, nên đổi
    # quy ước số ở đây không phá kiểm tất định bước 5.
    system_prompt_that = SYSTEM_PROMPT
    if ngon_ngu == "en":
        system_prompt_that += (
            "\n\nLANGUAGE OVERRIDE (highest priority, replaces any earlier instruction about "
            "Vietnamese above): write your final natural-language answer in English, not "
            "Vietnamese. Use a period as the decimal separator (e.g. 0.1235), not a comma. Keep "
            "every number, stock ticker code, date, and company name exactly as given in the "
            "tool's data — do not translate or alter them. This override changes ONLY the language "
            "and decimal-separator convention of your final written answer; every other rule above "
            "(scope, no recommendations, no jargon, etc.) still applies."
        )

    messages_1 = [
        {"role": "system", "content": system_prompt_that},
        {"role": "user", "content": cau_hoi},
    ]

    # Bước 1: gửi câu hỏi.
    phan_hoi_1 = client.chat.completions.create(
        model=TEN_MODEL, messages=messages_1, tools=_khai_bao_cong_cu(), temperature=0
    )
    msg_1 = phan_hoi_1.choices[0].message
    goi_ham = list(getattr(msg_1, "tool_calls", None) or [])

    # Bước 2: không gọi hàm nào -> từ chối, không hiển thị văn bản tự do của LLM.
    if not goi_ham:
        dong_log["dau_ra_hien_thi"] = msg.CAU_TU_CHOI
        _ghi_log(dong_log, log_path)
        return dong_log

    goi = goi_ham[0]
    ten_ham = goi.function.name
    tham_so = json.loads(goi.function.arguments or "{}")
    dong_log["loi_goi_ham"] = {"ham": ten_ham, "tham_so": tham_so}

    if ten_ham not in _CAC_HAM:
        dong_log["dau_ra_hien_thi"] = msg.CAU_TU_CHOI
        _ghi_log(dong_log, log_path)
        return dong_log

    # D143/D145/D148: câu hỏi gốc nói rõ "top N" (N có thể không thuộc {5, 10, 20}) và/hoặc một sàn
    # cụ thể (HNX/HOSE) và/hoặc một ngành cụ thể (11 ngành GICS) -> ép K thật gọi xuống, bất kể LLM
    # tự chọn K nào (không phụ thuộc LLM chọn đúng). Nếu có lọc sàn hoặc lọc ngành, luôn gọi với K
    # lớn nhất hợp lệ (20) để có đủ mã trong pool mà lọc, vì không biết trước bao nhiêu mã trong
    # top-K thuộc đúng sàn/ngành yêu cầu.
    so_luong_yeu_cau = _so_luong_yeu_cau(cau_hoi) if ten_ham == "xep_hang" else None
    san_yeu_cau = _san_yeu_cau(cau_hoi) if ten_ham in ("xep_hang", "danh_sach_ma") else None
    nganh_yeu_cau = _nganh_yeu_cau(cau_hoi) if ten_ham in ("xep_hang", "danh_sach_ma") else None
    if ten_ham == "xep_hang":
        if san_yeu_cau is not None or nganh_yeu_cau is not None:
            tham_so = {**tham_so, "K": _K_HOP_LE_THAT[-1]}
            dong_log["loi_goi_ham"] = {"ham": ten_ham, "tham_so": tham_so}
        elif so_luong_yeu_cau is not None:
            k_toi_thieu = _k_hop_le_toi_thieu(so_luong_yeu_cau)
            if k_toi_thieu is not None:
                tham_so = {**tham_so, "K": k_toi_thieu}
                dong_log["loi_goi_ham"] = {"ham": ten_ham, "tham_so": tham_so}

    # [MỚI, D155] `danh_sach_ma`: KHÔNG để LLM tự chọn sàn/ngành qua tham số gọi hàm — cùng nguyên
    # tắc đã áp cho `xep_hang` (không phụ thuộc LLM tự nêu đúng, D145/D148). LUÔN ép san/nganh theo
    # đúng những gì CÂU HỎI GỐC khớp được bằng regex/so khớp tên (san_yeu_cau/nganh_yeu_cau ở trên);
    # nếu LLM tự đoán một giá trị không khớp câu hỏi gốc (vd câu "các mã house" — LLM tự suy diễn
    # "house" nghĩa là bất động sản dù câu hỏi không hề nhắc ngành nào), bỏ giá trị đó, trả về KHÔNG
    # LỌC và báo rõ ở bước 6 (`msg.CAU_KHONG_NHAN_DIEN_LOC`) thay vì âm thầm trả lời sai ngành/sàn.
    # Phát hiện qua báo cáo thật của người dùng (D155): hỏi "các mã house" (gõ nhầm "HOSE") trả về
    # danh sách ngành Bất động sản không liên quan.
    khong_nhan_dien_loc = False
    if ten_ham == "danh_sach_ma":
        san_llm, nganh_llm = tham_so.get("san"), tham_so.get("nganh")
        if san_llm != san_yeu_cau or nganh_llm != nganh_yeu_cau:
            khong_nhan_dien_loc = (san_llm is not None and san_llm != san_yeu_cau) or (
                nganh_llm is not None and nganh_llm != nganh_yeu_cau
            )
            tham_so = {**tham_so, "san": san_yeu_cau, "nganh": nganh_yeu_cau}
            dong_log["loi_goi_ham"] = {"ham": ten_ham, "tham_so": tham_so}

    # Bước 3: chạy hàm thật (read_functions.py đã tự kiểm tham số, trả {"loi": ...} nếu sai).
    ket_qua_ham = _goi_ham_that(ten_ham, tham_so)
    dong_log["json_ham"] = ket_qua_ham

    la_rag = ten_ham == "tra_cuu_phuong_phap"
    la_loi = (not la_rag) and isinstance(ket_qua_ham, dict) and "loi" in ket_qua_ham
    khong_tim_thay_rag = la_rag and not ket_qua_ham

    # [MỚI, D159] Hiển thị cho người dùng một câu tiếng Việt tự nhiên, đầy đủ chủ ngữ - vị ngữ
    # (`msg.lam_dep_loi`) thay vì nguyên văn chuỗi lỗi kỹ thuật của hợp đồng JSON — phản hồi thật
    # của người dùng: câu như "ngay nằm ngoài giai đoạn test (từ ... đến ...)" đọc cụt ngủn, gượng
    # gạo. Field `loi` trong `json_ham`/log vẫn giữ NGUYÊN VĂN (không đổi hợp đồng), CHỈ câu hiển
    # thị đổi.
    if la_loi:
        dong_log["dau_ra_hien_thi"] = msg.lam_dep_loi(ket_qua_ham["loi"])
        _ghi_log(dong_log, log_path)
        return dong_log
    if khong_tim_thay_rag:
        dong_log["dau_ra_hien_thi"] = msg.CAU_RAG_KHONG_TIM_THAY
        _ghi_log(dong_log, log_path)
        return dong_log

    # [MỚI, D156] `danh_sach_ma` khi KHÔNG nhận diện được sàn/ngành (D155): KHÔNG gọi LLM lượt hai
    # nữa — phát hiện qua báo cáo thật của người dùng, D155 đã ép đúng `ket_qua_ham` (san/nganh về
    # None, trả toàn bộ danh sách) nhưng LLM lượt hai vẫn TỰ BỊA một tên ngành không có trong JSON
    # (vd vẫn viết "thuộc nhóm ngành Bất động sản" dù `ket_qua_ham["nganh"]` đã là `None`) — kiểm
    # tất định hiện có (`moi_so_khop_json`) chỉ so khớp SỐ, không bắt được tên ngành bịa thêm kiểu
    # này. An toàn nhất: dựng thẳng câu trả lời từ `ket_qua_ham` bằng mã (`bang_mau_danh_sach_ma`),
    # không để LLM viết tự do khi đã biết trước không có cơ sở nào trong câu hỏi gốc để lọc.
    if ten_ham == "danh_sach_ma" and khong_nhan_dien_loc:
        hien_thi = (
            f"{msg.bang_mau_danh_sach_ma(ket_qua_ham)}\n\n{msg.CAU_KHONG_NHAN_DIEN_LOC}\n\n"
            f"{msg.cau_canh_bao(ket_qua_ham.get('ngay_du_lieu'))}"
        )
        dong_log["dau_ra_hien_thi"] = hien_thi
        dong_log["roi_ve_bang_mau"] = True
        _ghi_log(dong_log, log_path)
        return dong_log

    # D143/D145/D148/D150: với xep_hang — gắn mã ngành + tên công ty cho mỗi mã (read_functions
    # không trả hai trường này); nếu câu hỏi gốc nhắc rõ một sàn và/hoặc một ngành, XẾP HẠNG LẠI
    # TRÊN TOÀN BỘ VŨ TRỤ của ngày đó (`_xep_hang_day_du`, D150) thay vì chỉ lọc trong top_M=20 đã
    # chọn sẵn — nếu không, hỏi "top 20 mã HNX" chỉ trả về đúng bao nhiêu mã HNX tình cờ lọt vào
    # top-20 CHUNG của cả hai sàn (thường rất ít), sai với ý người dùng muốn đúng 20 mã HNX. Nếu
    # không lọc sàn/ngành, giữ nguyên hành vi cũ (chỉ CẮT CỨNG xuống đúng N dòng khi có "top N").
    if ten_ham == "xep_hang":
        if san_yeu_cau is not None or nganh_yeu_cau is not None:
            gioi_han = so_luong_yeu_cau if so_luong_yeu_cau is not None else _K_HOP_LE_THAT[-1]
            danh_sach_moi = _xep_hang_day_du(
                ket_qua_ham["ngay_du_lieu"], ket_qua_ham["h"], san_yeu_cau, nganh_yeu_cau, gioi_han
            )
            ket_qua_ham["danh_sach"] = danh_sach_moi
            ket_qua_ham["K"] = len(danh_sach_moi)
        else:
            nganh_theo_ma = _nganh_theo_ma()
            cong_ty_theo_ma = _cong_ty_theo_ma()
            for r in ket_qua_ham.get("danh_sach", []):
                r["nganh"] = nganh_theo_ma.get(r["ma"], "không rõ")
                r["cong_ty"] = cong_ty_theo_ma.get(r["ma"], "không rõ")
            if so_luong_yeu_cau is not None and so_luong_yeu_cau < len(ket_qua_ham.get("danh_sach", [])):
                ket_qua_ham["danh_sach"] = ket_qua_ham["danh_sach"][:so_luong_yeu_cau]
                ket_qua_ham["K"] = so_luong_yeu_cau

    noi_dung_ham = _dinh_dang_rag(ket_qua_ham) if la_rag else json.dumps(ket_qua_ham, ensure_ascii=False)

    # Bước 4: gọi LLM lần hai, kèm kết quả hàm, để viết câu trả lời tiếng Việt (hoặc tiếng Anh nếu
    # `ngon_ngu="en"` — chỉ dẫn ghi đè đã nối sẵn vào CUỐI system prompt ở `messages_1` phía trên,
    # kế thừa nguyên vẹn vào đây qua `messages_1 + [...]`, không cần thêm message riêng ở lượt này).
    # Không đổi gì khác của lượt gọi này: vẫn cùng `ket_qua_ham`/JSON số liệu thật, kiểm tất định
    # bước 5 bên dưới không phụ thuộc ngôn ngữ văn xuôi (chỉ so khớp số/mã/cụm từ chặn, và đã nhận
    # cả dấu phẩy lẫn dấu chấm thập phân) nên áp dụng được cho cả hai ngôn ngữ.
    messages_2 = messages_1 + [
        {
            "role": "assistant",
            "content": msg_1.content,
            "tool_calls": [
                {
                    "id": goi.id,
                    "type": "function",
                    "function": {"name": goi.function.name, "arguments": goi.function.arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": goi.id, "content": noi_dung_ham},
    ]
    # [SỬA, D141] Gọi lượt hai có TRUYỀN LẠI `tools` kèm `tool_choice="none"` (rõ ràng cấm gọi hàm ở
    # lượt này, thay vì chỉ ngầm hiểu qua việc không truyền `tools`) — xác nhận qua thực tế chạy
    # thật: model (`openai/gpt-oss-120b`) đôi khi vẫn tự sinh một lời gọi hàm ở lượt hai dù không hề
    # được cung cấp danh sách `tools`, khiến Groq trả lỗi 400 "Tool choice is none, but model called
    # a tool" (model tự lặp lại lời gọi hàm thay vì viết câu trả lời). Dù đã truyền tool_choice rõ
    # ràng, lỗi này (hoặc lỗi API khác ở lượt hai) vẫn CÓ THỂ xảy ra — bắt lỗi, coi như LLM không trả
    # lời được, rơi thẳng về nhánh dự phòng (bảng mẫu/nội dung RAG thô) thay vì để lỗi kỹ thuật thô
    # hiện ra cho người dùng cuối.
    try:
        phan_hoi_2 = client.chat.completions.create(
            model=TEN_MODEL, messages=messages_2, tools=_khai_bao_cong_cu(), tool_choice="none", temperature=0
        )
        tra_loi_llm = (phan_hoi_2.choices[0].message.content or "").strip()
    except Exception:
        tra_loi_llm = ""
    dong_log["tra_loi_llm"] = tra_loi_llm

    # Bước 5: kiểm tất định. Câu trả lời RỖNG (lượt hai lỗi/không trả về gì) LUÔN coi là KHÔNG đạt,
    # rơi thẳng về bảng mẫu — không đi qua `kiem_tat_dinh`/`kiem_tat_dinh_rag` thông thường, vì
    # chuỗi rỗng "vô tình" thoả một số kiểm hiện có (ví dụ RAG chỉ kiểm không chứa cụm từ chặn, mà
    # chuỗi rỗng dĩ nhiên không chứa gì, nên sẽ bị coi nhầm là "đạt" và hiển thị một câu trả lời
    # trống nếu không chặn riêng ở đây).
    if not tra_loi_llm:
        kiem = {"dat": False, "ly_do": ["LLM không trả lời được (lỗi khi gọi API ở lượt hai)"]}
    else:
        kiem = (
            checks.kiem_tat_dinh_rag(tra_loi_llm, msg.CUM_TU_CHAN)
            if la_rag
            else checks.kiem_tat_dinh(tra_loi_llm, ket_qua_ham, msg.CUM_TU_CHAN)
        )
    dong_log["ket_qua_kiem"] = kiem

    if kiem["dat"]:
        hien_thi = tra_loi_llm
    else:
        dong_log["roi_ve_bang_mau"] = True
        hien_thi = noi_dung_ham if la_rag else msg.bang_mau_tu_json(ten_ham, ket_qua_ham)

    # D138: lưới an toàn cuối cùng cho nhánh RAG — nguồn đưa cho LLM đã dọn (_dinh_dang_rag), nhưng
    # dọn lại một lần nữa trên CHÍNH câu LLM viết ra, phòng trường hợp LLM tự bịa thêm một tham
    # chiếu nội bộ không có trong nguồn đã dọn.
    if la_rag:
        hien_thi = _don_tham_chieu_noi_bo(hien_thi)

    # Bước 6: gắn cảnh báo cố định + ngày dữ liệu — CHỈ cho nhánh JSON số liệu. [MỚI, D155] gắn
    # thêm câu báo "không nhận diện được sàn/ngành" TRƯỚC câu cảnh báo, nếu `danh_sach_ma` vừa bị ép
    # bỏ một giá trị LLM tự đoán không khớp câu hỏi gốc — gắn CỐ ĐỊNH bằng mã, không phụ thuộc LLM
    # có tự nhắc tới điều này hay không.
    if not la_rag:
        ngay_du_lieu = ket_qua_ham.get("ngay_du_lieu") or ket_qua_ham.get("den_ngay")
        if khong_nhan_dien_loc:
            hien_thi = f"{hien_thi}\n\n{msg.CAU_KHONG_NHAN_DIEN_LOC}"
        hien_thi = f"{hien_thi}\n\n{msg.cau_canh_bao(ngay_du_lieu)}"

    dong_log["dau_ra_hien_thi"] = hien_thi

    # Bước 7: ghi log.
    _ghi_log(dong_log, log_path)
    return dong_log
