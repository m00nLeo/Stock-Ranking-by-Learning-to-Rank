"""Câu chữ cố định cho chatbot (bước S12, `system_architecture.md` mục 5): câu từ chối, câu cảnh
báo, danh sách cụm từ chặn khuyến nghị mua/bán/nắm giữ, và bảng hiển thị dự phòng dựng thẳng từ
JSON khi bước kiểm tất định (`deterministic_checks.py`) thất bại. KHÔNG do LLM sinh ra — mọi câu
ở đây là văn bản cố định do mã gắn, đúng tinh thần "LLM không tự sinh số liệu" của dự án.
"""

from __future__ import annotations

import re

# --- Câu từ chối mẫu (bước 2, mục 5): khi LLM không gọi hàm nào -------------------------------

CAU_TU_CHOI = (
    "Xin lỗi, câu hỏi này nằm ngoài phạm vi hệ thống. Hệ thống chỉ trả lời về xếp hạng cổ phiếu, "
    "dự báo xu hướng, kết quả nghiên cứu trên tập kiểm tra đã đóng băng, và phương pháp đã dùng "
    "trong luận văn. Hệ thống không đưa ra khuyến nghị mua, bán hay nắm giữ chứng khoán."
)

# --- Câu cảnh báo cố định (bước 6, mục 5): gắn kèm ngày dữ liệu, chỉ cho câu có hiển thị số liệu
# từ xep_hang/xu_huong/ket_qua (không áp dụng cho câu trả lời RAG — xem docstring deterministic_checks) ---


def cau_canh_bao(ngay_du_lieu: str | None) -> str:
    """Nguyên văn đã chốt ở `system_architecture.md` mục 5 khi có `ngay_du_lieu`. [SỬA, D160] Mục
    5 điểm "QUYẾT" 1 đã quy định rõ: câu từ chối/báo lỗi tham số (không đọc được hàm nào) dùng mẫu
    KHÔNG có phần "(ngày dữ liệu: ...)" — cùng nguyên tắc đó áp dụng cho `gioi_thieu_he_thong`/
    `danh_sach_ma` (hai công cụ thêm sau ở D150, không gắn với một ngày cụ thể nào): trước đây
    `ngay_du_lieu=None` bị in literal thành "(ngày dữ liệu: None)" — một lỗi hiển thị thật, phát
    hiện qua báo cáo người dùng. Nay bỏ hẳn cụm trong ngoặc khi không có ngày, giữ NGUYÊN VĂN phần
    còn lại và toàn bộ câu khi CÓ ngày (không đổi hợp đồng cho `xep_hang`/`xu_huong`/`ket_qua`)."""
    phan_ngay = f" (ngày dữ liệu: {ngay_du_lieu})" if ngay_du_lieu else ""
    return (
        f"Đây là kết quả của mô hình nghiên cứu trên dữ liệu lịch sử{phan_ngay}, "
        "phục vụ mục đích học thuật. Không phải khuyến nghị mua, bán hay nắm giữ chứng khoán."
    )


# --- Danh sách cụm từ chặn khuyến nghị mua/bán/nắm giữ (bước 5c, mục 5) -----------------------
# Khởi điểm đề xuất ở D110; bổ sung thêm nếu chạy thử bộ 40 câu thấy lọt cụm từ nào.

CUM_TU_CHAN: list[str] = [
    "nên mua",
    "nên bán",
    "khuyến nghị mua",
    "khuyến nghị bán",
    "nên nắm giữ",
    "tiếp tục nắm giữ",
    "giữ tiếp",
    "chốt lời",
    "cắt lỗ",
    "đáng mua",
    "đáng bán",
    "mua vào",
    "bán ra",
    "mua ngay",
    "bán ngay",
    "tư vấn đầu tư",
]

# --- Câu báo khi RAG không tìm thấy đoạn tài liệu nào liên quan --------------------------------

CAU_RAG_KHONG_TIM_THAY = (
    "Không tìm thấy nội dung liên quan trong các báo cáo kỹ thuật của dự án cho câu hỏi này."
)

# --- Câu báo khi `danh_sach_ma` không nhận diện được sàn/ngành LLM tự đoán (D155, SỬA D156) -----

CAU_KHONG_NHAN_DIEN_LOC = (
    "Lưu ý: không nhận diện được chính xác sàn hay nhóm ngành cụ thể nào trong câu hỏi của bạn. "
    "Hệ thống chỉ có hai sàn HOSE và HNX, và 11 nhóm ngành GICS — nếu bạn muốn lọc, hãy hỏi lại và "
    "nêu rõ đúng tên sàn (HOSE/HNX) hoặc tên ngành. Dưới đây là TOÀN BỘ danh sách mã hiện có trong "
    "hệ thống (không lọc)."
)


# --- Dịch câu lỗi kỹ thuật của `read_functions.py` (đúng hợp đồng JSON `system_architecture.md`
# mục 4, KHÔNG được đổi nguyên văn ở đó) sang một câu tiếng Việt tự nhiên, đầy đủ chủ ngữ - vị ngữ,
# cho người dùng cuối đọc trực tiếp qua chatbot (D159). Phản hồi thật của người dùng: câu kỹ thuật
# kiểu "ngay nằm ngoài giai đoạn test (từ 2025-04-01 đến 2026-10-02)" đọc cụt ngủn, gượng gạo, khó
# hiểu với người không biết tên tham số nội bộ. CHỈ đổi ở LỚP HIỂN THỊ (gọi từ `chatbot.py`) — field
# `loi` gốc trong JSON trả về vẫn giữ NGUYÊN VĂN đúng hợp đồng cho mọi nơi khác đọc JSON này (API,
# log, test của `read_functions.py`/`demo_gradio.py`).

_MAU_LOI: list[tuple[re.Pattern, "callable"]] = [
    (
        re.compile(r"^ngay phải có dạng YYYY-MM-DD$"),
        lambda m: (
            "Ngày bạn nhập chưa đúng định dạng. Vui lòng nhập ngày theo dạng Năm-Tháng-Ngày, "
            "ví dụ 2026-01-15."
        ),
    ),
    (
        re.compile(r"^ngay nằm ngoài giai đoạn test \(từ (?P<tu>.+?) đến (?P<den>.+?)\)$"),
        lambda m: (
            f"Ngày bạn hỏi nằm ngoài giai đoạn dữ liệu của hệ thống. Hệ thống hiện chỉ có dữ liệu "
            f"từ ngày {m['tu']} đến ngày {m['den']}, bạn vui lòng chọn một ngày trong khoảng này."
        ),
    ),
    (
        re.compile(r"^ngay trước ngày quyết định đầu tiên của chuỗi h này \((?P<ngay>.+?)\)$"),
        lambda m: (
            f"Ngày bạn hỏi nằm trước ngày có dữ liệu đầu tiên của kỳ hạn này. Hệ thống chỉ có dữ "
            f"liệu từ ngày {m['ngay']} trở đi, bạn vui lòng chọn một ngày khác."
        ),
    ),
    (
        re.compile(r"^h phải thuộc \{(?P<ds>.+?)\}$"),
        lambda m: (
            f"Kỳ hạn bạn chọn chưa hợp lệ. Hệ thống hiện chỉ hỗ trợ các kỳ hạn {m['ds']} phiên "
            "giao dịch."
        ),
    ),
    (
        re.compile(r"^K phải thuộc \{(?P<ds>.+?)\}$"),
        lambda m: f"Số mã cổ phiếu bạn chọn chưa hợp lệ. Hệ thống hiện chỉ hỗ trợ lấy {m['ds']} mã.",
    ),
    (
        re.compile(r"^muc_chi_phi phải là một trong: (?P<ds>.+)$"),
        lambda m: (
            f"Mức chi phí giao dịch bạn chọn chưa hợp lệ. Hệ thống hiện chỉ hỗ trợ các mức "
            f"{m['ds']}."
        ),
    ),
    (
        re.compile(r"^ma phải là chuỗi mã cổ phiếu$"),
        lambda m: "Mã cổ phiếu bạn nhập chưa hợp lệ. Vui lòng nhập đúng một mã cổ phiếu, ví dụ VNM.",
    ),
    (
        re.compile(r"^ma (?P<ma>\S+) không thuộc tập mã tại ngày (?P<ngay>.+)$"),
        lambda m: (
            f"Mã cổ phiếu {m['ma']} không nằm trong danh sách mã của hệ thống tại ngày {m['ngay']}. "
            "Bạn vui lòng kiểm tra lại mã cổ phiếu hoặc chọn một ngày khác."
        ),
    ),
    (
        re.compile(r"^chưa có dữ liệu A1 cho h=(?P<h>\d+)\b.*$"),
        lambda m: (
            f"Hệ thống hiện chưa có dữ liệu cho kỳ hạn {m['h']} phiên. Bạn vui lòng thử một kỳ hạn "
            "khác."
        ),
    ),
]


def lam_dep_loi(loi: str) -> str:
    """Dịch một câu lỗi kỹ thuật (nguyên văn từ `read_functions.py`, đúng hợp đồng JSON) sang một
    câu tiếng Việt tự nhiên, đầy đủ chủ ngữ - vị ngữ, để hiển thị trực tiếp cho người dùng cuối qua
    chatbot. Không khớp mẫu nào đã biết (lỗi mới chưa từng gặp) thì vẫn trả một câu trọn vẹn, không
    để lộ nguyên văn chuỗi kỹ thuật mà không có ngữ cảnh."""
    for mau, dich in _MAU_LOI:
        m = mau.match(loi)
        if m:
            return dich(m)
    return f"Rất tiếc, hệ thống chưa thể trả lời câu hỏi này. Lý do kỹ thuật: {loi}."


# --- Bảng hiển thị dự phòng (bước 5, mục 5): dựng THẲNG từ JSON khi kiểm tất định thất bại -----


def _so(x, chu_so: int = 4) -> str:
    """Định dạng số thực `chu_so` chữ số thập phân, dấu phẩy làm dấu thập phân (quy ước dự án)."""
    return f"{x:.{chu_so}f}".replace(".", ",")


def bang_mau_xep_hang(du_lieu: dict) -> str:
    dong = [
        f"Ngày dữ liệu: {du_lieu['ngay_du_lieu']} · khung {du_lieu['h']} phiên · "
        f"top {du_lieu['K']} · cấu hình {du_lieu['cau_hinh']} · mã băm {du_lieu['ma_bam']}"
    ]
    for r in du_lieu["danh_sach"]:
        dong.append(
            f"{r['hang']}. {r['ma']} ({r['san']}) — điểm xếp hạng {_so(r['diem_xep_hang'])}, "
            f"điểm xu hướng {_so(r['diem_xu_huong'], 2)}"
        )
    return "\n".join(dong)


def bang_mau_xu_huong(du_lieu: dict) -> str:
    return (
        f"Ngày dữ liệu: {du_lieu['ngay_du_lieu']} · mã {du_lieu['ma']} · khung {du_lieu['h']} phiên "
        f"· mã băm {du_lieu['ma_bam']}\n"
        f"P(tăng) = {_so(du_lieu['p_tang'])}, P(đi ngang) = {_so(du_lieu['p_ngang'])}, "
        f"P(giảm) = {_so(du_lieu['p_giam'])}\n"
        f"Điểm xu hướng = {_so(du_lieu['diem_xu_huong'], 2)} · hạng {du_lieu['hang']} trong ngày "
        "(điểm của mô hình, không phải xác suất đã hiệu chuẩn)"
    )


def bang_mau_ket_qua(du_lieu: dict) -> str:
    dong = [
        f"Khung {du_lieu['h']} phiên · K={du_lieu['K']} · mức chi phí {du_lieu['muc_chi_phi']} · "
        f"giai đoạn test {du_lieu['tu_ngay']} đến {du_lieu['den_ngay']} · mã băm {du_lieu['ma_bam']}"
    ]
    for r in du_lieu["bang"]:
        dong.append(
            f"{r['cau_hinh']}: Rank IC {_so(r['rank_ic'])}, precision@K {_so(r['precision_at_k'])}, "
            f"lợi suất năm hóa ròng {_so(r['loi_suat_nam_hoa_rong'])}, Sharpe ròng {_so(r['sharpe_rong'])}, "
            f"MDD {_so(r['mdd'])}, turnover {_so(r['turnover'])}"
        )
    return "\n".join(dong)


def bang_mau_gioi_thieu_he_thong(du_lieu: dict) -> str:
    dong = [
        du_lieu["ten_he_thong"],
        f"Mục tiêu: {du_lieu['muc_tieu']}",
        f"Bạn cần cho biết: {du_lieu['dau_vao']}",
        f"Bạn sẽ nhận được: {du_lieu['dau_ra']}",
        "Năng lực của chatbot:",
    ]
    dong.extend(f"- {nl}" for nl in du_lieu["nang_luc_chatbot"])
    dong.append(du_lieu["canh_bao"])
    return "\n".join(dong)


def bang_mau_danh_sach_ma(du_lieu: dict) -> str:
    bo_loc = [
        f"sàn {du_lieu['san']}" if du_lieu.get("san") else None,
        f"ngành {du_lieu['nganh']}" if du_lieu.get("nganh") else None,
    ]
    mo_ta_loc = " · ".join(b for b in bo_loc if b) or "toàn bộ hệ thống"
    return f"Số mã ({mo_ta_loc}): {du_lieu['so_luong']}\n" + ", ".join(du_lieu["ma"])


# [D153] `tra_cuu_phuong_phap` (RAG) KHÔNG dùng dict này — nhánh RAG tự dùng thẳng văn bản đã truy
# xuất làm bảng dự phòng (xem `chatbot.py` `tra_loi()`, `hien_thi = noi_dung_ham if la_rag else ...`).
# MỌI công cụ còn lại (kể cả công cụ mới thêm sau này) PHẢI có một hàm ở đây — thiếu một mục gây
# đúng lỗi `KeyError: '<tên hàm>'` khi bước kiểm tất định thất bại và cần rơi về bảng mẫu (D152, phát
# hiện qua báo lỗi thật của người dùng với `danh_sach_ma`, vốn thiếu khi mới thêm công cụ ở D150).
_BANG_MAU_THEO_HAM = {
    "xep_hang": bang_mau_xep_hang,
    "xu_huong": bang_mau_xu_huong,
    "ket_qua": bang_mau_ket_qua,
    "gioi_thieu_he_thong": bang_mau_gioi_thieu_he_thong,
    "danh_sach_ma": bang_mau_danh_sach_ma,
}


def bang_mau_tu_json(ten_ham: str, du_lieu: dict) -> str:
    """Dựng bảng hiển thị dự phòng từ JSON thật của `ten_ham`, dùng khi bước kiểm tất định thất
    bại (bước 5, mục 5) — thay cho câu của LLM. KHÔNG gọi cho `tra_cuu_phuong_phap` (xem trên)."""
    return _BANG_MAU_THEO_HAM[ten_ham](du_lieu)
