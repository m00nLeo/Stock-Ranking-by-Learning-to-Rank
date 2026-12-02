"""FastAPI bọc ba hàm đọc (`read_functions.xep_hang`/`xu_huong`/`ket_qua`) + chatbot
(`chatbot.tra_loi`) — lớp trình bày web bổ sung (`ke_hoach_trien_khai_web_demo.md`), KHÔNG viết lại
thuật toán, không đụng `artifact_loader.py` nặng lúc phục vụ (artefact nạp từ CSV đã xuất sẵn qua
`artefact_io.nap_artefact_tu_export`).

Quy ước lỗi tham số: giữ ĐÚNG hợp đồng gốc ở `dac_ta_he_thong_minh_hoa.md` mục 7 — "tham số sai thì
trả `{"loi": "<mô tả>"}`, KHÔNG có mã lỗi số". Mọi endpoint hàm đọc vì vậy luôn trả HTTP 200, thân
JSON là chính JSON `read_functions` trả về (thành công hoặc `{"loi": ...}`); tham số truyền vào giữ
nguyên dạng chuỗi (không ép kiểu ở tầng FastAPI) để `read_functions` tự kiểm/ép kiểu như đã kiểm thử,
không bị FastAPI chặn trước bằng lỗi 422 của riêng nó.

Chạy cục bộ: `uvicorn vnrank.api.app:app --reload` (từ thư mục `code/`, cần
`python scripts/xuat_artefact_phuc_vu.py` chạy trước một lần, hoặc đặt `VNRANK_DU_LIEU_MAU=1` để
dùng dữ liệu mẫu giả khi artefact thật chưa xuất — tiện cho dựng khung giao diện/kiểm thử).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from vnrank.api.artefact_io import EXPORT_DIR, nap_artefact_tu_export
from vnrank.system import chatbot as cb
from vnrank.system import messages as msg
from vnrank.system import read_functions as rf

CAU_THIEU_API_KEY = (
    "Chưa đặt biến môi trường GROQ_API_KEY (lấy miễn phí tại https://console.groq.com) — "
    "đặt biến này rồi khởi động lại dịch vụ để dùng chatbot."
)

# Cho test/API nội bộ ghi đè client Groq (giả lập, không gọi API thật) và đường dẫn log — xem
# `tests/test_api.py` (cùng cách `test_chatbot.py` dùng `_FakeClient`, không phải thuộc tính riêng
# của FastAPI).
_CHATBOT_CLIENT_OVERRIDE = None
_CHATBOT_LOG_PATH = cb.LOG_PATH


def set_chatbot_client_for_tests(client) -> None:
    global _CHATBOT_CLIENT_OVERRIDE
    _CHATBOT_CLIENT_OVERRIDE = client


def set_chatbot_log_path_for_tests(path: Path) -> None:
    global _CHATBOT_LOG_PATH
    _CHATBOT_LOG_PATH = path


def _nap_artefact_khi_khoi_dong() -> str:
    """Nạp artefact lúc khởi động service. Mặc định artefact THẬT đã xuất (`EXPORT_DIR`); đặt
    `VNRANK_DU_LIEU_MAU=1` để dùng dữ liệu mẫu giả (`nap_du_lieu_mau`, như demo Gradio S2) khi
    artefact thật chưa xuất hoặc chỉ muốn xem khung giao diện. Trả về một dòng mô tả nguồn dữ liệu
    đang dùng, hiển thị ở `/meta`."""
    if os.environ.get("VNRANK_DU_LIEU_MAU"):
        rf.nap_du_lieu_mau()
        return "Dữ liệu mẫu (mock) — số liệu chỉ để minh họa giao diện, không phải kết quả thực tế."
    artefact = nap_artefact_tu_export(EXPORT_DIR)
    rf.nap_artefact(artefact)
    return (
        "Dữ liệu THẬT từ mô hình đã huấn luyện và đóng băng (benchmark 4.1-4.13) — "
        'xem mục "Độ tin cậy H1-H4" trước khi đọc số liệu, không phải mô hình đã được '
        "chứng minh có lợi thế dự báo."
    )


_nguon_du_lieu = ""


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _nguon_du_lieu
    _nguon_du_lieu = _nap_artefact_khi_khoi_dong()
    yield


app = FastAPI(title="VN Rank — API hệ thống minh họa", lifespan=_lifespan)

_allowed_origins = os.environ.get("VNRANK_ALLOWED_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _allowed_origins.split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/meta")
def meta() -> dict:
    """Thông tin phiên bản artefact + câu cảnh báo pháp lý cố định (mục 5), hiển thị ở mọi trang."""
    artefact = rf._artefact_hien_hanh()
    if artefact is None:
        return {"loi": "chưa nạp artefact"}
    return {
        "phien_ban": artefact["phien_ban"],
        "ma_bam": artefact["ma_bam"][:8],
        "tu_ngay": str(artefact["tu_ngay"]),
        "den_ngay": str(artefact["den_ngay"]),
        "nguon_du_lieu": _nguon_du_lieu,
        "canh_bao": msg.cau_canh_bao(str(artefact["den_ngay"])),
    }


@app.get("/xep_hang")
def xep_hang(ngay: str = Query(...), h: str = Query(...), K: str = Query(...)) -> dict:
    return rf.xep_hang(ngay, h, K)


@app.get("/xu_huong")
def xu_huong(ma: str = Query(...), ngay: str = Query(...), h: str = Query(...)) -> dict:
    return rf.xu_huong(ma, ngay, h)


@app.get("/ket_qua")
def ket_qua(h: str = Query(...), K: str = Query(...), muc_chi_phi: str = Query(...)) -> dict:
    return rf.ket_qua(h, K, muc_chi_phi)


@app.get("/danh_sach_ma")
def danh_sach_ma(san: Optional[str] = Query(None), nganh: Optional[str] = Query(None)) -> dict:
    """Không thuộc ba hàm đọc gốc — bọc lại công cụ thứ sáu của chatbot (`chatbot.danh_sach_ma`),
    để giao diện web lọc trực tiếp (không qua chatbot) theo sàn/ngành cho bộ lọc dashboard."""
    return cb.danh_sach_ma(san, nganh)


@app.get("/danh_sach_ma_cong_ty")
def danh_sach_ma_cong_ty(san: Optional[str] = Query(None), nganh: Optional[str] = Query(None)) -> dict:
    """[MỚI, D158] Phục vụ riêng bộ lọc "Công ty" của lớp web (Rankfolio) — trả cặp (mã, tên công
    ty), KHÔNG đưa vào danh sách công cụ chatbot (`_khai_bao_cong_cu`/`_goi_ham_that`), tránh phình
    ngữ cảnh LLM với 707 tên công ty mỗi lần gọi."""
    return cb.danh_sach_ma_cong_ty(san, nganh)


@app.get("/danh_sach_ma_cong_ty_tai_ngay")
def danh_sach_ma_cong_ty_tai_ngay(ngay: str = Query(...), h: str = Query(...)) -> dict:
    """[MỚI] Danh sách (mã, tên công ty) có dữ liệu quyết định hợp lệ tại ngày quyết định gần nhất
    ≤ `ngay` (vũ trụ $U_t$ của khung `h`) — lọc ô chọn "Mã cổ phiếu" ở tab Xu hướng theo đúng ngày
    đang xem, tránh chọn phải mã không có dữ liệu giá/dự báo ở ngày đó (vd. mã BXH)."""
    return cb.danh_sach_ma_cong_ty_tai_ngay(ngay, h)


@app.get("/ngay_hop_le")
def ngay_hop_le(h: str = Query(...)) -> dict:
    """Danh sách ngày quyết định HỢP LỆ của artefact đang nạp cho một khung `h` — dùng để khóa lịch
    chọn ngày trên frontend (chỉ cho bấm được ngày có dữ liệu), cùng vai trò `_ngay_hop_le` ở
    `demo_gradio.py`, không phải một hàm đọc mới trong hợp đồng JSON gốc."""
    e, h_int = rf._kiem_h(h)
    if e:
        return e
    artefact = rf._artefact_hoac_loi()
    if "loi" in artefact:
        return artefact
    return {"h": h_int, "ngay": rf._luoi_ngay(artefact, h_int)}


@app.get("/gia")
def gia(ma: str = Query(...)) -> dict:
    """Giá OHLCV (mở/cao/thấp/đóng/khối lượng) của một mã trong toàn bộ giai đoạn test — dữ liệu
    cho biểu đồ nến + khối lượng (yêu cầu thiết kế mới, không thuộc hợp đồng JSON gốc). Nguồn: bảng
    `prices_test` do `xuat_artefact_phuc_vu.py` xuất thêm (xem `artefact_io.py`). [SỬA, D159] Thêm
    open/high/low/volume (trước chỉ có close) để vẽ được nến thay vì chỉ đường giá đóng cửa."""
    artefact = rf._artefact_hoac_loi()
    if "loi" in artefact:
        return artefact
    prices = artefact.get("prices_test")
    if prices is None:
        return {"loi": "artefact hiện hành chưa có bảng giá (chạy lại xuat_artefact_phuc_vu.py)"}
    sub = prices[prices["ma"] == ma].sort_values("t")
    if sub.empty:
        return {"loi": f"không có dữ liệu giá cho mã {ma} trong giai đoạn test"}
    co_ohlcv = {"open", "high", "low", "volume"}.issubset(sub.columns)
    return {
        "ma": ma,
        "gia": [
            {
                "t": str(r["t"]),
                "close": float(r["close"]),
                **(
                    {
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "volume": float(r["volume"]),
                    }
                    if co_ohlcv
                    else {}
                ),
            }
            for _, r in sub.iterrows()
        ],
    }


class CauHoiChatbot(BaseModel):
    cau_hoi: str
    # [MỚI] "vi" (mặc định) hoặc "en" — chỉ đổi ngôn ngữ câu trả lời tự nhiên của LLM, xem
    # `chatbot.tra_loi` cho phạm vi chính xác (không đụng JSON số liệu/bảng mẫu dự phòng).
    ngon_ngu: str = "vi"


@app.post("/chatbot")
def chatbot(body: CauHoiChatbot) -> dict:
    """Mỗi câu hỏi độc lập (KHÔNG truyền ngữ cảnh hội thoại cũ vào lời gọi LLM — xem
    `dac_ta_he_thong_minh_hoa.md` mục 9: cấm hội thoại nhiều lượt có bộ nhớ). Tab chatbot trên giao
    diện tự lưu/hiển thị lịch sử các lượt hỏi-đáp ở phía trình bày, không liên quan gì tới việc này."""
    cau_hoi = body.cau_hoi.strip()
    ngon_ngu = body.ngon_ngu if body.ngon_ngu in ("vi", "en") else "vi"
    if not cau_hoi:
        return {
            "tra_loi": "Nhập một câu hỏi trước khi gửi." if ngon_ngu == "vi" else "Enter a question before sending.",
            "roi_ve_bang_mau": False,
        }
    if _CHATBOT_CLIENT_OVERRIDE is None and not os.environ.get("GROQ_API_KEY"):
        return {"tra_loi": CAU_THIEU_API_KEY, "roi_ve_bang_mau": False}
    try:
        ket_qua_tra_loi = cb.tra_loi(cau_hoi, client=_CHATBOT_CLIENT_OVERRIDE, log_path=_CHATBOT_LOG_PATH, ngon_ngu=ngon_ngu)
    except Exception as e:  # lỗi API thật (vd 503 quá tải) hoặc lỗi code — hiển thị rõ, không giấu
        return {"tra_loi": f"Lỗi khi gọi chatbot: {type(e).__name__}: {e}", "roi_ve_bang_mau": False}
    return {
        "tra_loi": ket_qua_tra_loi["dau_ra_hien_thi"],
        "roi_ve_bang_mau": ket_qua_tra_loi["roi_ve_bang_mau"],
    }
