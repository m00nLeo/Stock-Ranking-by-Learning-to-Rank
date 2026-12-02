"""Giao diện Gradio cho hệ thống minh họa S2 (ba hàm đọc `read_functions.py`).

Giao diện chỉ **hiển thị** dữ liệu từ artefact đã đóng băng thông qua ba hàm đọc
`xep_hang`, `xu_huong`, `ket_qua`; không tự tính lại gì. Mọi quy tắc hiển thị theo
`system_architecture.md` mục 4:

- `diem_xu_huong` chỉ hiển thị làm tròn 2 chữ số, kèm chú thích "điểm của mô hình,
  không phải xác suất đã hiệu chuẩn" (mục 4.3 / D60).
- Khi hàm trả `{"loi": "..."}`, giao diện hiển thị nguyên văn lỗi đó.

`build_app()` trả về một `gradio.Blocks` để notebook Colab (chạy `07_system_demo.ipynb`)
có thể `.launch()`; tách khỏi lời gọi launch để test được logic trước khi đẩy lên Colab.
"""
from __future__ import annotations

import datetime as _dt
import os
import traceback

import gradio as gr
import pandas as pd

from vnrank.system import chatbot as cb
from vnrank.system import lich_thang as lt
from vnrank.system import read_functions as rf

_DONG_CHU_THICH_XU_HUONG = "điểm của mô hình, không phải xác suất đã hiệu chuẩn"
_CAU_THIEU_API_KEY = (
    "Chưa đặt biến môi trường GROQ_API_KEY (lấy miễn phí tại https://console.groq.com) — "
    "đặt biến này rồi khởi động lại giao diện để dùng chatbot."
)

# [MỚI, D149] Tên cột cố định cho ba bảng — dùng CHUNG cho cả bảng thật lẫn bảng rỗng khi có lỗi,
# để tránh bảng rỗng hiện cột "undefined" (gr.Dataframe suy ra tên cột từ DataFrame khi nó có cột,
# nhưng một DataFrame rỗng KHÔNG cột thì hiện nhãn mặc định — đây là lỗi hiển thị đã gặp, D149).
_COT_XEP_HANG = ["hang", "ma", "san", "nganh", "cong_ty", "diem_xep_hang", "diem_xu_huong"]
_COT_XU_HUONG = ["p_tang", "p_ngang", "p_giam", "diem_xu_huong"]
_COT_KET_QUA = [
    "cau_hinh", "rank_ic", "precision_at_k", "loi_suat_nam_hoa_rong", "sharpe_rong", "mdd", "turnover",
]


def _dinh_dang_loi(kq) -> tuple[bool, str]:
    """Nếu `kq` là lỗi thì trả (True, mô tả lỗi); ngược lại (False, chuỗi rỗng)."""
    if isinstance(kq, dict) and set(kq.keys()) == {"loi"}:
        return True, kq["loi"]
    return False, ""


def _ngay_hop_le(h: int) -> list[str]:
    """[MỚI, D146] Danh sách ngày HỢP LỆ thật của artefact đang nạp, cho một kỳ hạn h — dùng làm
    lựa chọn cho ô chọn ngày (Dropdown), để người dùng KHÔNG THỂ chọn một ngày ngoài giai đoạn test
    (thay vì gõ tay rồi nhận lỗi). Cùng một lưới ngày cho cả ba h với dữ liệu thật (375 ngày giao
    dịch của giai đoạn test); dữ liệu mẫu giả có lưới thưa hơn (18 mốc đầu tháng)."""
    artefact = rf._artefact_hien_hanh()
    if artefact is None:
        return []
    return rf._luoi_ngay(artefact, h)


def _bang_xep_hang(ngay: str, h: int, K: int, nganh: str = "Tất cả") -> tuple[str, pd.DataFrame]:
    """Trả (dòng mô tả tiêu đề, bảng danh_sách) cho tab Xếp hạng. [MỚI, D148] Thêm cột `nganh`/
    `cong_ty` (dữ liệu dùng chung với chatbot, `cb._nganh_theo_ma`/`cb._cong_ty_theo_ma`, đọc từ
    `sector_mapping.csv`). [SỬA, D150] Khi lọc còn đúng một ngành (`nganh` khác "Tất cả"), xếp hạng
    LẠI TRÊN TOÀN BỘ VŨ TRỤ của ngày đó (`cb._xep_hang_day_du`) thay vì chỉ lọc trong top-K đã chọn
    sẵn — nếu không, một ngành ít đại diện trong top-K chung sẽ luôn trả về ít hơn K mã dù thực tế
    đủ mã (cùng gốc lỗi với lọc sàn ở chatbot, D150)."""
    if not ngay:
        return "Hãy chọn một ngày trên lịch.", pd.DataFrame(columns=_COT_XEP_HANG)
    kq = rf.xep_hang(ngay, h, K)
    la_loi, loi = _dinh_dang_loi(kq)
    if la_loi:
        return f"Lỗi: {loi}", pd.DataFrame(columns=_COT_XEP_HANG)
    if nganh and nganh != "Tất cả":
        danh_sach = cb._xep_hang_day_du(kq["ngay_du_lieu"], h, None, nganh, K)
    else:
        nganh_theo_ma = cb._nganh_theo_ma()
        cong_ty_theo_ma = cb._cong_ty_theo_ma()
        danh_sach = kq["danh_sach"]
        for r in danh_sach:
            r["nganh"] = nganh_theo_ma.get(r["ma"], "không rõ")
            r["cong_ty"] = cong_ty_theo_ma.get(r["ma"], "không rõ")
    header = (
        f"Ngày dữ liệu: {kq['ngay_du_lieu']} · Cấu hình: {kq['cau_hinh']} · "
        f"mã băm: {kq['ma_bam']}"
    )
    df = pd.DataFrame(danh_sach)
    if not df.empty:
        df["diem_xep_hang"] = df["diem_xep_hang"].round(4)
        df["diem_xu_huong"] = df["diem_xu_huong"].round(2)
    return header, df


def _ma_trong_vu_tru(h: int, ngay: str | None) -> list[str]:
    """[MỚI, D149] Danh sách mã cho Dropdown "Mã cổ phiếu" ở tab Xu hướng: nếu `ngay` CHƯA chọn
    (None), trả toàn bộ mã có trong vũ trụ của khung `h` (hợp mọi ngày); nếu đã chọn, trả đúng tập
    mã $U_t$ tại ngày quyết định gần nhất ≤ `ngay` — đúng tập mà `read_functions.xu_huong` sẽ kiểm,
    để người dùng không chọn nhầm một mã không tồn tại ở ngày đó."""
    artefact = rf._artefact_hien_hanh()
    if artefact is None:
        return []
    rank_scores = artefact["rank_scores"]
    sub_h = rank_scores[rank_scores["h"] == h]
    if not ngay:
        return sorted(sub_h["ma"].unique().tolist())
    dates = rf._luoi_ngay(artefact, h)
    if not dates or ngay < dates[0]:
        return sorted(sub_h["ma"].unique().tolist())
    ngay_du_lieu = rf._ngay_gan_nhat(artefact, h, ngay)
    return sorted(sub_h[sub_h["t"] == ngay_du_lieu]["ma"].unique().tolist())


def _cap_nhat_tuy_chon_ma(h: int, ngay: str | None):
    """Callback: đổi `h` hoặc `ngay` (tab Xu hướng) -> vẽ lại danh sách lựa chọn của Dropdown "Mã
    cổ phiếu", GIỮ NGUYÊN giá trị người dùng đã chọn (không tự xoá) — lỗi/gợi ý khi mã không thuộc
    ngày đã chọn xử lý ở `_bang_xu_huong` lúc bấm "Xem", không xoá âm thầm ở đây."""
    return gr.update(choices=_ma_trong_vu_tru(h, ngay))


def _ngay_gan_nhat_co_ma(h: int, ma: str, ngay_tham_chieu: str) -> str | None:
    """[MỚI, D149] Trong các ngày quyết định của khung `h`, tìm ngày CÓ mã `ma` gần `ngay_tham_chieu`
    nhất (theo số ngày lịch chênh lệch tuyệt đối) — dùng để gợi ý khi người dùng chọn một tổ hợp
    mã + ngày không khớp (mã không thuộc vũ trụ của ngày đó). Trả None nếu mã này không xuất hiện ở
    bất kỳ ngày nào của khung `h` (không phải một mã hợp lệ của hệ thống)."""
    artefact = rf._artefact_hien_hanh()
    if artefact is None:
        return None
    rank_scores = artefact["rank_scores"]
    cac_ngay_co_ma = rank_scores[(rank_scores["h"] == h) & (rank_scores["ma"] == ma)]["t"].unique()
    if len(cac_ngay_co_ma) == 0:
        return None
    d_tham_chieu = _dt.date.fromisoformat(ngay_tham_chieu)
    return min(
        (str(d) for d in cac_ngay_co_ma),
        key=lambda d: abs(_dt.date.fromisoformat(d) - d_tham_chieu),
    )


def _bang_xu_huong(ma: str, ngay: str, h: int) -> tuple[str, pd.DataFrame]:
    """Trả (dòng mô tả tiêu đề, bảng một dòng) cho tab Xu hướng. [MỚI, D149] Nếu chưa chọn mã/ngày,
    hoặc mã không thuộc vũ trụ của ngày đã chọn, trả thông báo rõ ràng kèm gợi ý ngày gần nhất có
    mã đó — thay vì chỉ hiện nguyên văn lỗi JSON và một bảng rỗng không có tên cột."""
    if not ma:
        return "Hãy chọn một mã cổ phiếu.", pd.DataFrame(columns=_COT_XU_HUONG)
    if not ngay:
        return "Hãy chọn một ngày trên lịch.", pd.DataFrame(columns=_COT_XU_HUONG)
    kq = rf.xu_huong(ma, ngay, h)
    la_loi, loi = _dinh_dang_loi(kq)
    if la_loi:
        # Chỉ gợi ý đổi ngày cho ĐÚNG loại lỗi "mã không thuộc vũ trụ ngày này" — các lỗi khác (vd
        # ngày ngoài giai đoạn test, định dạng sai) không liên quan gì tới mã, gợi ý sẽ gây hiểu lầm.
        if "không thuộc tập mã" in loi:
            goi_y = _ngay_gan_nhat_co_ma(h, ma, ngay)
            if goi_y:
                loi = f"{loi} — thử lại với ngày gần nhất có mã này: {goi_y}."
        return f"Lỗi: {loi}", pd.DataFrame(columns=_COT_XU_HUONG)
    header = (
        f"Ngày dữ liệu: {kq['ngay_du_lieu']} · Mã: {kq['ma']} · Hạng: {kq['hang']} · "
        f"mã băm: {kq['ma_bam']}"
    )
    df = pd.DataFrame(
        [
            {
                "p_tang": round(kq["p_tang"], 4),
                "p_ngang": round(kq["p_ngang"], 4),
                "p_giam": round(kq["p_giam"], 4),
                "diem_xu_huong": round(kq["diem_xu_huong"], 2),
            }
        ]
    )
    return header, df


def _bang_ket_qua(h: int, K: int, muc_chi_phi: str) -> tuple[str, pd.DataFrame]:
    """Trả (dòng mô tả tiêu đề, bảng kết quả) cho tab Kết quả."""
    kq = rf.ket_qua(h, K, muc_chi_phi)
    la_loi, loi = _dinh_dang_loi(kq)
    if la_loi:
        return f"Lỗi: {loi}", pd.DataFrame(columns=_COT_KET_QUA)
    header = (
        f"Giai đoạn test: {kq['tu_ngay']} → {kq['den_ngay']} · mã băm: {kq['ma_bam']}"
    )
    df = pd.DataFrame(kq["bang"])
    for col in ("rank_ic", "precision_at_k", "loi_suat_nam_hoa_rong", "sharpe_rong", "mdd", "turnover"):
        df[col] = df[col].round(4)
    return header, df


def _tra_loi_chatbot(cau_hoi: str) -> str:
    """Gọi `chatbot.tra_loi` thật cho tab Chatbot; không để lỗi (thiếu API key, 503 quá tải, ...)
    làm vỡ giao diện — hiển thị nguyên văn lỗi đó cho người dùng thay vì traceback.

    [SỬA, D152] Trước đây bắt `except KeyError` quanh TOÀN BỘ `cb.tra_loi()` để phát hiện thiếu
    `GROQ_API_KEY` (`tra_loi()` chỉ đọc biến này qua `os.environ["GROQ_API_KEY"]`) — nhưng cách này
    vô tình "nuốt" MỌI KeyError khác xảy ra bất cứ đâu bên trong `tra_loi()` (ví dụ một lỗi thật
    trong code xử lý công cụ mới), rồi báo nhầm là "thiếu API key" dù biến môi trường vẫn đặt đúng —
    người dùng gặp đúng tình huống này khi hỏi "các mã cổ phiếu hnx" (D150-D151). Nay kiểm biến môi
    trường TRƯỚC, tường minh, không còn dựa vào bắt KeyError để suy luận nguyên nhân; mọi lỗi khác
    (kể cả KeyError thật) đều rơi vào nhánh dưới, hiện đúng tên lỗi + in traceback ra console."""
    if not cau_hoi or not cau_hoi.strip():
        return "Nhập một câu hỏi trước khi gửi."
    if not os.environ.get("GROQ_API_KEY"):
        print("[Chatbot] Thieu GROQ_API_KEY.", flush=True)
        return _CAU_THIEU_API_KEY
    print(f"[Chatbot] Dang xu ly cau hoi: {cau_hoi!r}", flush=True)
    try:
        ket_qua = cb.tra_loi(cau_hoi)
    except Exception as e:  # lỗi API thật (vd 503 quá tải) hoặc lỗi code — hiển thị rõ, không giấu
        print(f"[Chatbot] Loi: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return f"Lỗi khi gọi chatbot: {type(e).__name__}: {e}"
    print("[Chatbot] Da co cau tra loi.", flush=True)
    return ket_qua["dau_ra_hien_thi"]


def build_app(du_lieu_that: bool = False) -> gr.Blocks:
    """Dựng giao diện Gradio. Notebook gọi `app = build_app(); app.launch()`.

    `du_lieu_that=False` (mặc định, giữ nguyên hành vi S2): nạp dữ liệu MẪU GIẢ tất định
    (`nap_du_lieu_mau`), dùng khi artefact thật chưa có hoặc chỉ muốn xem khung giao diện.
    `du_lieu_that=True` (S3/S4/S8, D107/D109/D113): nạp artefact THẬT qua
    `artifact_loader.nap_artefact_that()` — `rank_scores`/`trend_scores`/`topk_a1` của L1/T2/A1 và
    `test_results` của `ket_qua` đều là kết quả mô hình thật đã đóng băng, không phải số liệu giả."""
    if du_lieu_that:
        from vnrank.system.artifact_loader import nap_artefact_that

        nap_artefact_that()
        dong_du_lieu = (
            "Dữ liệu THẬT từ mô hình đã huấn luyện và đóng băng (benchmark 4.1-4.13) — "
            "xem mục \"Độ tin cậy H1-H4\" trong dashboard trước khi đọc số liệu, không phải "
            "mô hình đã được chứng minh có lợi thế dự báo."
        )
    else:
        rf.nap_du_lieu_mau()  # artefact mẫu tất định cho demo S2
        dong_du_lieu = "Dữ liệu mẫu (mock) — số liệu chỉ để minh họa giao diện, không phải kết quả thực tế."

    ngay_mac_dinh_list = _ngay_hop_le(5)
    ngay_mac_dinh = ngay_mac_dinh_list[-1] if ngay_mac_dinh_list else None

    with gr.Blocks(title="Hệ thống minh họa xếp hạng cổ phiếu", css=lt.CSS) as app:
        gr.Markdown(f"# Hệ thống minh họa xếp hạng cổ phiếu (S2)\n{dong_du_lieu}")

        with gr.Tab("Xếp hạng"):
            gr.Markdown(
                "Top-`K` của cấu hình A1 tại ngày quyết định gần nhất ≤ ngày đã chọn trên lịch. "
                "Ngày KHÔNG thuộc giai đoạn test của khung `h` đang chọn bị vô hiệu hoá trên lịch "
                "(không bấm được)."
            )
            with gr.Row():
                h_xh = gr.Dropdown(choices=rf._HORIZONS, value=5, label="h (ngày)")
                K_xh = gr.Dropdown(choices=rf._K_HOP_LE, value=10, label="K")
                nganh_xh = gr.Dropdown(
                    choices=["Tất cả", *cb._NGANH_HOP_LE], value="Tất cả", label="Ngành",
                )
            lich_xh = lt.LichThang(_ngay_hop_le, h_xh, ngay_mac_dinh, nhan="Ngày")
            nut_xh = gr.Button("Xem xếp hạng")
            tieu_de_xh = gr.Markdown()
            bang_xh = gr.Dataframe(headers=_COT_XEP_HANG)
            nut_xh.click(_bang_xep_hang, [lich_xh.ngay, h_xh, K_xh, nganh_xh], [tieu_de_xh, bang_xh])

        with gr.Tab("Xu hướng"):
            gr.Markdown(
                "Xu hướng của một mã cổ phiếu tại ngày quyết định gần nhất ≤ ngày đã chọn trên lịch. "
                "Chưa chọn ngày: ô \"Mã cổ phiếu\" liệt kê TOÀN BỘ mã của khung `h`; đã chọn ngày: chỉ "
                "còn các mã thuộc vũ trụ của đúng ngày đó. Nếu mã đã chọn không thuộc ngày mới chọn, "
                "hệ thống báo và gợi ý ngày gần nhất có mã đó."
            )
            with gr.Row():
                h_trend = gr.Dropdown(choices=rf._HORIZONS, value=5, label="h (ngày)")
                ma_mac_dinh_list = _ma_trong_vu_tru(5, None)
                ma_xh_trend = gr.Dropdown(
                    choices=ma_mac_dinh_list,
                    value=ma_mac_dinh_list[0] if ma_mac_dinh_list else None,
                    label="Mã cổ phiếu", filterable=True, allow_custom_value=False,
                )
            lich_trend = lt.LichThang(_ngay_hop_le, h_trend, None, nhan="Ngày (tuỳ chọn)")
            nut_trend = gr.Button("Xem xu hướng")
            tieu_de_trend = gr.Markdown()
            bang_trend = gr.Dataframe(headers=_COT_XU_HUONG)
            gr.Markdown(f"Ghi chú: `diem_xu_huong` — {_DONG_CHU_THICH_XU_HUONG}.")
            nut_trend.click(_bang_xu_huong, [ma_xh_trend, lich_trend.ngay, h_trend], [tieu_de_trend, bang_trend])
            h_trend.change(_cap_nhat_tuy_chon_ma, [h_trend, lich_trend.ngay], [ma_xh_trend])
            lich_trend.ngay.change(_cap_nhat_tuy_chon_ma, [h_trend, lich_trend.ngay], [ma_xh_trend])

        with gr.Tab("Kết quả"):
            gr.Markdown("Bảng kết quả trên toàn giai đoạn test đã đóng băng (không tính lại).")
            with gr.Row():
                h_kq = gr.Dropdown(choices=rf._HORIZONS, value=5, label="h (ngày)")
                K_kq = gr.Dropdown(choices=rf._K_HOP_LE, value=10, label="K")
                mcp_kq = gr.Dropdown(choices=rf._MUC_CHI_PHI, value="cơ sở", label="muc_chi_phi")
            nut_kq = gr.Button("Xem kết quả")
            tieu_de_kq = gr.Markdown()
            bang_kq = gr.Dataframe(headers=_COT_KET_QUA)
            nut_kq.click(_bang_ket_qua, [h_kq, K_kq, mcp_kq], [tieu_de_kq, bang_kq])

        with gr.Tab("Chatbot + RAG"):
            gr.Markdown(
                "Hỏi bằng tiếng Việt về xếp hạng, xu hướng, kết quả nghiên cứu, hoặc phương pháp đã "
                "dùng trong luận văn (tra cứu RAG trên `code/docs/`). Chatbot không đưa ra khuyến "
                "nghị mua/bán/nắm giữ, và từ chối câu hỏi ngoài phạm vi này. Cần biến môi trường "
                "`GROQ_API_KEY` để hoạt động thật."
            )
            cau_hoi_cb = gr.Textbox(
                label="Câu hỏi", placeholder="Ví dụ: Top 5 mã xếp hạng cao nhất ngày 2025-07-15, h=5 là gì?"
            )
            nut_cb = gr.Button("Gửi câu hỏi")
            tra_loi_cb = gr.Markdown()
            nut_cb.click(_tra_loi_chatbot, [cau_hoi_cb], [tra_loi_cb])

    return app


if __name__ == "__main__":
    build_app().launch()