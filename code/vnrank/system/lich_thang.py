"""Lịch tháng dùng chung cho mọi ô chọn ngày trong giao diện Gradio (D149).

Thay cho ô Dropdown liệt kê phẳng mọi ngày hợp lệ (D146, vẫn đúng về mặt chặn chọn sai ngày nhưng
không giống một cuốn lịch thật) — nay vẽ một lưới 6 tuần × 7 ngày (Chủ Nhật đầu tuần, cùng khuôn
mẫu ảnh tham khảo người dùng gửi), có nút lùi/tới xem tháng khác. Ngày KHÔNG thuộc giai đoạn test
của khung `h` đang chọn bị vô hiệu hoá (nút `interactive=False`) — không bấm được, không phải bị ẩn
khỏi danh sách; ngày thuộc tháng liền trước/sau (hiện ra cho đủ tuần) cũng bị vô hiệu hoá.

`LichThang` tạo MỘT lần, expose `self.ngay` (một `gr.State`, giá trị là chuỗi ISO `YYYY-MM-DD` hoặc
`None` nếu chưa bấm ngày nào) để các component khác (nút "Xem...", ô chọn mã phụ thuộc ngày ở tab
Xu hướng, ...) dùng làm input/trigger — giống hệt vai trò của ô Dropdown ngày trước đây, chỉ đổi
cách vẽ. Dùng lại đúng MỘT cài đặt này ở mọi tab cần chọn ngày (Xếp hạng, Xu hướng) để "đồng bộ"
theo đúng yêu cầu người dùng, không viết riêng mỗi tab một kiểu.
"""
from __future__ import annotations

import calendar as _calmod
import datetime as _dt
from typing import Callable

import gradio as gr

_TEN_THU = ("CN", "T2", "T3", "T4", "T5", "T6", "T7")  # Chu Nhat dau tuan, dung anh tham khao
_SO_TUAN = 6
_SO_COT = 7
_SO_O = _SO_TUAN * _SO_COT

# [MỚI, D151] CSS cho lưới lịch — dùng `gr.Button` gốc (không thư viện ngoài, xem docstring đầu
# file) nhưng bo góc/đồng đều kích thước/làm mờ đúng mức ngày ngoài tháng hoặc ngoài giai đoạn test,
# thay vì để Gradio tự vẽ mặc định (nút rỗng co lại thành một vạch mảnh, trông như lỗi hiển thị —
# đúng phản hồi "trông rất xấu" của người dùng). Demo_gradio.py nối chuỗi này vào `gr.Blocks(css=)`.
CSS = """
.lich-o button {
    border-radius: 8px !important;
    min-height: 34px !important;
    font-weight: 500;
    transition: transform .08s ease, opacity .15s ease;
}
.lich-o button:hover:not(:disabled) { transform: scale(1.06); }
.lich-o.lich-mo button {
    opacity: 0.3 !important;
    box-shadow: none !important;
}
.lich-dieu-huong button {
    border-radius: 999px !important;
    min-height: 34px !important;
}
"""


def _thang_cua(ngay_iso: str) -> tuple[int, int]:
    d = _dt.date.fromisoformat(ngay_iso)
    return d.year, d.month


def o_lich_cua_thang(nam: int, thang: int) -> list[_dt.date]:
    """42 ngày liên tiếp (6 tuần × 7 ngày, Chủ Nhật đầu tuần) phủ trọn tháng `thang`/`nam`; có thể
    lấn sang ngày của tháng trước/sau cho đủ tuần — các ngày lấn này không thuộc `thang` nên luôn
    bị vô hiệu hoá khi vẽ (xem `cau_hinh_nut`), không phải một tháng khác được phép chọn."""
    ds = list(_calmod.Calendar(firstweekday=6).itermonthdates(nam, thang))
    while len(ds) < _SO_O:
        ds.append(ds[-1] + _dt.timedelta(days=1))
    return ds[:_SO_O]


def them_thang(nam: int, thang: int, buoc: int) -> tuple[int, int]:
    """Cộng `buoc` tháng (có thể âm) vào (`nam`, `thang`), tự cuốn qua năm."""
    m = thang - 1 + buoc
    return nam + m // 12, m % 12 + 1


def cau_hinh_nut(d: _dt.date, thang_hien_hanh: int, ngay_hop_le: set[str], ngay_da_chon: str | None) -> dict:
    """Trả kwargs `gr.update(...)` cho một nút-ngày. [SỬA, D151] LUÔN hiện số ngày thật (kể cả ngày
    lấn sang tháng trước/sau) — trước đó để rỗng khiến Gradio co nút lại thành một vạch mảnh, trông
    như lỗi hiển thị; nay chỉ làm MỜ (lớp CSS `lich-mo`) những ngày ngoài tháng hoặc ngoài giai đoạn
    test của khung h đang chọn, cùng lúc vô hiệu hoá (`interactive=False`, không bấm được — đúng
    yêu cầu "chặn ngày không có", không lọc khỏi danh sách)."""
    iso = d.isoformat()
    thuoc_thang = d.month == thang_hien_hanh
    hop_le = thuoc_thang and iso in ngay_hop_le
    return dict(
        value=str(d.day),
        interactive=hop_le,
        variant="primary" if (thuoc_thang and iso == ngay_da_chon) else "secondary",
        elem_classes=["lich-o"] if hop_le else ["lich-o", "lich-mo"],
    )


def tieu_de_thang(nam: int, thang: int) -> str:
    return f"**Tháng {thang}/{nam}**"


def dong_da_chon(ngay: str | None) -> str:
    return f"Đã chọn: **{ngay}**" if ngay else "_Chưa chọn ngày — bấm một ngày trên lịch._"


class LichThang:
    """Một lịch tháng (lưới nút Gradio), gắn với một ô chọn `h_component` (quyết định tập ngày hợp
    lệ qua `lay_ngay_hop_le(h)`). Vẽ xong, truy cập kết quả qua `self.ngay` (gr.State)."""

    def __init__(
        self,
        lay_ngay_hop_le: Callable[[int], list[str]],
        h_component: gr.Dropdown,
        gia_tri_mac_dinh: str | None,
        nhan: str = "Ngày",
    ):
        self._lay_ngay_hop_le = lay_ngay_hop_le
        self.h = h_component

        hop_le0 = set(self._lay_ngay_hop_le(h_component.value))
        if gia_tri_mac_dinh:
            nam0, thang0 = _thang_cua(gia_tri_mac_dinh)
        elif hop_le0:
            # Chưa có ngày nào được chọn (vd tab Xu hướng) — mở lịch ngay ở tháng CÓ DỮ LIỆU gần
            # nhất, không phải tháng hiện tại ngoài đời thật (thường nằm ngoài giai đoạn test, sẽ
            # hiện một lưới trống trơn, vô hiệu hoá hết, không giúp ích gì cho người dùng).
            nam0, thang0 = _thang_cua(max(hop_le0))
        else:
            homnay = _dt.date.today()
            nam0, thang0 = homnay.year, homnay.month

        self.ngay = gr.State(gia_tri_mac_dinh)
        self._cursor = gr.State((nam0, thang0))
        o0 = o_lich_cua_thang(nam0, thang0)

        with gr.Column(min_width=280):
            gr.Markdown(f"**{nhan}**")
            with gr.Row():
                self._nut_lui = gr.Button("‹", scale=0, min_width=36, elem_classes=["lich-dieu-huong"])
                self._nhan_thang = gr.Markdown(tieu_de_thang(nam0, thang0))
                self._nut_toi = gr.Button("›", scale=0, min_width=36, elem_classes=["lich-dieu-huong"])
            with gr.Row():
                for ten in _TEN_THU:
                    gr.Markdown(
                        f"<div style='text-align:center;font-size:12px;opacity:.65'>{ten}</div>"
                    )
            self._nut_o: list[gr.Button] = []
            for tuan in range(_SO_TUAN):
                with gr.Row():
                    for cot in range(_SO_COT):
                        d = o0[tuan * _SO_COT + cot]
                        cfg = cau_hinh_nut(d, thang0, hop_le0, gia_tri_mac_dinh)
                        self._nut_o.append(
                            gr.Button(
                                cfg["value"], interactive=cfg["interactive"], variant=cfg["variant"],
                                elem_classes=cfg["elem_classes"], min_width=36, size="sm",
                            )
                        )
            self._dong_chon_md = gr.Markdown(dong_da_chon(gia_tri_mac_dinh))

        self._wire()

    # --- callback: ve lai luoi (dung chung cho doi thang va doi h) -----------------------------

    def _ve_luoi(self, nam: int, thang: int, h: int, chon: str | None) -> list:
        hop_le = set(self._lay_ngay_hop_le(h))
        return [gr.update(**cau_hinh_nut(d, thang, hop_le, chon)) for d in o_lich_cua_thang(nam, thang)]

    def doi_thang(self, buoc: int) -> Callable:
        """Trả callback cho nút lùi/tới (bind sẵn `buoc`, tách ra để test gọi trực tiếp)."""

        def _xu_ly(cursor, h, chon):
            nam, thang = cursor
            nam2, thang2 = them_thang(nam, thang, buoc)
            return (nam2, thang2), tieu_de_thang(nam2, thang2), *self._ve_luoi(nam2, thang2, h, chon)

        return _xu_ly

    def doi_h(self, cursor, h, chon):
        """Callback khi đổi `h`: giữ nguyên tháng đang xem, vẽ lại tập ngày hợp lệ mới."""
        nam, thang = cursor
        return tieu_de_thang(nam, thang), *self._ve_luoi(nam, thang, h, chon)

    def bam_o(self, idx: int) -> Callable:
        """Trả callback khi bấm ô lịch thứ `idx` (0..41, theo thứ tự `o_lich_cua_thang`)."""

        def _xu_ly(cursor, h):
            nam, thang = cursor
            d = o_lich_cua_thang(nam, thang)[idx]
            iso = d.isoformat()
            hop_le = set(self._lay_ngay_hop_le(h))
            if d.month != thang or iso not in hop_le:
                # Phong thu: nut vo hieu hoa thi trinh duyet da chan click tu truoc, nhanh nay chi
                # de an toan neu trang thai ve bi lech (vd h vua doi ngay truoc khi nut kip ve lai).
                return gr.skip(), gr.skip(), *(gr.skip() for _ in self._nut_o)
            return iso, dong_da_chon(iso), *self._ve_luoi(nam, thang, h, iso)

        return _xu_ly

    def _wire(self) -> None:
        self._nut_lui.click(
            self.doi_thang(-1), [self._cursor, self.h, self.ngay],
            [self._cursor, self._nhan_thang, *self._nut_o],
        )
        self._nut_toi.click(
            self.doi_thang(1), [self._cursor, self.h, self.ngay],
            [self._cursor, self._nhan_thang, *self._nut_o],
        )
        self.h.change(
            self.doi_h, [self._cursor, self.h, self.ngay],
            [self._nhan_thang, *self._nut_o],
        )
        for i in range(len(self._nut_o)):
            self._nut_o[i].click(
                self.bam_o(i), [self._cursor, self.h],
                [self.ngay, self._dong_chon_md, *self._nut_o],
            )
