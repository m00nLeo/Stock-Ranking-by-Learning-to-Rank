"""Test cho `vnrank/system/lich_thang.py` (D149): lưới lịch tháng dùng chung cho các ô chọn ngày,
thay cho Dropdown liệt kê phẳng (D146). Test hàm thuần trước (không cần Gradio), rồi test các
callback của `LichThang` bằng cách GỌI TRỰC TIẾP closure trả về (không cần trình duyệt/click
thật)."""
from __future__ import annotations

import datetime as _dt

import gradio as gr
import pytest

from vnrank.system import lich_thang as lt


# --- ham thuan, khong can Gradio -----------------------------------------------------------------


def test_o_lich_cua_thang_42_ngay_lien_tiep():
    o = lt.o_lich_cua_thang(2023, 3)
    assert len(o) == 42
    for i in range(1, 42):
        assert o[i] - o[i - 1] == _dt.timedelta(days=1)


def test_o_lich_cua_thang_chu_nhat_dau_tuan_va_dung_vi_tri_ngay_1():
    # Thang 3/2023: ngay 1 la Thu Tu -> cot thu 4 (0-indexed 3) cua tuan dau tien (hang 0).
    o = lt.o_lich_cua_thang(2023, 3)
    assert o[0].weekday() == 6  # Chu Nhat (Python: thu Hai=0 .. Chu Nhat=6)
    assert o[3] == _dt.date(2023, 3, 1)


def test_them_thang_cuon_qua_nam():
    assert lt.them_thang(2023, 3, -1) == (2023, 2)
    assert lt.them_thang(2023, 1, -1) == (2022, 12)
    assert lt.them_thang(2023, 12, 1) == (2024, 1)
    assert lt.them_thang(2023, 3, 10) == (2024, 1)


def test_cau_hinh_nut_ngay_ngoai_thang_van_hien_so_nhung_vo_hieu_hoa():
    # [D151] Van hien dung so ngay that (khong de rong nua, tranh nut co lai thanh vach manh) -
    # chi lam mo bang CSS ("lich-mo") va vo hieu hoa, khong an so di.
    d = _dt.date(2023, 2, 26)  # ngay lan sang, hien o thang 3
    cfg = lt.cau_hinh_nut(d, thang_hien_hanh=3, ngay_hop_le={"2023-02-26"}, ngay_da_chon=None)
    assert cfg["value"] == "26"
    assert cfg["interactive"] is False
    assert "lich-mo" in cfg["elem_classes"]


def test_cau_hinh_nut_ngay_trong_thang_nhung_ngoai_giai_doan_test_bi_vo_hieu_hoa():
    d = _dt.date(2023, 3, 15)
    cfg = lt.cau_hinh_nut(d, thang_hien_hanh=3, ngay_hop_le={"2023-03-01"}, ngay_da_chon=None)
    assert cfg["value"] == "15"
    assert cfg["interactive"] is False
    assert "lich-mo" in cfg["elem_classes"]


def test_cau_hinh_nut_ngay_hop_le_bam_duoc_va_danh_dau_da_chon():
    d = _dt.date(2023, 3, 1)
    cfg = lt.cau_hinh_nut(d, thang_hien_hanh=3, ngay_hop_le={"2023-03-01"}, ngay_da_chon="2023-03-01")
    assert cfg["value"] == "1"
    assert cfg["interactive"] is True
    assert cfg["variant"] == "primary"
    assert "lich-mo" not in cfg["elem_classes"]
    cfg2 = lt.cau_hinh_nut(d, thang_hien_hanh=3, ngay_hop_le={"2023-03-01"}, ngay_da_chon="2023-03-02")
    assert cfg2["variant"] == "secondary"


# --- LichThang: goi truc tiep closure cua callback (khong can trinh duyet) -----------------------

_NGAY_HOP_LE = {5: ["2023-03-01", "2023-03-02", "2023-04-03"], 10: ["2023-03-01"]}


def _lay_ngay_hop_le(h):
    return _NGAY_HOP_LE.get(h, [])


@pytest.fixture
def lich():
    with gr.Blocks():
        h_component = gr.Dropdown(choices=[5, 10], value=5)
        cal = lt.LichThang(_lay_ngay_hop_le, h_component, "2023-03-01", nhan="Ngày")
    return cal


def test_lich_thang_khoi_tao_dung_thang_va_gia_tri(lich):
    assert lich.ngay.value == "2023-03-01"
    assert len(lich._nut_o) == 42


def test_lich_thang_chua_chon_ngay_mo_o_thang_co_du_lieu_gan_nhat():
    # [D149] Khong truyen gia tri mac dinh (vd tab Xu huong): lich phai mo o thang chua ngay hop le
    # GAN NHAT (04/2023, tu _NGAY_HOP_LE[5]), khong phai thang hien tai ngoai doi that (se trong
    # tron, vo hieu hoa het, khong giup ich gi).
    with gr.Blocks():
        h_component = gr.Dropdown(choices=[5, 10], value=5)
        cal = lt.LichThang(_lay_ngay_hop_le, h_component, None, nhan="Ngày")
    assert cal.ngay.value is None
    assert tuple(cal._cursor.value) == (2023, 4)


def test_doi_thang_toi_sang_thang_4(lich):
    cursor2, tieu_de, *updates = lich.doi_thang(1)((2023, 3), 5, "2023-03-01")
    assert cursor2 == (2023, 4)
    assert "4" in tieu_de
    assert len(updates) == 42
    # 2023-04-03 hop le o h=5 -> phai co dung 1 nut hien "3" va interactive=True trong thang 4
    hien_duoc_chon = [u for u in updates if u.get("value") == "3" and u.get("interactive")]
    assert len(hien_duoc_chon) == 1


def test_doi_thang_lui_ve_thang_2(lich):
    cursor2, tieu_de, *updates = lich.doi_thang(-1)((2023, 3), 5, "2023-03-01")
    assert cursor2 == (2023, 2)
    assert "2" in tieu_de


def test_doi_h_ve_lai_theo_tap_ngay_hop_le_moi(lich):
    tieu_de, *updates = lich.doi_h((2023, 3), 10, "2023-03-01")
    # h=10 chi co "2023-03-01" hop le -> chi dung 1 nut interactive=True trong ca luoi
    so_nut_bam_duoc = sum(1 for u in updates if u.get("interactive"))
    assert so_nut_bam_duoc == 1


def test_bam_o_ngay_hop_le_cap_nhat_ngay_da_chon(lich):
    o = lt.o_lich_cua_thang(2023, 3)
    idx = o.index(_dt.date(2023, 3, 2))
    ngay_moi, dong_chon, *updates = lich.bam_o(idx)((2023, 3), 5)
    assert ngay_moi == "2023-03-02"
    assert "2023-03-02" in dong_chon
    duoc_chon = [u for u in updates if u.get("variant") == "primary"]
    assert len(duoc_chon) == 1
    assert duoc_chon[0]["value"] == "2"


def test_bam_o_ngay_khong_hop_le_bo_qua_khong_doi_gi(lich):
    o = lt.o_lich_cua_thang(2023, 3)
    idx = o.index(_dt.date(2023, 3, 15))  # khong thuoc _NGAY_HOP_LE[5]
    ra = lich.bam_o(idx)((2023, 3), 5)
    assert all(set(x.keys()) == {"__type__"} for x in ra)  # toan bo gr.skip()
