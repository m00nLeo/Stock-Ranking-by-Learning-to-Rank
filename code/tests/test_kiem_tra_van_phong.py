"""Unit test cho script kiểm tra văn phong và độ sạch báo cáo Thực tập 2."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "kiem_tra_van_phong_bao_cao.py"
_SPEC = importlib.util.spec_from_file_location("kiem_tra_van_phong_bao_cao", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
checker = importlib.util.module_from_spec(_SPEC)
import sys

sys.modules["kiem_tra_van_phong_bao_cao"] = checker
_SPEC.loader.exec_module(checker)


def test_van_ban_sach_khong_co_loi_hay_canh_bao(tmp_path):
    img = tmp_path / "hinh.png"
    img.write_bytes(b"png")
    md = tmp_path / "chuong_1.md"
    md.write_text(
        "# Chương 1. Giới thiệu\n\n"
        "Đối chứng D0, D1 và D2 được dùng cho bộ phân loại xu hướng.\n"
        "Ở bước đầu tiên, tập con S1 đến S4 đại diện cho các phân nhóm đánh giá.\n"
        "| Cột 1 | Cột 2 |\n"
        "|---|---|\n"
        "| A | B |\n\n"
        "![Biểu đồ minh họa](hinh.png)\n",
        encoding="utf-8",
    )
    phat_hien = checker.kiem_tra_noi_dung(md.read_text(encoding="utf-8"), md)
    assert phat_hien == []
    assert checker.main([str(md)]) == 0


def test_phat_hien_du_cac_loi_cung(tmp_path):
    md = tmp_path / "ban_nhap.md"
    md.write_text(
        "Câu này có gạch ngang dài \u2014 rất rõ.\n"
        "Câu này có dấu -- thay gạch ngang.\n"
        "Cập nhật theo D168 và Run 120 tại bước 4.13 của Lô 8.\n"
        "Xem Luồng S và S12 trong charter.md hoặc muc_5_7_he_thong_minh_hoa_va_chatbot.md.\n"
        "![Ảnh thiếu](hinh_khong_ton_tai.png)\n",
        encoding="utf-8",
    )
    phat_hien = checker.kiem_tra_noi_dung(md.read_text(encoding="utf-8"), md)
    ma_loi = {p.ma for p in phat_hien if p.muc_do == "LOI"}
    assert {
        "em_dash",
        "double_hyphen_dash",
        "ma_quyet_dinh",
        "ma_run",
        "ma_buoc",
        "ma_lo",
        "ma_luong_s",
        "file_noi_bo",
        "anh_hong",
    }.issubset(ma_loi)
    assert checker.main([str(md)]) == 1


def test_bo_qua_code_block_va_phat_hien_canh_bao_mem(tmp_path):
    md = tmp_path / "chuong_2.md"
    md.write_text(
        "```text\n"
        "D169 — bước 5.5 trong khối code không bị bắt lỗi\n"
        "```\n\n"
        "Đây là một giải pháp đột phá trong nghiên cứu.\n"
        "Cần kiểm tra ký hiệu S2 đứng lẻ.\n",
        encoding="utf-8",
    )
    phat_hien = checker.kiem_tra_noi_dung(md.read_text(encoding="utf-8"), md)
    assert [p for p in phat_hien if p.muc_do == "LOI"] == []
    ma_cb = {p.ma for p in phat_hien if p.muc_do == "CANH_BAO"}
    assert ma_cb == {"cum_tu_ai", "ky_hieu_s_ngan"}
    assert checker.main([str(md)]) == 0


def test_quet_thu_muc_bo_qua_readme_va_bang_nguon_mac_dinh(tmp_path):
    (tmp_path / "README_cau_truc.md").write_text("Nhắc D169 và charter.md\n", encoding="utf-8")
    (tmp_path / "bang_nguon_chuong_3_2.md").write_text("Ghi chú — nội bộ\n", encoding="utf-8")
    (tmp_path / "chuong_3.md").write_text("Nội dung học thuật sạch.\n", encoding="utf-8")

    files_mac_dinh, loi_mac_dinh = checker.kiem_tra_nhieu_file([tmp_path])
    assert [f.name for f in files_mac_dinh] == ["chuong_3.md"]
    assert loi_mac_dinh == []

    files_tat_ca, loi_tat_ca = checker.kiem_tra_nhieu_file([tmp_path], bao_gom_tat_ca=True)
    assert len(files_tat_ca) == 3
    assert any(p.muc_do == "LOI" for p in loi_tat_ca)
