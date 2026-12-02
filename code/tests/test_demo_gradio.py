"""Test cho `vnrank/system/demo_gradio.py` (giao diện Gradio S2): quy tắc hiển thị (làm tròn,
chú thích xu hướng chưa hiệu chuẩn), truyền lỗi từ ba hàm đọc nguyên văn, dựng app thật (không giả
lập `gradio`, cần `gradio`/`huggingface_hub` cài đúng trong `code/.venv`)."""
from __future__ import annotations

import gradio as gr
import pandas as pd
import pytest

from vnrank.system import chatbot as cb
from vnrank.system import demo_gradio as dg
from vnrank.system import lich_thang as lt
from vnrank.system import read_functions as rf


@pytest.fixture(scope="module")
def _artefact_mau():
    return rf.tao_du_lieu_mau(seed=42)


@pytest.fixture(autouse=True)
def _nap_mau(_artefact_mau):
    rf.nap_artefact(_artefact_mau)
    yield
    rf._xoa_artefact()


# --- build_app: dựng được giao diện Gradio thật ------------------------------------------------


def test_build_app_returns_gradio_blocks():
    app = dg.build_app()
    assert isinstance(app, gr.Blocks)


def test_build_app_default_loads_mock_data():
    # Mac dinh (du_lieu_that=False) phai goi nap_du_lieu_mau, GIU NGUYEN hanh vi S2 cu — kiem bang
    # cach doc lai artefact hien hanh ngay sau build_app() (mau giai 30 ma, xem tao_du_lieu_mau).
    dg.build_app()
    assert len(rf._artefact_hien_hanh()["symbols"]) == 30


def test_build_app_du_lieu_that_calls_nap_artefact_that(monkeypatch):
    # du_lieu_that=True phai goi dung artifact_loader.nap_artefact_that() (S3/S4/S8, D113) —
    # gia lap de khong chay lai walk-forward that trong unit test.
    import vnrank.system.artifact_loader as al

    goi = {"count": 0}

    def _gia_lap():
        goi["count"] += 1
        rf.nap_artefact(rf.tao_du_lieu_mau(seed=1))

    monkeypatch.setattr(al, "nap_artefact_that", _gia_lap)
    app = dg.build_app(du_lieu_that=True)
    assert isinstance(app, gr.Blocks)
    assert goi["count"] == 1


# --- _bang_xep_hang: làm tròn đúng quy tắc hiển thị (4 chữ số, diem_xu_huong 2 chữ số) ----------


def test_bang_xep_hang_rounds_display_columns():
    header, df = dg._bang_xep_hang("2025-07-15", 5, 10)
    assert "Ngày dữ liệu" in header
    assert len(df) == 10
    for v in df["diem_xu_huong"]:
        assert round(v, 2) == v
    for v in df["diem_xep_hang"]:
        assert round(v, 4) == v


def test_bang_xep_hang_passes_through_error_verbatim():
    header, df = dg._bang_xep_hang("2025-07-15", 7, 10)
    assert header == "Lỗi: h phải thuộc {5, 10, 21}"
    assert df.empty


# --- D148: cột ngành/công ty + lọc theo ngành, cùng dữ liệu dùng chung với chatbot --------------


def test_bang_xep_hang_co_cot_nganh_va_cong_ty(monkeypatch):
    kq = rf.xep_hang("2025-07-15", 5, 10)
    nganh_theo_ma = {r["ma"]: "Công nghiệp" for r in kq["danh_sach"]}
    cong_ty_theo_ma = {r["ma"]: f"CTCP {r['ma']}" for r in kq["danh_sach"]}
    monkeypatch.setattr(cb, "_NGANH_THEO_MA", nganh_theo_ma)
    monkeypatch.setattr(cb, "_CONG_TY_THEO_MA", cong_ty_theo_ma)
    header, df = dg._bang_xep_hang("2025-07-15", 5, 10)
    assert len(df) == 10
    assert all(df["nganh"] == "Công nghiệp")
    assert list(df["cong_ty"]) == [f"CTCP {ma}" for ma in df["ma"]]


def test_bang_xep_hang_loc_theo_nganh_danh_lai_hang(monkeypatch):
    kq = rf.xep_hang("2025-07-15", 5, 10)
    ma_bds = {kq["danh_sach"][0]["ma"], kq["danh_sach"][3]["ma"]}
    nganh_theo_ma = {
        r["ma"]: ("Bất động sản" if r["ma"] in ma_bds else "Công nghiệp") for r in kq["danh_sach"]
    }
    monkeypatch.setattr(cb, "_NGANH_THEO_MA", nganh_theo_ma)
    monkeypatch.setattr(cb, "_CONG_TY_THEO_MA", {})
    header, df = dg._bang_xep_hang("2025-07-15", 5, 10, "Bất động sản")
    assert len(df) == len(ma_bds)
    assert set(df["nganh"]) == {"Bất động sản"}
    assert list(df["hang"]) == list(range(1, len(df) + 1))


def test_bang_xep_hang_nganh_tat_ca_khong_loc():
    header, df = dg._bang_xep_hang("2025-07-15", 5, 10, "Tất cả")
    assert len(df) == 10


def test_bang_xep_hang_loc_nganh_tim_duoc_ma_ngoai_top_K_cu(monkeypatch):
    # [D150] Truoc day loc nganh chi loc TRONG top-K da fetch san (K=10) — mot ma CHI xep hang
    # ngoai top-10 (nhung van trong top-20) se khong bao gio xuat hien du co gan dung nganh. Sau
    # D150 (xep hang lai tren toan vu tru), ma nay PHAI xuat hien vi la ma DUY NHAT khop nganh.
    kq10 = rf.xep_hang("2025-07-15", 5, 10)
    kq20 = rf.xep_hang("2025-07-15", 5, 20)
    ma_trong_top10 = {r["ma"] for r in kq10["danh_sach"]}
    ma_ngoai_top10 = next(r["ma"] for r in kq20["danh_sach"] if r["ma"] not in ma_trong_top10)
    monkeypatch.setattr(cb, "_NGANH_THEO_MA", {ma_ngoai_top10: "Bất động sản"})
    monkeypatch.setattr(cb, "_CONG_TY_THEO_MA", {})
    header, df = dg._bang_xep_hang("2025-07-15", 5, 10, "Bất động sản")
    assert list(df["ma"]) == [ma_ngoai_top10]


# --- _bang_xu_huong: chú thích xác suất chưa hiệu chuẩn, làm tròn 2 chữ số ----------------------


def test_bang_xu_huong_rounds_diem_xu_huong_to_two_decimals():
    ma = rf.xep_hang("2025-07-15", 5, 10)["danh_sach"][0]["ma"]
    header, df = dg._bang_xu_huong(ma, "2025-07-15", 5)
    assert f"Mã: {ma}" in header
    assert round(df["diem_xu_huong"].iloc[0], 2) == df["diem_xu_huong"].iloc[0]


def test_bang_xu_huong_passes_through_error_verbatim():
    header, df = dg._bang_xu_huong("ZZZ", "2025-07-15", 5)
    assert "không thuộc tập mã" in header
    assert list(df.columns) == dg._COT_XU_HUONG  # D149: bang rong van co dung ten cot


# --- D149: lich thang thay Dropdown phang (D146); Dropdown ma phu thuoc ngay; goi y ngay khac ----


def _artefact_toi_gian():
    """Artefact tối giản, tự dựng (không dùng `tao_du_lieu_mau`): hai ngày quyết định, một mã
    (`ONLYT1`) CHỈ xuất hiện ở ngày đầu — dùng để kiểm chứng gợi ý "đổi sang ngày khác có mã này"
    một cách tất định (trong `tao_du_lieu_mau`, mọi mã xuất hiện ở MỌI ngày, không mô phỏng được
    tình huống lệch mã/ngày này)."""
    rank_rows, trend_rows, topk_rows = [], [], []
    for t, mas in (("2025-07-01", ["AAA", "BBB", "ONLYT1"]), ("2025-07-02", ["AAA", "BBB"])):
        for i, ma in enumerate(mas):
            rank_rows.append({"ma": ma, "t": t, "h": 5, "diem_xep_hang": 1.0 - i * 0.1})
            trend_rows.append({"ma": ma, "t": t, "h": 5, "p_tang": 0.4, "p_ngang": 0.3, "p_giam": 0.3})
            topk_rows.append(
                {"ma": ma, "t": t, "h": 5, "hang": i + 1, "san": "HOSE", "diem_xep_hang": 1.0 - i * 0.1, "diem_xu_huong": 0.1}
            )
    return {
        "ma_bam": "toigianhash",
        "rank_scores": pd.DataFrame(rank_rows),
        "trend_scores": pd.DataFrame(trend_rows),
        "topk_a1": pd.DataFrame(topk_rows),
    }


@pytest.fixture
def _artefact_toi_gian_nap():
    rf.nap_artefact(_artefact_toi_gian())
    yield
    rf._xoa_artefact()


def test_ma_trong_vu_tru_khong_chon_ngay_tra_hop_toan_bo(_artefact_toi_gian_nap):
    assert dg._ma_trong_vu_tru(5, None) == ["AAA", "BBB", "ONLYT1"]


def test_ma_trong_vu_tru_chon_ngay_chi_tra_ma_thuoc_ngay_do(_artefact_toi_gian_nap):
    assert dg._ma_trong_vu_tru(5, "2025-07-02") == ["AAA", "BBB"]  # ONLYT1 khong co o ngay nay


def test_ngay_gan_nhat_co_ma_goi_y_dung_ngay_con_thieu(_artefact_toi_gian_nap):
    assert dg._ngay_gan_nhat_co_ma(5, "ONLYT1", "2025-07-02") == "2025-07-01"
    assert dg._ngay_gan_nhat_co_ma(5, "KHONGTONTAI", "2025-07-02") is None


def test_bang_xu_huong_goi_y_ngay_khac_khi_ma_khong_thuoc_ngay_da_chon(_artefact_toi_gian_nap):
    header, df = dg._bang_xu_huong("ONLYT1", "2025-07-02", 5)
    assert "không thuộc tập mã" in header
    assert "2025-07-01" in header
    assert df.empty and list(df.columns) == dg._COT_XU_HUONG


def test_bang_xu_huong_chua_chon_ma_hoac_ngay_bao_ro_rang(_artefact_toi_gian_nap):
    header1, df1 = dg._bang_xu_huong("", "2025-07-01", 5)
    assert "chọn một mã" in header1
    header2, df2 = dg._bang_xu_huong("AAA", "", 5)
    assert "chọn một ngày" in header2


def test_bang_xep_hang_chua_chon_ngay_bao_ro_rang(_artefact_toi_gian_nap):
    header, df = dg._bang_xep_hang("", 5, 10)
    assert "chọn một ngày" in header
    assert list(df.columns) == dg._COT_XEP_HANG


def test_cap_nhat_tuy_chon_ma_giu_nguyen_gia_tri_da_chon(_artefact_toi_gian_nap):
    cap_nhat = dg._cap_nhat_tuy_chon_ma(5, "2025-07-02")
    assert cap_nhat["choices"] == ["AAA", "BBB"]
    assert "value" not in cap_nhat  # khong tu xoa lua chon cu cua nguoi dung


def test_tab_xu_huong_dung_dropdown_ma_va_lich_thang():
    app = dg.build_app()
    loai = {type(c) for c in app.blocks.values()}
    assert gr.Dropdown in loai
    assert gr.Button in loai  # cac o lich la gr.Button


# --- _bang_ket_qua: ba cấu hình, sáu thước đo, làm tròn 4 chữ số --------------------------------


def test_bang_ket_qua_rounds_all_metric_columns():
    header, df = dg._bang_ket_qua(5, 10, "cơ sở")
    assert "Giai đoạn test" in header
    assert len(df) == 3
    for col in ("rank_ic", "precision_at_k", "loi_suat_nam_hoa_rong", "sharpe_rong", "mdd", "turnover"):
        for v in df[col]:
            assert round(v, 4) == v


def test_bang_ket_qua_passes_through_error_verbatim():
    header, df = dg._bang_ket_qua(5, 10, "trung bình")
    assert "muc_chi_phi phải là một trong" in header
    assert df.empty


# --- _tra_loi_chatbot: tab Chatbot + RAG trong giao diện ----------------------------------------


def test_tra_loi_chatbot_rejects_empty_question():
    assert "Nhập một câu hỏi" in dg._tra_loi_chatbot("   ")


def test_tra_loi_chatbot_reports_missing_api_key(monkeypatch):
    # [SỬA, D152] Nay kiểm biến môi trường TRƯỚC (tường minh), không còn suy luận qua bắt KeyError.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert "GROQ_API_KEY" in dg._tra_loi_chatbot("Top 5 mã ngày 2025-07-15 là gì?")


def test_tra_loi_chatbot_khong_bao_nham_key_error_khac_thanh_thieu_api_key(monkeypatch):
    # [MỚI, D152] Một KeyError THẬT xảy ra bên trong tra_loi() (vì một lý do khác, không phải thiếu
    # biến môi trường — đúng lỗi người dùng gặp khi hỏi "các mã cổ phiếu hnx") KHÔNG được báo nhầm
    # là "thiếu GROQ_API_KEY" nữa — phải hiện đúng loại lỗi thật để còn chẩn đoán được.
    import vnrank.system.chatbot as cb

    monkeypatch.setenv("GROQ_API_KEY", "fake-key-for-test")

    def _gia_lap(cau_hoi, client=None, log_path=None):
        raise KeyError("mot_truong_khac_khong_lien_quan")

    monkeypatch.setattr(cb, "tra_loi", _gia_lap)
    ra = dg._tra_loi_chatbot("Top 5 mã ngày 2025-07-15 là gì?")
    assert "GROQ_API_KEY" not in ra
    assert "KeyError" in ra


def test_tra_loi_chatbot_shows_api_error_instead_of_crashing(monkeypatch):
    import vnrank.system.chatbot as cb

    monkeypatch.setenv("GROQ_API_KEY", "fake-key-for-test")

    def _gia_lap(cau_hoi, client=None, log_path=None):
        raise RuntimeError("503 quá tải")

    monkeypatch.setattr(cb, "tra_loi", _gia_lap)
    ra = dg._tra_loi_chatbot("Top 5 mã ngày 2025-07-15 là gì?")
    assert "503 quá tải" in ra


def test_tra_loi_chatbot_returns_dau_ra_hien_thi(monkeypatch):
    import vnrank.system.chatbot as cb

    monkeypatch.setenv("GROQ_API_KEY", "fake-key-for-test")

    def _gia_lap(cau_hoi, client=None, log_path=None):
        return {"dau_ra_hien_thi": "câu trả lời mẫu"}

    monkeypatch.setattr(cb, "tra_loi", _gia_lap)
    assert dg._tra_loi_chatbot("Top 5 mã ngày 2025-07-15 là gì?") == "câu trả lời mẫu"
