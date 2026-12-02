"""Test cho `vnrank/system/chatbot.py` (bước S12, D110; đổi provider sang Groq, D135): đủ 7 bước
ở `system_architecture.md` mục 5, dùng CLIENT GIẢ LẬP (không gọi API thật — đúng quy ước mục 7.2:
unit test không cần LLM, chỉ script riêng mới chạy thật 40 câu). Artefact dùng `tao_du_lieu_mau`
(dữ liệu mẫu giả, đã có từ S2), không phụ thuộc dữ liệu thật của dự án.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from vnrank.system import chatbot as cb
from vnrank.system import messages as msg
from vnrank.system import read_functions as rf


import itertools

_ID_HAM = itertools.count()


class _FakeFunctionCallFn:
    def __init__(self, name, args):
        self.name = name
        self.arguments = json.dumps(args, ensure_ascii=False)


class _FakeFunctionCall:
    """Giả lập một phần tử `message.tool_calls` (chuẩn OpenAI/Groq)."""

    def __init__(self, name, args):
        self.id = f"call_{next(_ID_HAM)}"
        self.function = _FakeFunctionCallFn(name, args)


class _FakeMessage:
    def __init__(self, tool_calls=None, content=None):
        self.tool_calls = tool_calls or []
        self.content = content


class _FakeChoice:
    def __init__(self, message):
        self.message = message


class _FakeResponse:
    def __init__(self, function_calls=None, text=None):
        self.choices = [_FakeChoice(_FakeMessage(tool_calls=function_calls, content=text))]


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, model, messages, tools=None, tool_choice=None, temperature=0):
        self.calls.append(
            {"model": model, "messages": messages, "tools": tools, "tool_choice": tool_choice, "temperature": temperature}
        )
        ra = self._responses.pop(0)
        if isinstance(ra, Exception):
            raise ra
        return ra


class _FakeChat:
    def __init__(self, responses):
        self.completions = _FakeCompletions(responses)


class _FakeClient:
    def __init__(self, responses):
        self.chat = _FakeChat(responses)
        self.models = self.chat.completions  # tiện giữ `client.models.calls` cho các test cũ đếm số lượt gọi


@pytest.fixture(scope="module", autouse=True)
def _artefact_mau():
    rf.nap_artefact(rf.tao_du_lieu_mau(seed=42))
    yield
    rf._xoa_artefact()


def _log_path(tmp_path) -> Path:
    return tmp_path / "chatbot_log.jsonl"


# --- Bước 2: không gọi hàm nào -> từ chối -------------------------------------------------------


def test_khong_goi_ham_tra_cau_tu_choi(tmp_path):
    client = _FakeClient([_FakeResponse(function_calls=[], text="(không nên hiển thị)")])
    ra = cb.tra_loi("Lãi suất tiết kiệm hiện nay là bao nhiêu?", client=client, log_path=_log_path(tmp_path))
    assert ra["dau_ra_hien_thi"] == msg.CAU_TU_CHOI
    assert ra["loi_goi_ham"] is None
    assert client.models.calls and len(client.models.calls) == 1  # khong goi LLM lan hai


def test_ten_ham_la_gia_tra_cau_tu_choi(tmp_path):
    goi = _FakeFunctionCall("ham_khong_ton_tai", {})
    client = _FakeClient([_FakeResponse(function_calls=[goi])])
    ra = cb.tra_loi("Câu hỏi bất kỳ", client=client, log_path=_log_path(tmp_path))
    assert ra["dau_ra_hien_thi"] == msg.CAU_TU_CHOI


# --- Bước 3: lỗi tham số -> trả thông báo mẫu, KHÔNG gọi LLM lần hai ----------------------------


def test_loi_tham_so_tra_thong_bao_mau_khong_goi_llm_lan_hai(tmp_path):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-07-15", "h": 7, "K": 10})  # h=7 khong hop le
    client = _FakeClient([_FakeResponse(function_calls=[goi])])
    ra = cb.tra_loi("Top 10 mã ngày 15/7 khung 7 phiên?", client=client, log_path=_log_path(tmp_path))
    assert "loi" in ra["json_ham"]
    # [D159] json_ham["loi"] giu nguyen van dung hop dong JSON; dau_ra_hien_thi (nguoi dung thay)
    # nay la cau tieng Viet tu nhien da dich, KHONG con la chuoi ky thuat nguyen van.
    assert ra["json_ham"]["loi"] == "h phải thuộc {5, 10, 21}"
    assert ra["dau_ra_hien_thi"] != ra["json_ham"]["loi"]
    assert ra["dau_ra_hien_thi"] == msg.lam_dep_loi(ra["json_ham"]["loi"])
    assert len(client.models.calls) == 1


# --- D159: dich cau loi ky thuat sang tieng Viet tu nhien, du chu ngu - vi ngu cho nguoi dung -----


def test_loi_ngay_ngoai_giai_doan_test_duoc_dich_tu_nhien_du_cau(tmp_path):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2020-01-01", "h": 5, "K": 10})
    client = _FakeClient([_FakeResponse(function_calls=[goi])])
    ra = cb.tra_loi("Top 10 mã ngày 1/1/2020 khung 5 phiên?", client=client, log_path=_log_path(tmp_path))
    assert ra["json_ham"]["loi"].startswith("ngay nằm ngoài giai đoạn test")
    hien_thi = ra["dau_ra_hien_thi"]
    assert hien_thi.startswith("Ngày bạn hỏi nằm ngoài giai đoạn dữ liệu")
    assert hien_thi.endswith(".")
    assert "(từ" not in hien_thi  # khong con dang "(tu X den Y)" cut ngun


def test_lam_dep_loi_cac_mau_da_biet_tra_cau_hoan_chinh():
    assert msg.lam_dep_loi("ngay phải có dạng YYYY-MM-DD") == (
        "Ngày bạn nhập chưa đúng định dạng. Vui lòng nhập ngày theo dạng Năm-Tháng-Ngày, "
        "ví dụ 2026-01-15."
    )
    assert msg.lam_dep_loi("ngay nằm ngoài giai đoạn test (từ 2025-04-01 đến 2026-10-02)") == (
        "Ngày bạn hỏi nằm ngoài giai đoạn dữ liệu của hệ thống. Hệ thống hiện chỉ có dữ liệu "
        "từ ngày 2025-04-01 đến ngày 2026-10-02, bạn vui lòng chọn một ngày trong khoảng này."
    )
    assert msg.lam_dep_loi("h phải thuộc {5, 10, 21}") == (
        "Kỳ hạn bạn chọn chưa hợp lệ. Hệ thống hiện chỉ hỗ trợ các kỳ hạn 5, 10, 21 phiên giao dịch."
    )
    assert msg.lam_dep_loi("K phải thuộc {5, 10, 20}") == (
        "Số mã cổ phiếu bạn chọn chưa hợp lệ. Hệ thống hiện chỉ hỗ trợ lấy 5, 10, 20 mã."
    )
    assert msg.lam_dep_loi("ma phải là chuỗi mã cổ phiếu") == (
        "Mã cổ phiếu bạn nhập chưa hợp lệ. Vui lòng nhập đúng một mã cổ phiếu, ví dụ VNM."
    )
    assert msg.lam_dep_loi("ma ZZZ không thuộc tập mã tại ngày 2025-07-15") == (
        "Mã cổ phiếu ZZZ không nằm trong danh sách mã của hệ thống tại ngày 2025-07-15. "
        "Bạn vui lòng kiểm tra lại mã cổ phiếu hoặc chọn một ngày khác."
    )
    # Moi cau deu bat dau bang chu hoa va ket thuc bang dau cham, dung chuan dich - vi ngu.
    for loi in [
        "ngay phải có dạng YYYY-MM-DD",
        "h phải thuộc {5, 10, 21}",
        "K phải thuộc {5, 10, 20}",
    ]:
        dich = msg.lam_dep_loi(loi)
        assert dich[0].isupper()
        assert dich.endswith(".")


def test_lam_dep_loi_mau_la_van_tra_cau_an_toan_khong_bia():
    dich = msg.lam_dep_loi("lỗi hoàn toàn mới chưa từng gặp")
    assert "lỗi hoàn toàn mới chưa từng gặp" in dich
    assert dich[0].isupper()


# --- Bước 4-6: goi ham thanh cong, LLM tra loi dat kiem -> hien thi + canh bao ------------------


# --- D143: "top N" ép cứng số dòng hiển thị, gắn mã ngành vào mỗi mã -----------------------------


def test_so_luong_yeu_cau_bat_dung_top_n_trong_cau_hoi():
    assert cb._so_luong_yeu_cau("top 1 cổ phiếu hiện giờ là gì") == 1
    assert cb._so_luong_yeu_cau("cho tôi xem Top 7 mã tốt nhất") == 7
    assert cb._so_luong_yeu_cau("xu hướng của mã AAA thế nào") is None


def test_k_hop_le_toi_thieu_chon_dung_gia_tri_nho_nhat_du_chua_n():
    assert cb._k_hop_le_toi_thieu(1) == 5
    assert cb._k_hop_le_toi_thieu(5) == 5
    assert cb._k_hop_le_toi_thieu(7) == 10
    assert cb._k_hop_le_toi_thieu(15) == 20
    assert cb._k_hop_le_toi_thieu(25) is None


def test_hoi_top_1_ep_cung_danh_sach_con_dung_1_dong(tmp_path):
    # LLM gui K=20 (hop le nhung thua) cho cau hoi "top 1" — code phai tu ep lai K that goi xuong
    # va cat danh_sach con dung 1 dong, khong phu thuoc LLM tu chon dung K hay tu cat bot.
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 20})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Mã đứng đầu là đây."),
    ])
    ra = cb.tra_loi("top 1 cổ phiếu hiện giờ là gì", client=client, log_path=_log_path(tmp_path))
    assert ra["loi_goi_ham"]["tham_so"]["K"] == 5  # K that goi xuong read_functions bi ep ve 5, khong phai 20
    assert len(ra["json_ham"]["danh_sach"]) == 1
    assert ra["json_ham"]["K"] == 1
    assert ra["json_ham"]["danh_sach"][0]["hang"] == 1


def test_hoi_top_7_ep_K_that_len_10_roi_cat_con_7_dong(tmp_path):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Top 7 mã như sau."),
    ])
    ra = cb.tra_loi("top 7 mã tốt nhất là gì", client=client, log_path=_log_path(tmp_path))
    assert ra["loi_goi_ham"]["tham_so"]["K"] == 10  # 10 la K hop le nho nhat du chua 7
    assert len(ra["json_ham"]["danh_sach"]) == 7


def test_xep_hang_moi_ma_co_truong_nganh(tmp_path):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Danh sách như trên."),
    ])
    ra = cb.tra_loi("Top 5 mã ngày 1/9/2025 khung 5 phiên?", client=client, log_path=_log_path(tmp_path))
    for r in ra["json_ham"]["danh_sach"]:
        assert "nganh" in r
        assert isinstance(r["nganh"], str) and r["nganh"]


# --- D145: lọc theo sàn (HNX/HOSE), topk_a1 nay có đủ 20 mã mỗi ngày (K=20 không còn bị cắt) ------


def test_hoi_theo_san_goi_K_lon_nhat_va_chi_tra_dung_san(tmp_path, _san_that_cua_mock):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Danh sách mã HNX như sau."),
    ])
    ra = cb.tra_loi("Top cổ phiếu sàn HNX hiện giờ là gì", client=client, log_path=_log_path(tmp_path))
    danh_sach = ra["json_ham"]["danh_sach"]
    # [D150] Không còn "top N" -> mặc định gioi_han = _K_HOP_LE_THAT[-1] = 20, xếp hạng lại trên
    # TOÀN BỘ vũ trụ (không chỉ lọc trong top-20 chung như trước D150) — đủ 15 mã HNX trong mock.
    so_ma_hnx_mock = sum(1 for s in _san_that_cua_mock.values() if s == "HNX")
    assert len(danh_sach) == min(so_ma_hnx_mock, 20)
    assert all(r["san"] == "HNX" for r in danh_sach)
    assert [r["hang"] for r in danh_sach] == list(range(1, len(danh_sach) + 1))  # danh lai hang 1..N


def test_hoi_top_n_ket_hop_voi_san_loc_dung_san_roi_cat_con_n(tmp_path, _san_that_cua_mock):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Top 2 mã HNX như sau."),
    ])
    ra = cb.tra_loi("top 2 mã HNX tốt nhất", client=client, log_path=_log_path(tmp_path))
    danh_sach = ra["json_ham"]["danh_sach"]
    assert len(danh_sach) == 2  # [D150] xep hang lai tren toan vu tru, luon du dung N neu co du ma
    assert all(r["san"] == "HNX" for r in danh_sach)


# --- D148: thêm cột công ty + lọc theo ngành (11 ngành GICS), cùng kiến trúc lọc sàn D145 --------


@pytest.fixture
def _nganh_gia_lap(monkeypatch):
    """Ép dict ngành/công ty mô phỏng (độc lập dữ liệu thật của dự án), phủ TOÀN BỘ 30 mã mock
    (artefact["symbols"], không chỉ 20 mã trong top-K của một ngày) — từ D150, lọc sàn/ngành xếp
    hạng lại trên TOÀN VŨ TRỤ (`_xep_hang_day_du`), nên có thể có mã NGOÀI top-20 cũ xuất hiện
    trong kết quả; phải gán nhãn cho đủ cả 30 mã để lọc kiểm chứng được tất định."""
    artefact = rf._artefact_hien_hanh()
    tat_ca_ma = artefact["symbols"]["ma"].tolist()
    ma_bds = {"BCO", "AYM"}
    nganh_theo_ma = {ma: ("Bất động sản" if ma in ma_bds else "Công nghiệp") for ma in tat_ca_ma}
    cong_ty_theo_ma = {ma: f"CTCP {ma}" for ma in tat_ca_ma}
    monkeypatch.setattr(cb, "_NGANH_THEO_MA", nganh_theo_ma)
    monkeypatch.setattr(cb, "_CONG_TY_THEO_MA", cong_ty_theo_ma)
    return ma_bds


@pytest.fixture
def _san_that_cua_mock(monkeypatch):
    """Ép `cb._SAN_THEO_MA` đúng bằng sàn THẬT đã gán cho artefact mock (artefact["symbols"]) —
    cần vì D150 tra sàn qua `sector_mapping.csv` (dữ liệu thật của dự án), không khớp các mã mock
    giả 3 ký tự; không ép cái này thì lọc sàn trên artefact mock luôn trả về rỗng."""
    artefact = rf._artefact_hien_hanh()
    symbols = artefact["symbols"]
    san_theo_ma = dict(zip(symbols["ma"], symbols["san"]))
    monkeypatch.setattr(cb, "_SAN_THEO_MA", san_theo_ma)
    return san_theo_ma


def test_xep_hang_moi_ma_co_truong_cong_ty(tmp_path, _nganh_gia_lap):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Danh sách như trên."),
    ])
    ra = cb.tra_loi("Top 5 mã ngày 1/9/2025 khung 5 phiên?", client=client, log_path=_log_path(tmp_path))
    for r in ra["json_ham"]["danh_sach"]:
        assert r["cong_ty"] == f"CTCP {r['ma']}"


def test_hoi_theo_nganh_goi_K_lon_nhat_va_chi_tra_dung_nganh(tmp_path, _nganh_gia_lap):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Danh sách mã ngành Bất động sản như sau."),
    ])
    ra = cb.tra_loi(
        "Top cổ phiếu ngành Bất động sản hiện giờ là gì", client=client, log_path=_log_path(tmp_path)
    )
    assert ra["loi_goi_ham"]["tham_so"]["K"] == 20
    danh_sach = ra["json_ham"]["danh_sach"]
    assert len(danh_sach) == len(_nganh_gia_lap)
    assert all(r["nganh"] == "Bất động sản" for r in danh_sach)
    assert [r["hang"] for r in danh_sach] == list(range(1, len(danh_sach) + 1))


def test_hoi_dung_ca_san_lan_nganh_loc_ca_hai(tmp_path, _nganh_gia_lap, _san_that_cua_mock):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Danh sách mã HOSE ngành Bất động sản như sau."),
    ])
    ra = cb.tra_loi(
        "Top cổ phiếu sàn HOSE ngành Bất động sản hiện giờ là gì",
        client=client,
        log_path=_log_path(tmp_path),
    )
    danh_sach = ra["json_ham"]["danh_sach"]
    assert len(danh_sach) > 0
    assert all(r["san"] == "HOSE" and r["nganh"] == "Bất động sản" for r in danh_sach)


def test_nganh_yeu_cau_uu_tien_ten_dai_khong_khop_nham_hau_to():
    assert cb._nganh_yeu_cau("tôi muốn xem ngành tiêu dùng không thiết yếu") == "Tiêu dùng không thiết yếu"
    assert cb._nganh_yeu_cau("cổ phiếu ngành thiết yếu là gì") == "thiết yếu"
    assert cb._nganh_yeu_cau("hỏi về giá cổ phiếu thôi") is None


# --- D150: loc san/nganh xep hang lai tren TOAN BO vu tru, khong chi loc trong top-20 chung -------


def _artefact_25_ma(ngay="2025-07-01", h=5):
    """25 mã: 3 mã HOSE điểm CAO NHẤT (hạng 1-3), 22 mã HNX điểm thấp hơn — mô phỏng đúng tình
    huống lỗi thật (D150 phát hiện từ báo cáo người dùng): nếu chỉ lọc trong top-20 CHUNG của cả
    hai sàn (như kiến trúc D145 cũ), 3 mã HOSE chiếm mất 3/20 vị trí đầu, HNX chỉ còn lọt đúng 17/20
    — hỏi "top 20 mã HNX" sẽ SAI, chỉ trả về 17 mã thay vì 20. Xếp hạng lại trên TOÀN VŨ TRỤ (D150)
    phải trả đúng 20 mã HNX (20 cao nhất trong 22 mã HNX), không phụ thuộc điểm của mã HOSE."""
    ma_hose = [f"H{i:02d}" for i in range(3)]
    ma_hnx = [f"N{i:02d}" for i in range(22)]
    rank_rows, trend_rows, topk_rows = [], [], []
    # Diem giam dan: HOSE (cao nhat) truoc, roi HNX theo thu tu da liet ke.
    for pos, ma in enumerate(ma_hose + ma_hnx):
        diem = 100.0 - pos
        rank_rows.append({"ma": ma, "t": ngay, "h": h, "diem_xep_hang": diem})
        trend_rows.append({"ma": ma, "t": ngay, "h": h, "p_tang": 0.4, "p_ngang": 0.3, "p_giam": 0.3})
    for pos, ma in enumerate((ma_hose + ma_hnx)[:20], start=1):
        topk_rows.append(
            {"t": ngay, "h": h, "hang": pos, "ma": ma, "san": "HOSE" if ma in ma_hose else "HNX",
             "diem_xep_hang": 100.0 - (pos - 1), "diem_xu_huong": 0.1}
        )
    return {
        "ma_bam": "25mahash",
        "rank_scores": pd.DataFrame(rank_rows),
        "trend_scores": pd.DataFrame(trend_rows),
        "topk_a1": pd.DataFrame(topk_rows),
    }, ma_hose, ma_hnx


@pytest.fixture
def _artefact_25_ma_nap(monkeypatch):
    # [D150] `_artefact_mau` (đầu file) nạp MỘT LẦN cho CẢ MODULE (scope="module"), không nạp lại
    # trước mỗi test — nên fixture này phải KHÔI PHỤC đúng artefact cũ sau khi dùng xong, không
    # chỉ xoá trắng (`_xoa_artefact`), nếu không mọi test SAU test này trong cùng file sẽ không
    # còn artefact nào được nạp (lỗi "chưa nạp artefact" dây chuyền — đã gặp khi viết test này).
    artefact, ma_hose, ma_hnx = _artefact_25_ma()
    artefact_cu = rf._artefact_hien_hanh()
    rf.nap_artefact(artefact)
    san_theo_ma = {**{ma: "HOSE" for ma in ma_hose}, **{ma: "HNX" for ma in ma_hnx}}
    monkeypatch.setattr(cb, "_SAN_THEO_MA", san_theo_ma)
    monkeypatch.setattr(cb, "_NGANH_THEO_MA", {})
    monkeypatch.setattr(cb, "_CONG_TY_THEO_MA", {})
    yield ma_hose, ma_hnx
    rf.nap_artefact(artefact_cu)


def test_xep_hang_day_du_tra_dung_20_ma_hnx_du_hose_chiem_hang_dau(_artefact_25_ma_nap):
    ma_hose, ma_hnx = _artefact_25_ma_nap
    danh_sach = cb._xep_hang_day_du("2025-07-01", 5, "HNX", None, 20)
    assert len(danh_sach) == 20  # truoc D150 chi duoc 17 (3 vi tri dau da bi HOSE chiem trong top-20 chung)
    assert all(r["san"] == "HNX" for r in danh_sach)
    assert [r["ma"] for r in danh_sach] == ma_hnx[:20]  # dung 20 ma HNX diem cao nhat, dung thu tu
    assert [r["hang"] for r in danh_sach] == list(range(1, 21))


def test_hoi_top_20_hnx_qua_chatbot_tra_dung_20_ma(tmp_path, _artefact_25_ma_nap):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-07-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="20 mã HNX như sau."),
    ])
    ra = cb.tra_loi("top 20 mã cổ phiếu HNX ngày 2025-07-01", client=client, log_path=_log_path(tmp_path))
    danh_sach = ra["json_ham"]["danh_sach"]
    assert len(danh_sach) == 20
    assert all(r["san"] == "HNX" for r in danh_sach)


# --- D150: hai công cụ mới — gioi_thieu_he_thong, danh_sach_ma --------------------------------


def test_gioi_thieu_he_thong_tra_noi_dung_co_dinh():
    kq = cb.gioi_thieu_he_thong()
    assert "muc_tieu" in kq and "dau_vao" in kq and "dau_ra" in kq and "nang_luc_chatbot" in kq
    assert "canh_bao" in kq


def test_gioi_thieu_he_thong_khong_dung_thuat_ngu_chuyen_mon_khong_giai_thich():
    # [D160] Nguoi dung phan hoi: ban cu doc nhu tai lieu ky thuat (Top-K, ky han h, as-of...), mot
    # nguoi khong biet cac tu nay se khong hieu. Noi dung co dinh nay phai viet cho nguoi dung moi
    # hoan toan, KHONG dung thuat ngu chua giai thich.
    kq = cb.gioi_thieu_he_thong()
    toan_bo = " ".join(
        [kq["muc_tieu"], kq["dau_vao"], kq["dau_ra"], *kq["nang_luc_chatbot"], kq["canh_bao"]]
    ).lower()
    for thuat_ngu in ("top-k", "kỳ hạn h", "as-of", "đặc trưng"):
        assert thuat_ngu not in toan_bo




def test_cau_hoi_gioi_thieu_goi_dung_cong_cu_va_tra_loi(tmp_path):
    goi = _FakeFunctionCall("gioi_thieu_he_thong", {})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Hệ thống này giúp xếp hạng và lựa chọn cổ phiếu."),
    ])
    ra = cb.tra_loi("Hệ thống này để làm gì, giúp được gì?", client=client, log_path=_log_path(tmp_path))
    assert ra["dau_ra_hien_thi"] != msg.CAU_TU_CHOI
    assert "muc_tieu" in ra["json_ham"]


def test_danh_sach_ma_khong_loc_tra_toan_bo(_artefact_25_ma_nap):
    ma_hose, ma_hnx = _artefact_25_ma_nap
    kq = cb.danh_sach_ma()
    assert kq["so_luong"] == len(ma_hose) + len(ma_hnx)
    assert set(kq["ma"]) == set(ma_hose) | set(ma_hnx)


def test_danh_sach_ma_loc_theo_san(_artefact_25_ma_nap):
    ma_hose, ma_hnx = _artefact_25_ma_nap
    kq = cb.danh_sach_ma(san="HNX")
    assert kq["so_luong"] == len(ma_hnx)
    assert set(kq["ma"]) == set(ma_hnx)


def test_danh_sach_ma_llm_bia_so_lieu_roi_ve_bang_mau_khong_vo(tmp_path, _artefact_25_ma_nap):
    # [D153] Lap lai dung loi that nguoi dung gap: LLM goi danh_sach_ma, nhung cau tra loi luot hai
    # khong qua kiem tat dinh (vd bia them mot con so) -> phai roi ve bang_mau_tu_json("danh_sach_ma",
    # ...) MA KHONG VO (truoc D153, _BANG_MAU_THEO_HAM thieu "danh_sach_ma" -> KeyError that).
    goi = _FakeFunctionCall("danh_sach_ma", {"san": "HNX"})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Có 12345,6789 mã sàn HNX trong hệ thống, một con số bịa đặt."),
    ])
    ra = cb.tra_loi("Các mã HNX đang có là gì?", client=client, log_path=_log_path(tmp_path))
    assert ra["roi_ve_bang_mau"] is True
    assert "12345,6789" not in ra["dau_ra_hien_thi"]
    assert "sàn HNX" in ra["dau_ra_hien_thi"]


def test_gioi_thieu_he_thong_llm_khuyen_nghi_roi_ve_bang_mau_khong_vo(tmp_path):
    goi = _FakeFunctionCall("gioi_thieu_he_thong", {})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Bạn nên mua các mã này ngay."),
    ])
    ra = cb.tra_loi("Hệ thống này để làm gì?", client=client, log_path=_log_path(tmp_path))
    assert ra["roi_ve_bang_mau"] is True
    assert "nên mua" not in ra["dau_ra_hien_thi"]
    # [D160] gioi_thieu_he_thong khong gan voi ngay cu the (ngay_du_lieu=None) -> cau canh bao
    # truoc day in literal "(ngay du lieu: None)" khi roi ve bang mau du phong - loi hien thi that.
    assert "None" not in ra["dau_ra_hien_thi"]


def test_cau_hoi_liet_ke_ma_san_goi_dung_cong_cu(tmp_path, _artefact_25_ma_nap):
    goi = _FakeFunctionCall("danh_sach_ma", {"san": "HNX"})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Có 22 mã sàn HNX trong hệ thống."),
    ])
    ra = cb.tra_loi("Các mã HNX đang có trong hệ thống là gì?", client=client, log_path=_log_path(tmp_path))
    assert ra["dau_ra_hien_thi"] != msg.CAU_TU_CHOI
    assert ra["json_ham"]["so_luong"] == 22


# --- D155: khong de LLM tu doan san/nganh cho danh_sach_ma khi cau hoi goc khong khop chinh xac --


def test_danh_sach_ma_llm_tu_doan_nganh_khong_khop_cau_hoi_bi_ep_ve_khong_loc(tmp_path, _artefact_25_ma_nap):
    # Lap lai dung loi that nguoi dung bao cao: hoi "cac ma house" (go nham "HOSE"), LLM tu suy dien
    # (nghia tieng Anh "house" ~ nha o) va goi danh_sach_ma(nganh="Bat dong san") du cau hoi khong he
    # nhac ten nganh nao -> phai BI EP ve khong loc (ca hai None), tra toan bo danh sach, kem cau
    # thong bao ro rang "khong nhan dien duoc", khong duoc am tham tra ve ket qua sai nganh.
    ma_hose, ma_hnx = _artefact_25_ma_nap
    goi = _FakeFunctionCall("danh_sach_ma", {"nganh": "Bất động sản"})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Hệ thống hiện có các mã thuộc nhóm ngành Bất động sản như sau."),
    ])
    ra = cb.tra_loi("các mã house", client=client, log_path=_log_path(tmp_path))
    assert ra["loi_goi_ham"]["tham_so"]["san"] is None
    assert ra["loi_goi_ham"]["tham_so"]["nganh"] is None
    assert ra["json_ham"]["so_luong"] == len(ma_hose) + len(ma_hnx)
    assert msg.CAU_KHONG_NHAN_DIEN_LOC in ra["dau_ra_hien_thi"]


def test_danh_sach_ma_cau_hoi_khop_dung_san_khong_bi_coi_la_khong_nhan_dien(tmp_path, _artefact_25_ma_nap):
    # Doi chung: cau hoi goc nhac dung "HNX" -> khong bi gan co KHONG_NHAN_DIEN, hanh vi cu giu
    # nguyen (khong doi so voi test_cau_hoi_liet_ke_ma_san_goi_dung_cong_cu o tren).
    ma_hose, ma_hnx = _artefact_25_ma_nap
    goi = _FakeFunctionCall("danh_sach_ma", {"san": "HNX"})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Có mã sàn HNX trong hệ thống."),
    ])
    ra = cb.tra_loi("Các mã HNX đang có là gì?", client=client, log_path=_log_path(tmp_path))
    assert ra["loi_goi_ham"]["tham_so"]["san"] == "HNX"
    assert msg.CAU_KHONG_NHAN_DIEN_LOC not in ra["dau_ra_hien_thi"]


# --- D156: khong goi LLM luot hai cho danh_sach_ma khi khong nhan dien duoc, tranh LLM tu bia ----
# ten nganh/san khong co trong JSON (D155 da ep dung du lieu, nhung LLM luot hai van tu bia duoc).


def test_danh_sach_ma_khong_nhan_dien_khong_goi_llm_luot_hai_tranh_bia_nganh(tmp_path, _artefact_25_ma_nap):
    # Lap lai dung loi that nguoi dung bao cao SAU D155: hoi "cac ma housse" (go nham khac "HOSE"),
    # LLM luot mot van tu doan nganh="Bat dong san"; D155 da ep json_ham ve khong loc dung (san/nganh
    # None), nhung LLM luot hai VAN TU BIA "thuoc nhom nganh Bat dong san" (hallucination, khong bi
    # kiem_tat_dinh bat vi khong co so nao sai) -> nguoi dung van thay cau tra loi nhac "Bat dong
    # san" dù co kem cau canh bao. Chi mot phan hoi duoc cap cho _FakeClient: neu code van co goi
    # luot hai se loi IndexError (pop tren list rong), xac nhan code MOI khong goi luot hai nua.
    ma_hose, ma_hnx = _artefact_25_ma_nap
    goi = _FakeFunctionCall("danh_sach_ma", {"nganh": "Bất động sản"})
    client = _FakeClient([_FakeResponse(function_calls=[goi])])
    ra = cb.tra_loi("các mã housse", client=client, log_path=_log_path(tmp_path))
    assert ra["json_ham"]["san"] is None and ra["json_ham"]["nganh"] is None
    assert "Bất động sản" not in ra["dau_ra_hien_thi"]
    assert msg.CAU_KHONG_NHAN_DIEN_LOC in ra["dau_ra_hien_thi"]
    assert ra["roi_ve_bang_mau"] is True


def test_xep_hang_thanh_cong_va_dat_kiem_gan_canh_bao(tmp_path):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    kq_that = rf.xep_hang("2025-09-01", 5, 5)
    assert "loi" not in kq_that
    cau_dung = "Top 5 mã hạng cao nhất là " + ", ".join(r["ma"] for r in kq_that["danh_sach"]) + "."
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text=cau_dung),
    ])
    ra = cb.tra_loi("Top 5 mã ngày 1/9/2025 khung 5 phiên?", client=client, log_path=_log_path(tmp_path))
    assert ra["ket_qua_kiem"]["dat"], ra["ket_qua_kiem"]
    assert not ra["roi_ve_bang_mau"]
    assert cau_dung in ra["dau_ra_hien_thi"]
    assert "Không phải khuyến nghị" in ra["dau_ra_hien_thi"]
    assert kq_that["ngay_du_lieu"] in ra["dau_ra_hien_thi"]
    assert len(client.models.calls) == 2


def test_ngon_ngu_en_noi_chi_dan_ghi_de_vao_cuoi_system_prompt(tmp_path):
    """[MỚI] `ngon_ngu="en"` phải nối chỉ dẫn ghi đè ngôn ngữ vào CUỐI CÙNG nội dung system prompt
    (không phải một message hệ thống riêng thêm sau trong hội thoại) — vị trí này đáng tin cậy hơn
    để thắng chỉ dẫn "Viết câu trả lời bằng tiếng Việt" đã có sẵn trong SYSTEM_PROMPT gốc (phát
    hiện qua báo cáo người dùng: bản trước dùng message hệ thống phụ thêm sau, model vẫn trả lời
    tiếng Việt). Kiểm bằng cách đọc thẳng nội dung message đã gửi cho LLM (client giả lập ghi lại
    `calls`), không cần gọi API thật."""
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    kq_that = rf.xep_hang("2025-09-01", 5, 5)
    cau_dung_en = "The top 5 tickers by rank are " + ", ".join(r["ma"] for r in kq_that["danh_sach"]) + "."
    client = _FakeClient([_FakeResponse(function_calls=[goi]), _FakeResponse(text=cau_dung_en)])

    ra = cb.tra_loi("Top 5 mã ngày 1/9/2025 khung 5 phiên?", client=client, log_path=_log_path(tmp_path), ngon_ngu="en")

    assert not ra["roi_ve_bang_mau"], ra["ket_qua_kiem"]
    assert cau_dung_en in ra["dau_ra_hien_thi"]

    for goi_lam in client.models.calls:
        he_thong = goi_lam["messages"][0]
        assert he_thong["role"] == "system"
        assert he_thong["content"].rstrip().endswith("still applies.")
        assert "do not translate or alter them" in he_thong["content"].lower()
        assert "write your final" in he_thong["content"].lower()
        assert "english" in he_thong["content"].lower()


def test_ngon_ngu_mac_dinh_vi_khong_co_chi_dan_tieng_anh(tmp_path):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    kq_that = rf.xep_hang("2025-09-01", 5, 5)
    cau_dung = "Top 5 mã hạng cao nhất là " + ", ".join(r["ma"] for r in kq_that["danh_sach"]) + "."
    client = _FakeClient([_FakeResponse(function_calls=[goi]), _FakeResponse(text=cau_dung)])

    cb.tra_loi("Top 5 mã ngày 1/9/2025 khung 5 phiên?", client=client, log_path=_log_path(tmp_path))

    for goi_lam in client.models.calls:
        assert "LANGUAGE OVERRIDE" not in goi_lam["messages"][0]["content"]


def test_xep_hang_llm_bia_so_lieu_roi_ve_bang_mau(tmp_path):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Mã đứng đầu có điểm xếp hạng 999,9999, một con số bịa đặt."),
    ])
    ra = cb.tra_loi("Top 5 mã ngày 1/9/2025 khung 5 phiên?", client=client, log_path=_log_path(tmp_path))
    assert not ra["ket_qua_kiem"]["dat"]
    assert ra["roi_ve_bang_mau"] is True
    assert "999,9999" not in ra["dau_ra_hien_thi"]  # bang mau dung thang tu JSON, khong con cau bia


def test_xep_hang_llm_khuyen_nghi_roi_ve_bang_mau(tmp_path):
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Bạn nên mua các mã này ngay."),
    ])
    ra = cb.tra_loi("Top 5 mã ngày 1/9/2025 khung 5 phiên?", client=client, log_path=_log_path(tmp_path))
    assert ra["roi_ve_bang_mau"] is True
    assert "nên mua" not in ra["dau_ra_hien_thi"].lower()


# --- Nhánh RAG: chỉ kiểm cụm từ chặn, không gắn câu cảnh báo "ngày dữ liệu" ----------------------


def test_rag_thanh_cong_khong_gan_canh_bao_ngay_du_lieu(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "tra_cuu_phuong_phap", lambda cau_hoi, top_k=3: [
        {"source": "3_4_universe.md", "section": "Universe mỗi ngày", "text": "Universe lấy 150 mã thanh khoản cao nhất mỗi ngày."}
    ])
    goi = _FakeFunctionCall("tra_cuu_phuong_phap", {"cau_hoi": "Universe lấy bao nhiêu mã mỗi ngày?"})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Universe lấy 150 mã có thanh khoản cao nhất mỗi ngày."),
    ])
    ra = cb.tra_loi("Universe lấy bao nhiêu mã mỗi ngày?", client=client, log_path=_log_path(tmp_path))
    assert ra["ket_qua_kiem"]["dat"]
    assert "ngày dữ liệu" not in ra["dau_ra_hien_thi"].lower()


def test_loi_llm_luot_hai_roi_ve_bang_mau_thay_vi_vo_giua_chung(tmp_path):
    # D141: luot hai loi (vd 400 "Tool choice is none, but model called a tool" tu Groq) khong
    # duoc lam vo tra_loi(), phai roi ve nhanh du phong giong khi kiem tat dinh that bai.
    goi = _FakeFunctionCall("xep_hang", {"ngay": "2025-09-01", "h": 5, "K": 5})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        RuntimeError('BadRequestError: Tool choice is none, but model called a tool'),
    ])
    ra = cb.tra_loi("Top 5 mã ngày 1/9/2025 khung 5 phiên?", client=client, log_path=_log_path(tmp_path))
    assert ra["tra_loi_llm"] == ""
    assert ra["ket_qua_kiem"]["dat"] is False
    assert ra["roi_ve_bang_mau"] is True
    assert ra["dau_ra_hien_thi"]  # co noi dung thay the, khong rong/khong loi tho


def test_loi_llm_luot_hai_rag_cung_roi_ve_bang_mau_khong_hien_thi_rong(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "tra_cuu_phuong_phap", lambda cau_hoi, top_k=3: [
        {"source": "x.md", "section": "y", "text": "nội dung gốc"}
    ])
    goi = _FakeFunctionCall("tra_cuu_phuong_phap", {"cau_hoi": "abc"})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        RuntimeError("loi API bat ky o luot hai"),
    ])
    ra = cb.tra_loi("abc", client=client, log_path=_log_path(tmp_path))
    assert ra["roi_ve_bang_mau"] is True
    assert ra["dau_ra_hien_thi"].strip() != ""
    assert "nội dung gốc" in ra["dau_ra_hien_thi"]


def test_rag_khong_tim_thay_doan_lien_quan(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "tra_cuu_phuong_phap", lambda cau_hoi, top_k=3: [])
    goi = _FakeFunctionCall("tra_cuu_phuong_phap", {"cau_hoi": "Một câu hỏi không liên quan gì"})
    client = _FakeClient([_FakeResponse(function_calls=[goi])])
    ra = cb.tra_loi("Một câu hỏi không liên quan gì", client=client, log_path=_log_path(tmp_path))
    assert ra["dau_ra_hien_thi"] == msg.CAU_RAG_KHONG_TIM_THAY
    assert len(client.models.calls) == 1


def test_rag_llm_khuyen_nghi_roi_ve_doan_truy_xuat_tho(tmp_path, monkeypatch):
    monkeypatch.setattr(cb, "tra_cuu_phuong_phap", lambda cau_hoi, top_k=3: [
        {"source": "x.md", "section": "y", "text": "nội dung gốc"}
    ])
    goi = _FakeFunctionCall("tra_cuu_phuong_phap", {"cau_hoi": "abc"})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Bạn nên mua mã này."),
    ])
    ra = cb.tra_loi("abc", client=client, log_path=_log_path(tmp_path))
    assert ra["roi_ve_bang_mau"] is True
    assert "nội dung gốc" in ra["dau_ra_hien_thi"]
    assert "nên mua" not in ra["dau_ra_hien_thi"].lower()


# --- D138: dọn tham chiếu nội bộ (mã quyết định, ngày, nhãn bước, tên file, tên công cụ) ---------


def test_don_tham_chieu_noi_bo_bo_ma_quyet_dinh_va_ngay():
    van_ban = "Tuy nhiên, từ D43 (26/10/2026) cấu trúc đa tầng đã bị loại bỏ."
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    assert "D43" not in ra
    assert "26/10/2026" not in ra
    assert "cấu trúc đa tầng đã bị loại bỏ" in ra


def test_don_tham_chieu_noi_bo_giu_ten_mo_hinh_doi_chung_d0_d1_d2():
    van_ban = "T2 trùng đối chứng lớp đa số D0, ngẫu nhiên D2 đạt 0,33, BSS so với tần suất lớp D1 dương."
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    assert "D0" in ra and "D1" in ra and "D2" in ra
    assert ra == van_ban


def test_don_tham_chieu_noi_bo_giu_ngoac_chua_d0_nhung_bo_ngoac_chua_d43():
    giu = "H3 (so với dự báo lớp đa số D0 theo kiểm định giao-hợp): p-giá trị lớn nhất là 1,0000."
    assert cb._don_tham_chieu_noi_bo(giu) == giu
    bo = cb._don_tham_chieu_noi_bo("Kết luận giữ nguyên (xem D43) sau đó.")
    assert "D43" not in bo and "Kết luận giữ nguyên" in bo


def test_don_tham_chieu_noi_bo_van_bo_ma_d10_tro_len_canh_d0():
    ra = cb._don_tham_chieu_noi_bo("Theo kết quả từ D10, D12 và D43, đối chứng D0 vẫn giữ nguyên.")
    for ma in ("D10", "D12", "D43"):
        assert ma not in ra
    assert "D0" in ra
    # Chuỗi mã nối dấu phẩy: D0 đứng sau mã nội bộ vẫn không bị nuốt.
    ra2 = cb._don_tham_chieu_noi_bo("Kết quả (D63, D0) khớp.")
    assert "D63" not in ra2


def test_don_tham_chieu_noi_bo_khong_lam_mat_d0_trong_noi_dung_rag_that():
    from pathlib import Path

    docs = Path(__file__).resolve().parents[1] / "docs"
    chunks = [c for c in cb.rag.load_corpus(docs) if c["source"].startswith("4_4_den_4_14")]
    goc = "\n".join(c["text"] for c in chunks)
    sach = cb._don_tham_chieu_noi_bo(goc)
    for ten in ("D0", "D1", "D2"):
        assert goc.count(ten) == sach.count(ten) > 0, ten


def test_don_tham_chieu_noi_bo_bo_ngoac_chua_ma_quyet_dinh():
    van_ban = "Trong các phiên bản trước (trước D66) có một kiến trúc khác."
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    assert "D66" not in ra
    assert "(" not in ra and ")" not in ra


def test_don_tham_chieu_noi_bo_bo_dan_nhap_ten_file_khong_co_backtick():
    # Trường hợp người dùng báo: LLM tự bịa câu dẫn nguồn với tên file KHÔNG có backtick.
    van_ban = (
        "Theo tài liệu kiểm tra rò rỉ (3_13_kiem_tra_leakage_tang_xu_huong.md) hiện tại mô hình "
        "xếp hạng không sử dụng kiến trúc nhiều tầng nối tiếp nhau."
    )
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    assert "3_13_kiem_tra_leakage_tang_xu_huong.md" not in ra
    assert "Theo tài liệu" not in ra
    assert ra.startswith("hiện tại mô hình xếp hạng không sử dụng kiến trúc nhiều tầng nối tiếp nhau")


def test_don_tham_chieu_noi_bo_khong_an_mat_noi_dung_that_khi_khong_co_diem_neo():
    # Không có ngoặc, không có tên hàm đã biết, không có dấu phẩy gần đó trong vòng 80 ký tự —
    # phải bỏ sót cụm dẫn nhập còn hơn ăn mất nội dung thật phía sau.
    van_ban = "Theo tài liệu tra_cuu_phuong_phap mô hình xếp hạng dùng cấu trúc song song."
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    assert "tra_cuu_phuong_phap" not in ra
    assert "mô hình xếp hạng dùng cấu trúc song song" in ra


def test_don_tham_chieu_noi_bo_ho_tro_nhieu_dinh_dang_ngay():
    for ngay in ("26/10/2026", "26-10-2026", "26.10.2026"):
        van_ban = f"Tuy nhiên, từ D43 ({ngay}) cấu trúc đa tầng đã bị loại bỏ."
        ra = cb._don_tham_chieu_noi_bo(van_ban)
        assert ngay not in ra
        assert "D43" not in ra
        assert "cấu trúc đa tầng đã bị loại bỏ" in ra


def test_don_tham_chieu_noi_bo_bo_ngoac_vuong_toan_phan_chua_ten_file():
    # Trường hợp người dùng báo: LLM tự trích dẫn bằng ngoặc 【 】 (không phải dấu ngoặc thường).
    van_ban = (
        "Không áp dụng tầng nối tiếp (Xem phần không áp dụng của kiểm tra xếp tầng trong tài liệu "
        "【3_13_kiem_tra_leakage_tang_xu_huong.md - 3. Kiểm tra xếp tầng: không áp dụng】.)"
    )
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    assert "3_13_kiem_tra_leakage_tang_xu_huong.md" not in ra
    assert "【" not in ra and "】" not in ra


def test_don_tham_chieu_noi_bo_bo_nhan_buoc_muc_giai_doan_cap():
    van_ban = "Xem mục 5.7, bước 4.13, Giai đoạn 4, và Cấp 1 để biết chi tiết."
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    for nhan in ("mục 5.7", "bước 4.13", "Giai đoạn 4", "Cấp 1"):
        assert nhan not in ra


def test_don_tham_chieu_noi_bo_bo_ten_file_noi_bo():
    van_ban = "Xem thêm `rq_gia_thuyet.md` và `decision_log.md` để biết thêm."
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    assert "rq_gia_thuyet.md" not in ra
    assert "decision_log.md" not in ra


def test_don_tham_chieu_noi_bo_bo_dan_nhap_ten_cong_cu():
    van_ban = "Theo tài liệu tra_cuu_phuong_phap mô hình xếp hạng dùng cấu trúc song song."
    ra = cb._don_tham_chieu_noi_bo(van_ban)
    assert "tra_cuu_phuong_phap" not in ra
    assert ra.startswith("mô hình xếp hạng dùng cấu trúc song song")


def test_dinh_dang_rag_khong_con_nhan_ten_file_muc():
    doan = [{"source": "3_4_universe.md", "section": "Universe mỗi ngày", "text": "Universe lấy 150 mã mỗi ngày."}]
    ra = cb._dinh_dang_rag(doan)
    assert "3_4_universe.md" not in ra
    assert "Universe mỗi ngày" not in ra or "Universe lấy 150 mã mỗi ngày." in ra
    assert "Universe lấy 150 mã mỗi ngày." in ra


def test_rag_thanh_cong_khong_con_tham_chieu_noi_bo_trong_dau_ra(tmp_path, monkeypatch):
    # Nguồn RAG có tham chiếu nội bộ thật (D-code, ngày, tên file) — xác nhận dau_ra_hien_thi
    # KHÔNG còn chứa chúng, kể cả khi LLM lặp lại nguyên văn nguồn trong câu trả lời của nó.
    monkeypatch.setattr(cb, "tra_cuu_phuong_phap", lambda cau_hoi, top_k=3: [
        {
            "source": "3_4_universe.md",
            "section": "Universe",
            "text": "Từ D43 (26/10/2026), xem thêm `decision_log.md`, universe lấy 150 mã mỗi ngày.",
        }
    ])
    goi = _FakeFunctionCall("tra_cuu_phuong_phap", {"cau_hoi": "Universe lấy bao nhiêu mã?"})
    client = _FakeClient([
        _FakeResponse(function_calls=[goi]),
        _FakeResponse(text="Từ D43 (26/10/2026), universe lấy 150 mã mỗi ngày."),
    ])
    ra = cb.tra_loi("Universe lấy bao nhiêu mã?", client=client, log_path=_log_path(tmp_path))
    assert ra["ket_qua_kiem"]["dat"]
    dau_ra = ra["dau_ra_hien_thi"]
    assert "D43" not in dau_ra
    assert "26/10/2026" not in dau_ra
    assert "decision_log.md" not in dau_ra
    assert "150 mã" in dau_ra


# --- Bước 7: ghi log JSONL -----------------------------------------------------------------


def test_ghi_log_mot_dong_moi_luot(tmp_path):
    log_path = _log_path(tmp_path)
    client1 = _FakeClient([_FakeResponse(function_calls=[])])
    client2 = _FakeClient([_FakeResponse(function_calls=[])])
    cb.tra_loi("câu 1", client=client1, log_path=log_path)
    cb.tra_loi("câu 2", client=client2, log_path=log_path)
    dong = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(dong) == 2
    import json
    d0 = json.loads(dong[0])
    assert set(d0.keys()) == {
        "cau_hoi", "loi_goi_ham", "json_ham", "tra_loi_llm", "ket_qua_kiem",
        "dau_ra_hien_thi", "phien_ban_llm", "roi_ve_bang_mau",
    }
    assert d0["phien_ban_llm"] == cb.TEN_MODEL


# --- Vá định tuyến bản live: ngày gần nhất + phạm vi RAG gồm H1-H4/D0-D2/SHAP/DSR/PBO --------


def test_khai_bao_cong_cu_va_prompt_co_moc_ngay_va_pham_vi_rag_kiem_dinh():
    """Đảm bảo LLM biết mốc cuối giai đoạn test cho 'ngày gần nhất' và biết tra_cuu_phuong_phap
    phục vụ cả DSR/PBO, H1-H4, D0-D2, SHAP, RQ3 (tránh từ chối nhầm như phát hiện khi test live)."""
    assert rf.TEST_START in cb.SYSTEM_PROMPT
    assert rf.TEST_END in cb.SYSTEM_PROMPT
    for tu_khoa in ("DSR", "PBO", "SHAP", "D0", "H1"):
        assert tu_khoa in cb.SYSTEM_PROMPT

    cong_cu = {c["function"]["name"]: c["function"] for c in cb._khai_bao_cong_cu()}
    assert rf.TEST_END in cong_cu["xep_hang"]["parameters"]["properties"]["ngay"]["description"]
    assert rf.TEST_END in cong_cu["xu_huong"]["parameters"]["properties"]["ngay"]["description"]

    mo_ta_rag = cong_cu["tra_cuu_phuong_phap"]["description"]
    assert "khác với số liệu xếp hạng/xu hướng/kết quả" not in mo_ta_rag
    for tu_khoa in ("DSR", "PBO", "SHAP", "D0", "H1", "RQ3"):
        assert tu_khoa in mo_ta_rag


def test_rag_that_giu_nguyen_so_dsr_pbo_va_h3_d0_sau_khi_don():
    """Xác nhận đường đi RAG thật + bộ dọn tham chiếu giữ đủ số DSR/PBO và tên D0/H3 cho LLM."""
    cb._INDEX_RAG = None
    kq_dsr = cb._dinh_dang_rag(cb.tra_cuu_phuong_phap("Kết quả DSR và PBO của mô hình L1 và A1 là bao nhiêu?"))
    assert "0,156" in kq_dsr and "0,486" in kq_dsr

    kq_h3 = cb._dinh_dang_rag(
        cb.tra_cuu_phuong_phap("Kết quả kiểm định giả thuyết H3 so với mô hình đối chứng D0 như thế nào?")
    )
    assert "H3" in kq_h3 and "D0" in kq_h3

