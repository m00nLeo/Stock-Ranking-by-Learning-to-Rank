"""Test cho `vnrank/api/app.py` (lớp HTTP mỏng, `ke_hoach_trien_khai_web_demo.md`): dùng DỮ LIỆU
MẪU GIẢ (`VNRANK_DU_LIEU_MAU=1`, tức `read_functions.tao_du_lieu_mau`) và CLIENT GIẢ LẬP cho
chatbot — không gọi API Groq thật, cùng quy ước `test_chatbot.py` (chỉ `scripts/chay_40_cau_that.py`
mới chạy thật). Không kiểm tra lại logic ba hàm đọc/chatbot (đã có `test_read_functions.py`/
`test_chatbot.py`) — chỉ kiểm lớp bọc HTTP: định tuyến, tham số, mã trạng thái, hợp đồng JSON.
"""

from __future__ import annotations

import itertools
import json
import os

import pytest
from fastapi.testclient import TestClient

from vnrank.api import app as api_app
from vnrank.system import read_functions as rf

_ID_HAM = itertools.count()


class _FakeFunctionCallFn:
    def __init__(self, name, args):
        self.name = name
        self.arguments = json.dumps(args, ensure_ascii=False)


class _FakeFunctionCall:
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

    def create(self, model, messages, tools=None, tool_choice=None, temperature=0):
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


@pytest.fixture(scope="module")
def client():
    os.environ["VNRANK_DU_LIEU_MAU"] = "1"
    with TestClient(api_app.app) as c:
        yield c
    rf._xoa_artefact()
    del os.environ["VNRANK_DU_LIEU_MAU"]
    api_app.set_chatbot_client_for_tests(None)


@pytest.fixture(autouse=True)
def _reset_chatbot_override():
    yield
    api_app.set_chatbot_client_for_tests(None)


# --- /meta ---------------------------------------------------------------------------------


def test_meta_tra_ve_phien_ban_va_canh_bao_phap_ly(client):
    r = client.get("/meta")
    assert r.status_code == 200
    body = r.json()
    assert body["tu_ngay"] and body["den_ngay"]
    assert "Không phải khuyến nghị mua, bán hay nắm giữ chứng khoán" in body["canh_bao"]
    assert "mock" in body["nguon_du_lieu"].lower()


# --- /xep_hang -------------------------------------------------------------------------------


def _ngay_hop_le(client, h="5"):
    r = client.get("/ngay_hop_le", params={"h": h})
    assert r.status_code == 200
    return r.json()["ngay"]


def test_ngay_hop_le_tra_ve_danh_sach_khong_rong(client):
    ngay = _ngay_hop_le(client, "5")
    assert len(ngay) > 0
    assert ngay == sorted(ngay)


def test_ngay_hop_le_h_sai_tra_loi(client):
    r = client.get("/ngay_hop_le", params={"h": "7"})
    assert r.status_code == 200
    assert "loi" in r.json()


def test_xep_hang_thanh_cong(client):
    ngay = _ngay_hop_le(client, "5")[-1]
    r = client.get("/xep_hang", params={"ngay": ngay, "h": "5", "K": "10"})
    assert r.status_code == 200
    body = r.json()
    assert body["cau_hinh"] == "A1"
    assert body["K"] == 10
    assert len(body["danh_sach"]) == 10
    hangs = [d["hang"] for d in body["danh_sach"]]
    assert hangs == sorted(hangs)


def test_xep_hang_h_sai_tra_loi_khong_ma_so(client):
    ngay = _ngay_hop_le(client, "5")[-1]
    r = client.get("/xep_hang", params={"ngay": ngay, "h": "7", "K": "10"})
    assert r.status_code == 200  # không có mã lỗi số, đúng hợp đồng mục 7
    assert r.json() == {"loi": "h phải thuộc {5, 10, 21}"}


def test_xep_hang_ngay_ngoai_test_tra_loi(client):
    r = client.get("/xep_hang", params={"ngay": "1999-01-01", "h": "5", "K": "10"})
    assert r.status_code == 200
    assert "loi" in r.json()


# --- /xu_huong -------------------------------------------------------------------------------


def test_xu_huong_thanh_cong(client):
    ngay = _ngay_hop_le(client, "5")[-1]
    xh = client.get("/xep_hang", params={"ngay": ngay, "h": "5", "K": "5"}).json()
    ma = xh["danh_sach"][0]["ma"]
    r = client.get("/xu_huong", params={"ma": ma, "ngay": ngay, "h": "5"})
    assert r.status_code == 200
    body = r.json()
    assert body["ma"] == ma
    assert body["diem_xu_huong"] == pytest.approx(body["p_tang"] - body["p_giam"])


def test_xu_huong_ma_khong_ton_tai_tra_loi(client):
    ngay = _ngay_hop_le(client, "5")[-1]
    r = client.get("/xu_huong", params={"ma": "ZZZ_KHONG_TON_TAI", "ngay": ngay, "h": "5"})
    assert r.status_code == 200
    assert "loi" in r.json()


# --- /ket_qua --------------------------------------------------------------------------------


def test_ket_qua_thanh_cong(client):
    r = client.get("/ket_qua", params={"h": "5", "K": "10", "muc_chi_phi": "cơ sở"})
    assert r.status_code == 200
    body = r.json()
    assert {row["cau_hinh"] for row in body["bang"]} >= {"A1", "B0"}


def test_ket_qua_muc_chi_phi_sai_tra_loi(client):
    r = client.get("/ket_qua", params={"h": "5", "K": "10", "muc_chi_phi": "cao_vo_ly"})
    assert r.status_code == 200
    assert "loi" in r.json()


# --- /danh_sach_ma ---------------------------------------------------------------------------


def test_danh_sach_ma_khong_loc(client):
    r = client.get("/danh_sach_ma")
    assert r.status_code == 200
    body = r.json()
    assert body["so_luong"] == len(body["ma"]) > 0


def test_danh_sach_ma_loc_theo_san(client):
    r = client.get("/danh_sach_ma", params={"san": "HNX"})
    assert r.status_code == 200
    assert r.json()["san"] == "HNX"


def test_danh_sach_ma_cong_ty_khong_loc(client):
    r = client.get("/danh_sach_ma_cong_ty")
    assert r.status_code == 200
    body = r.json()
    assert body["so_luong"] == len(body["danh_sach"]) > 0
    assert set(body["danh_sach"][0].keys()) == {"ma", "cong_ty", "nganh"}


def test_danh_sach_ma_cong_ty_loc_theo_san(client):
    r = client.get("/danh_sach_ma_cong_ty", params={"san": "HOSE"})
    assert r.status_code == 200
    assert r.json()["san"] == "HOSE"


# --- /danh_sach_ma_cong_ty_tai_ngay (mo rong rieng cua lop web, khong thuoc hop dong goc) ---


def test_danh_sach_ma_cong_ty_tai_ngay_thanh_cong(client):
    ngay = _ngay_hop_le(client, "5")[-1]
    r = client.get("/danh_sach_ma_cong_ty_tai_ngay", params={"ngay": ngay, "h": "5"})
    assert r.status_code == 200
    body = r.json()
    assert body["so_luong"] == len(body["danh_sach"]) > 0
    assert set(body["danh_sach"][0].keys()) == {"ma", "cong_ty"}
    # Vũ trụ U_t phải chứa cả danh sách top-K đã xếp hạng của cùng ngày/h (cùng một nguồn rank_scores).
    xh = client.get("/xep_hang", params={"ngay": ngay, "h": "5", "K": "5"}).json()
    ma_xep_hang = {d["ma"] for d in xh["danh_sach"]}
    ma_tai_ngay = {d["ma"] for d in body["danh_sach"]}
    assert ma_xep_hang <= ma_tai_ngay


def test_danh_sach_ma_cong_ty_tai_ngay_h_sai_tra_loi(client):
    ngay = _ngay_hop_le(client, "5")[-1]
    r = client.get("/danh_sach_ma_cong_ty_tai_ngay", params={"ngay": ngay, "h": "7"})
    assert r.status_code == 200
    assert "loi" in r.json()


def test_danh_sach_ma_cong_ty_tai_ngay_ngoai_test_tra_loi(client):
    r = client.get("/danh_sach_ma_cong_ty_tai_ngay", params={"ngay": "1999-01-01", "h": "5"})
    assert r.status_code == 200
    assert "loi" in r.json()


# --- /gia (mo rong rieng cua lop web, khong thuoc hop dong goc) -----------------------------


def test_gia_tra_loi_khi_artefact_mau_khong_co_bang_gia(client):
    r = client.get("/gia", params={"ma": "AAA"})
    assert r.status_code == 200
    assert "loi" in r.json()


# --- /chatbot ----------------------------------------------------------------------------------


def test_chatbot_cau_rong(client):
    r = client.post("/chatbot", json={"cau_hoi": "   "})
    assert r.status_code == 200
    assert "Nhập một câu hỏi" in r.json()["tra_loi"]


def test_chatbot_thieu_groq_api_key(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    r = client.post("/chatbot", json={"cau_hoi": "Top 10 mã ngày nào đó"})
    assert r.status_code == 200
    assert "GROQ_API_KEY" in r.json()["tra_loi"]


def test_chatbot_khong_goi_ham_tra_cau_tu_choi(client):
    fake = _FakeClient([_FakeResponse(function_calls=[], text="(không nên hiển thị)")])
    api_app.set_chatbot_client_for_tests(fake)
    r = client.post("/chatbot", json={"cau_hoi": "Lãi suất tiết kiệm hiện nay là bao nhiêu?"})
    assert r.status_code == 200
    body = r.json()
    assert "ngoài phạm vi hệ thống" in body["tra_loi"]
    assert body["roi_ve_bang_mau"] is False


def test_chatbot_goi_ham_thanh_cong_gan_canh_bao(client):
    ngay = _ngay_hop_le(client, "5")[-1]
    goi = _FakeFunctionCall("xep_hang", {"ngay": ngay, "h": 5, "K": 5})
    fake = _FakeClient(
        [
            _FakeResponse(function_calls=[goi]),
            _FakeResponse(text=f"Top 5 mã ngày {ngay} gồm một vài mã theo điểm xếp hạng."),
        ]
    )
    api_app.set_chatbot_client_for_tests(fake)
    r = client.post("/chatbot", json={"cau_hoi": f"Top 5 mã ngày {ngay} khung 5 phiên?"})
    assert r.status_code == 200
    body = r.json()
    assert "Không phải khuyến nghị mua, bán hay nắm giữ chứng khoán" in body["tra_loi"]


# --- /chatbot ngon_ngu="en" (mo rong rieng cua lop web, khong thuoc hop dong goc) ------------


def test_chatbot_tra_loi_tieng_anh_khi_chon_ngon_ngu_en(client):
    ngay = _ngay_hop_le(client, "5")[-1]
    xh = client.get("/xep_hang", params={"ngay": ngay, "h": "5", "K": "5"}).json()
    danh_sach_ma = [d["ma"] for d in xh["danh_sach"]]
    cau_tra_loi_en = "The top tickers in order are " + ", ".join(danh_sach_ma) + "."
    goi = _FakeFunctionCall("xep_hang", {"ngay": ngay, "h": 5, "K": 5})
    fake = _FakeClient([_FakeResponse(function_calls=[goi]), _FakeResponse(text=cau_tra_loi_en)])
    api_app.set_chatbot_client_for_tests(fake)
    r = client.post("/chatbot", json={"cau_hoi": f"Top 5 mã ngày {ngay} khung 5 phiên?", "ngon_ngu": "en"})
    assert r.status_code == 200
    body = r.json()
    # roi_ve_bang_mau=False nghĩa là câu trả lời tiếng Anh của LLM đã qua được kiểm tất định (số/mã
    # vẫn khớp JSON thật dù văn xuôi là tiếng Anh), không rơi về bảng mẫu tiếng Việt dự phòng.
    assert body["roi_ve_bang_mau"] is False
    assert "top tickers in order are" in body["tra_loi"].lower()
    for ma in danh_sach_ma:
        assert ma in body["tra_loi"]


def test_chatbot_ngon_ngu_khong_hop_le_roi_ve_vi(client):
    r = client.post("/chatbot", json={"cau_hoi": "   ", "ngon_ngu": "fr"})
    assert r.status_code == 200
    assert "Nhập một câu hỏi" in r.json()["tra_loi"]
