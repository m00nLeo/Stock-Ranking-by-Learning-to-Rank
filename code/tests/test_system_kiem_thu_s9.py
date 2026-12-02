"""Kiểm thử hệ thống (S9, `dac_ta_he_thong_minh_hoa.md` mục 11). Ba kiểm H1-H3 ở đây là KÝ HIỆU
KIỂM THỬ HỆ THỐNG, khác với bốn giả thuyết nghiên cứu H1-H4 của bước 5.4 (chương Thực nghiệm).

- H1 (as-of): với các ngày hỏi lệch khỏi lưới ngày quyết định, `xep_hang`/`xu_huong` luôn trả
  `ngay_du_lieu <= ngay` đã hỏi (point-in-time, `system_architecture.md` mục 4). Dùng dữ liệu tổng
  hợp nhỏ, cùng cách cô lập của `test_artifact_loader.py` (không đọc dữ liệu thật của dự án).
- H2 (tái lập): cùng đầu vào (artefact cố định, cùng tham số) chạy hai lần cho đúng cùng đầu ra.
- H3 (khớp nghiên cứu): bảng `test_results` mà `ket_qua()` phục vụ (snapshot đã đóng băng ở
  `system_results_s8.csv`, D114) khớp TUYỆT ĐỐI với số liệu nghiên cứu gốc đã đóng băng ở 4.4
  (Rank IC của L1, h=5) và 4.13 (precision@K của A1, h=5) — đọc trực tiếp ba file CSV thật trong
  `code/data/processed/`, không tính lại gì."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import pandas as pd
import yaml

from vnrank.features.feature_registry import FEATURE_COLUMNS
from vnrank.system import read_functions as rf
from vnrank.system.artifact_loader import build_real_artifact, write_manifest

CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = CODE_ROOT / "data" / "processed"

SYMBOLS = ["AAA", "AAM", "ABC"]
N_DAYS = 80
HORIZON = 5


def _write_config(tmp_path, test_start, test_end) -> Path:
    cfg = {
        "seed": 42,
        "horizons": [HORIZON],
        "data_split": {
            "test_start": test_start,
            "test_end": test_end,
            "refit_frequency_sessions": 10,
            "early_stopping_fraction_gbdt": 0.2,
        },
        "model_grid": {
            "gbdt_common": {
                "learning_rate": 0.1,
                "max_trees": 30,
                "early_stopping_rounds": 5,
                "subsample_row": 0.8,
                "subsample_col": 0.8,
            }
        },
        "trend_integration": {"top_M": 2, "K": 1, "K_sensitivity": [2]},
        "costs": {"c_rt_sensitivity": [0.0030, 0.0120]},
    }
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True)
    return config_path


def _zero_features_row(date, symbol) -> dict:
    row = {"date": date, "symbol": symbol}
    for col in FEATURE_COLUMNS:
        row[col] = 0.0
    return row


def _write_dataset(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=N_DAYS)
    train_end_idx = N_DAYS // 2

    feat_rows = [_zero_features_row(d, s) for d in dates for s in SYMBOLS]
    pd.DataFrame(feat_rows).to_csv(tmp_path / "features_daily.csv", index=False)

    rng = random.Random(42)
    label_rows = []
    for d in dates:
        for s in SYMBOLS:
            bias = {"AAA": 1, "AAM": 0, "ABC": -1}[s]
            label_rows.append({
                "date": d, "symbol": s, "h": HORIZON,
                "relevance": 2 + bias, "r": 0.01 * bias, "r_excess": 0.01 * bias,
                "exit_date_resolved": d + pd.Timedelta(days=1),
                "y": bias, "t1": d + pd.Timedelta(days=1),
            })
    pd.DataFrame(label_rows).to_csv(tmp_path / "labels_daily.csv", index=False)

    splits = pd.DataFrame({"date": dates})
    splits["split"] = ["train" if i < train_end_idx else "test" for i in range(N_DAYS)]
    splits.to_csv(tmp_path / "splits_daily.csv", index=False)

    universe = pd.DataFrame([{"date": d, "symbol": s} for d in dates for s in SYMBOLS])
    universe.to_csv(tmp_path / "universe_daily.csv", index=False)

    frozen_rows = [
        {"nhom": "ranking_lambdarank", "family": "L1_lambdarank", "h": HORIZON,
         "chon_tren_validation": "{'num_leaves': 15, 'min_data_in_leaf': 2}"},
        {"nhom": "trend_classifier", "family": "T2_lightgbm", "h": HORIZON,
         "chon_tren_validation": "{'num_leaves': 15, 'min_data_in_leaf': 2}"},
    ]
    pd.DataFrame(frozen_rows).to_csv(tmp_path / "frozen_configurations_4_7.csv", index=False)

    config_path = _write_config(tmp_path, str(dates[train_end_idx]), str(dates[-1]))
    return config_path


def _gia_lap_momentum_scores(monkeypatch, dates) -> None:
    import vnrank.system.artifact_loader as al

    fake = pd.DataFrame(
        [{"date": d, "symbol": s, "score": v}
         for d in dates for s, v in [("AAA", 2.0), ("AAM", 1.0), ("ABC", 0.0)]]
    )
    monkeypatch.setattr(al, "momentum_test_scores", lambda: fake)


def _dung_artefact(tmp_path, monkeypatch):
    config_path = _write_dataset(tmp_path)
    write_manifest(config_path, tmp_path)
    dates = pd.bdate_range("2024-01-01", periods=N_DAYS)
    _gia_lap_momentum_scores(monkeypatch, dates)
    return build_real_artifact(config_path, tmp_path)


# --- H1: as-of, không vượt quá ngày hỏi -----------------------------------------------------


def test_h1_as_of_xep_hang_xu_huong_khong_vuot_qua_ngay_hoi(tmp_path, monkeypatch):
    artefact = _dung_artefact(tmp_path, monkeypatch)
    rf.nap_artefact(artefact)

    luoi = rf._luoi_ngay(artefact, HORIZON)
    assert len(luoi) >= 20, "lưới ngày quyết định phải đủ 20 ngày để lấy mẫu ngẫu nhiên"

    rng = random.Random(1)
    mau = rng.sample(luoi, 20)
    vi_pham = []
    for ngay_luoi in mau:
        # Hỏi lệch 1 ngày lịch so với đúng ngày trong lưới, ép hàm đọc phải tìm "ngày gần nhất <=".
        ngay_hoi = (pd.Timestamp(ngay_luoi) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        kq_xep_hang = rf.xep_hang(ngay_hoi, HORIZON, 1)
        if "loi" not in kq_xep_hang and kq_xep_hang["ngay_du_lieu"] > ngay_hoi:
            vi_pham.append(("xep_hang", ngay_hoi, kq_xep_hang["ngay_du_lieu"]))

        ma_mau = artefact["topk_a1"].iloc[0]["ma"]
        kq_xu_huong = rf.xu_huong(ma_mau, ngay_hoi, HORIZON)
        if "loi" not in kq_xu_huong and kq_xu_huong["ngay_du_lieu"] > ngay_hoi:
            vi_pham.append(("xu_huong", ngay_hoi, kq_xu_huong["ngay_du_lieu"]))

    assert vi_pham == [], f"H1 vi phạm point-in-time: {vi_pham}"


# --- H2: tái lập, cùng đầu vào cho cùng đầu ra -----------------------------------------------


def test_h2_tai_lap_cung_dau_vao_cho_cung_dau_ra(tmp_path, monkeypatch):
    artefact = _dung_artefact(tmp_path, monkeypatch)
    rf.nap_artefact(artefact)

    ngay = artefact["topk_a1"]["t"].max()
    ma_mau = artefact["topk_a1"].iloc[0]["ma"]

    assert rf.xep_hang(ngay, HORIZON, 1) == rf.xep_hang(ngay, HORIZON, 1)
    assert rf.xu_huong(ma_mau, ngay, HORIZON) == rf.xu_huong(ma_mau, ngay, HORIZON)
    assert rf.ket_qua(HORIZON, 1, "cơ sở") == rf.ket_qua(HORIZON, 1, "cơ sở")


# --- H3: khớp nghiên cứu, dữ liệu THẬT của dự án (chỉ đọc, không tính lại) -------------------


def _doc_csv_that(ten_file: str) -> list[dict]:
    duong_dan = DATA_DIR / ten_file
    with open(duong_dan, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_h3_khop_nghien_cuu_rank_ic_l1_va_precision_a1_h5():
    # Nguồn 1: snapshot test_results đã đóng băng mà ket_qua() phục vụ (S8, D114).
    s8 = _doc_csv_that("system_results_s8.csv")
    hang_a1 = next(
        r for r in s8
        if r["h"] == "5" and r["K"] == "10" and r["muc_chi_phi"] == "cơ sở" and r["cau_hinh"] == "A1"
    )

    # Nguồn 2: kết quả nghiên cứu gốc đã đóng băng, 4.4 (H1, Rank IC của L1).
    r_4_4 = _doc_csv_that("ranking_lambdarank_results_4_4.csv")
    hang_4_4 = next(r for r in r_4_4 if r["h"] == "5")

    # Nguồn 3: kết quả nghiên cứu gốc đã đóng băng, 4.13 (H4, precision@K của A1).
    r_4_13 = _doc_csv_that("trend_integration_results_4_13.csv")
    hang_4_13 = next(r for r in r_4_13 if r["ablation"] == "A1" and r["h"] == "5")

    rank_ic_s8 = float(hang_a1["rank_ic"])
    rank_ic_4_4 = float(hang_4_4["ic_mean"])
    assert rank_ic_s8 == rank_ic_4_4, (
        f"rank_ic(A1, h=5) của ket_qua() ({rank_ic_s8}) phải khớp tuyệt đối Rank IC test của L1 "
        f"ở 4.4 ({rank_ic_4_4}), vì A1 dùng lại điểm xếp hạng của L1 (chương Thực nghiệm, 5.4 "
        f"lượt 2/3, Bảng 2)."
    )

    precision_s8 = float(hang_a1["precision_at_k"])
    precision_4_13 = float(hang_4_13["precision_mean"])
    assert precision_s8 == precision_4_13, (
        f"precision_at_k(A1, h=5, K=10, cơ sở) của ket_qua() ({precision_s8}) phải khớp tuyệt đối "
        f"precision@K của A1 ở 4.13 ({precision_4_13}) (chương Thực nghiệm, 5.4 lượt 2/3, Bảng 7)."
    )
