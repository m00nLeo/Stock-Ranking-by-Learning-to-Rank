"""Xuất bốn bảng artefact (+ giá đóng cửa giai đoạn test cho biểu đồ) phục vụ lớp trình bày web mới
(FastAPI/Next.js) — KHÔNG tính toán gì mới ngoài những gì `artifact_loader.build_real_artifact()`
đã làm (tái tạo walk-forward từ cấu hình đã đóng băng). Script này chỉ gọi lại đúng hàm đó rồi ghi
ra CSV gọn nhẹ, tách khỏi các CSV đầu vào nặng (`features_daily.csv` 32MB, `labels_daily.csv` 57MB,
`labels_raw.csv` 107MB) để backend phục vụ không cần nạp/cài các thư viện ML nặng (lightgbm/
xgboost/scikit-learn) lúc chạy, đúng kiến trúc ở `ke_hoach_trien_khai_web_demo.md`.

Thêm MỘT bảng `prices_test.csv` (date, ma, close) không có sẵn trong artefact hiện hành (artefact
chỉ có điểm số, không có giá) — cần cho yêu cầu thiết kế mới "biểu đồ giá cổ phiếu dao động theo
thời gian". Nguồn: `code/data/raw/prices/<ma>.csv` (giá đã điều chỉnh, xem `config.yaml`
`data_source`), lọc đúng giai đoạn test và đúng tập mã từng xuất hiện trong artefact — không đọc
toàn bộ lịch sử, không tính lại gì.

Chạy: `python scripts/xuat_artefact_phuc_vu.py` (từ thư mục `code/`, cần venv có đủ phụ thuộc ML
vì gọi `build_real_artifact()` — đây là bước dựng MỘT LẦN, ngoại tuyến, giống hệt S3/S4/S8).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252, vỡ khi in đường dẫn có dấu

import pandas as pd

from vnrank.system.artifact_loader import build_real_artifact

CODE_ROOT = Path(__file__).resolve().parents[1]
RAW_PRICES_DIR = CODE_ROOT / "data" / "raw" / "prices"
OUT_DIR = CODE_ROOT / "data" / "export"


def _xuat_gia_test(all_ma: list[str], tu_ngay: str, den_ngay: str) -> pd.DataFrame:
    """Giá OHLCV (mở/cao/thấp/đóng/khối lượng) của mọi mã từng xuất hiện trong artefact, chỉ trong
    [tu_ngay, den_ngay] — đủ cột để vẽ biểu đồ nến + khối lượng ở frontend (yêu cầu thiết kế bổ
    sung, D159), không chỉ giá đóng cửa như bản đầu."""
    cot = ["date", "open", "high", "low", "close", "volume"]
    rows = []
    for ma in all_ma:
        path = RAW_PRICES_DIR / f"{ma}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=cot)
        df = df[(df["date"] >= tu_ngay) & (df["date"] <= den_ngay)]
        if df.empty:
            continue
        rows.append(
            pd.DataFrame(
                {
                    "ma": ma,
                    "t": df["date"],
                    "open": df["open"],
                    "high": df["high"],
                    "low": df["low"],
                    "close": df["close"],
                    "volume": df["volume"],
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=["ma", "t", "open", "high", "low", "close", "volume"])
    return pd.concat(rows, ignore_index=True).sort_values(["ma", "t"]).reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Dang dung artefact that (build_real_artifact)...")
    artefact = build_real_artifact()

    bang = {
        "symbols": artefact["symbols"],
        "rank_scores": artefact["rank_scores"],
        "trend_scores": artefact["trend_scores"],
        "topk_a1": artefact["topk_a1"],
        "test_results": artefact["test_results"],
    }

    all_ma = sorted(set(artefact["rank_scores"]["ma"]))
    bang["prices_test"] = _xuat_gia_test(all_ma, artefact["tu_ngay"], artefact["den_ngay"])

    sizes = {}
    for ten, df in bang.items():
        out_path = OUT_DIR / f"{ten}.csv"
        df.to_csv(out_path, index=False)
        size_kb = out_path.stat().st_size / 1024
        sizes[ten] = {"dong": len(df), "kb": round(size_kb, 1)}
        print(f"  {ten}: {len(df)} dong, {size_kb:.1f} KB -> {out_path}")

    meta = {
        "phien_ban": artefact["phien_ban"],
        "ma_bam": artefact["ma_bam"],
        "tu_ngay": artefact["tu_ngay"],
        "den_ngay": artefact["den_ngay"],
        "kich_thuoc": sizes,
    }
    meta_path = OUT_DIR / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    tong_kb = sum(s["kb"] for s in sizes.values())
    print(f"\nTong kich thuoc 6 bang: {tong_kb:.1f} KB (~{tong_kb / 1024:.2f} MB)")
    print(f"Da ghi {meta_path}")


if __name__ == "__main__":
    main()
