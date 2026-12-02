"""Nạp artefact đã xuất sẵn (CSV gọn nhẹ, từ `scripts/xuat_artefact_phuc_vu.py`) cho backend phục vụ
— KHÔNG import `build_real_artifact()` (tránh kéo theo lightgbm/xgboost/scikit-learn lúc chạy dịch
vụ, đúng kiến trúc `ke_hoach_trien_khai_web_demo.md`: "Backend ... chỉ import read_functions,
chatbot, không đụng artifact_loader nặng lúc chạy phục vụ").

Dict trả về khớp đúng hợp đồng artefact của `read_functions.py` (`phien_ban`, `ma_bam`, `tu_ngay`,
`den_ngay`, `symbols`, `rank_scores`, `trend_scores`, `topk_a1`, `test_results`), cộng thêm MỘT
khóa `prices_test` (DataFrame `ma`, `t`, `close`) — phần mở rộng riêng của lớp trình bày web, phục
vụ biểu đồ giá, không thuộc hợp đồng JSON gốc ở `dac_ta_he_thong_minh_hoa.md` mục 7. Ba hàm đọc chỉ
đọc đúng các khóa chúng cần, nên thêm khóa `prices_test` không ảnh hưởng gì tới `xep_hang`/
`xu_huong`/`ket_qua`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
EXPORT_DIR = CODE_ROOT / "data" / "export"

_BANG_CSV = ("symbols", "rank_scores", "trend_scores", "topk_a1", "test_results", "prices_test")


def nap_artefact_tu_export(export_dir: Path = EXPORT_DIR) -> dict:
    """Đọc `meta.json` + sáu CSV ở `export_dir` (ghi bởi `xuat_artefact_phuc_vu.py`), dựng lại đúng
    dict artefact. Báo lỗi rõ ràng (`FileNotFoundError`) nếu chưa chạy script xuất artefact."""
    meta_path = export_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} chưa có — chạy `python scripts/xuat_artefact_phuc_vu.py` một lần trước "
            "(từ thư mục code/, cần venv đủ phụ thuộc ML để dựng artefact thật)"
        )
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    artefact: dict = {
        "phien_ban": meta["phien_ban"],
        "ma_bam": meta["ma_bam"],
        "tu_ngay": meta["tu_ngay"],
        "den_ngay": meta["den_ngay"],
    }
    for ten in _BANG_CSV:
        path = export_dir / f"{ten}.csv"
        artefact[ten] = pd.read_csv(path)
    return artefact
