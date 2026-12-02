"""S3 (luồng S): nạp artefact THẬT cho `xep_hang`/`xu_huong`/`ket_qua` (bước S2, `read_functions.py`),
thay `tao_du_lieu_mau`/`nap_du_lieu_mau`. KHÔNG tính lại gì ngoài việc TÁI TẠO các chuỗi walk-forward
đã đóng băng (đúng cấu hình `frozen_configurations_4_7.csv`, không chọn lại) — cùng cách 4.4 (D97) đã
tái tạo chuỗi IC theo ngày của R2 để ghép với L1 cho kiểm định H1.

**Phạm vi S3 (quyết định người dùng, D107):** dựng `rank_scores` (L1, mọi $h$), `trend_scores` (T2,
mọi $h$).

[SỬA, D144, 26/11/2026] **`topk_a1` (A1) và `test_results` (bảng `ket_qua`) nay dựng cho CẢ BA $h$**
(5, 10, 21), không chỉ $h=5$ như ban đầu (D107, vì 4.13 chỉ xây dựng/đánh giá H4 ở $h=5$). Đây là mở
rộng theo góp ý giảng viên (D144): hệ thống MINH HỌA cho xem được xếp hạng/kết quả ở cả ba khung thời
gian, nhưng KHÔNG tái mở kết luận H4 chính thức — kết luận nghiên cứu (hiệu chỉnh Holm, DSR/PBO) vẫn
chỉ dựa trên $h=5$ như đã báo cáo và gửi giảng viên trước đó. Về mặt kỹ thuật, `rank_scores`/
`trend_scores` (L1/T2) VỐN ĐÃ được tính đủ cho cả ba $h$ ngay trong vòng lặp dưới đây từ trước — chỉ
có bước chọn A1 (`two_stage_select`) và bảng kết quả (`build_system_results_table`) từng bị khoá
cứng `if h == A1_HORIZON`; D144 gỡ khoá này, không cần tính toán walk-forward nặng nào mới.

**Hệ quả cho `read_functions.py`:** `_luoi_ngay`/`_ngay_gan_nhat` (lưới ngày quyết định của CẢ
`xep_hang` lẫn `xu_huong`) lấy từ `topk_a1` — nay có lưới ngày cho cả ba $h$, nên `xep_hang`/
`xu_huong`/`ket_qua` không còn báo lỗi "chưa có dữ liệu A1" cho $h=10, 21$ nữa, đúng
`system_architecture.md` mục 4.2/4.3.

**Mã băm cấu hình (`ma_bam`):** theo `system_architecture.md` mục 8.6, "không sinh mã băm mới" —
đọc từ `code/data/processed/system_artifact_manifest.json` (ghi MỘT LẦN bởi `write_manifest()`,
cùng quy ước SHA256 nội dung đã dùng ở `MANIFEST.md`/D81), không tính lại mỗi lần nạp.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

from vnrank.costs.portfolio_backtest import build_rebalance_schedule
from vnrank.evaluation.system_results import build_system_results_table, momentum_test_scores
from vnrank.models import ranking_lambdarank as l1
from vnrank.models import trend_classifier as t2
from vnrank.models.trend_integration import two_stage_select
from vnrank.universe.build_universe import load_listed_stocks

CODE_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = CODE_ROOT / "config" / "config.yaml"
DATA_DIR = CODE_ROOT / "data" / "processed"

DATASET_VERSION = "v20261107-ce5d2e5c"  # MANIFEST.md, D81 — mã băm nội dung 4 bảng dữ liệu đã đóng băng
# [SỬA, D144] Không còn dùng để khoá vòng lặp (topk_a1/test_results nay dựng cho mọi h) — giữ lại
# chỉ để ghi nhớ: h=5 là khung H4 ĐÃ KIỂM ĐỊNH CHÍNH THỨC (4.13), các h khác chỉ là minh họa thêm.
A1_HORIZON = 5


def _frozen_params(frozen: pd.DataFrame, family: str, h: int) -> dict:
    row = frozen[(frozen["family"] == family) & (frozen["h"] == h)].iloc[0]
    return ast.literal_eval(row["chon_tren_validation"])


def write_manifest(config_path: Path = CONFIG_PATH, data_dir: Path = DATA_DIR) -> dict:
    """Tính MỘT LẦN mã băm cấu hình (SHA256 nối `DATASET_VERSION` + nội dung
    `frozen_configurations_4_7.csv` + `top_M`/`K` của `trend_integration`, cùng quy ước D81) và ghi
    `system_artifact_manifest.json`. Chạy lại chỉ khi cấu hình đóng băng thật sự đổi (xem decision_log
    D107) — `build_real_artifact` CHỈ ĐỌC, không gọi hàm này."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    frozen_bytes = (data_dir / "frozen_configurations_4_7.csv").read_bytes()
    trend_integration_str = f"top_M={cfg['trend_integration']['top_M']},K={cfg['trend_integration']['K']}"

    sha = hashlib.sha256()
    sha.update(DATASET_VERSION.encode("utf-8"))
    sha.update(frozen_bytes)
    sha.update(trend_integration_str.encode("utf-8"))
    full_hash = sha.hexdigest()

    den_ngay = str(pd.Timestamp(cfg["data_split"]["test_end"]).date())
    manifest = {
        "phien_ban": f"v{den_ngay.replace('-', '')}-{full_hash[:8]}",
        "ma_bam": full_hash,
        "tu_ngay": str(pd.Timestamp(cfg["data_split"]["test_start"]).date()),
        "den_ngay": den_ngay,
        "tep": ["frozen_configurations_4_7.csv", "MANIFEST.md (dataset, D81)", "config.yaml#trend_integration"],
    }
    with open(data_dir / "system_artifact_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def _load_manifest(data_dir: Path) -> dict:
    manifest_path = data_dir / "system_artifact_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} chưa có — chạy `write_manifest()` một lần trước (xem decision_log D107)"
        )
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)


def build_real_artifact(config_path: Path = CONFIG_PATH, data_dir: Path = DATA_DIR) -> dict:
    """Dựng artefact THẬT: `rank_scores`/`trend_scores` (L1/T2, mọi $h$, tái tạo walk-forward từ
    cấu hình đã đóng băng 4.7), `topk_a1` (A1, CẢ BA $h$, D144 — xem docstring đầu file), và
    `test_results` (A1/B0/B2 × $K$ × chi phí, CẢ BA $h$, D144)."""
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    features = pd.read_csv(data_dir / "features_daily.csv", parse_dates=["date"])
    labels_all = pd.read_csv(data_dir / "labels_daily.csv", parse_dates=["date", "exit_date_resolved", "t1"])
    splits = pd.read_csv(data_dir / "splits_daily.csv", parse_dates=["date"])
    frozen = pd.read_csv(data_dir / "frozen_configurations_4_7.csv")
    universe = pd.read_csv(data_dir / "universe_daily.csv", parse_dates=["date"])

    train_start_date = splits.loc[splits["split"] == "train", "date"].min()
    test_start_date = splits.loc[splits["split"] == "test", "date"].min()
    test_end_date = splits.loc[splits["split"] == "test", "date"].max()
    calendar = sorted(splits["date"].unique())

    gbdt_common = cfg["model_grid"]["gbdt_common"]
    fraction = cfg["data_split"]["early_stopping_fraction_gbdt"]
    refit_frequency = cfg["data_split"]["refit_frequency_sessions"]
    seed = cfg["seed"]
    top_m = cfg["trend_integration"]["top_M"]
    # [SỬA, D145] topk_a1 (danh sách hiển thị ở xep_hang) trước đây chỉ chọn k_a1 = K chính (10) mã
    # mỗi ngày — người dùng chọn K=20 ở giao diện thì head(20) trên nhóm chỉ có 10 dòng vẫn chỉ ra
    # tối đa 10, trông như một giới hạn/lỗi. two_stage_select xếp hạng K mã trong cùng một pool
    # top_M theo đúng một thứ tự (rerank theo p_diff), nên chọn k=max(K, K_sensitivity) = top_M lấy
    # luôn TOÀN BỘ pool đã xếp hạng — head(K) ở read_functions.xep_hang sau đó tự cắt đúng K=5/10/20
    # mà người dùng chọn, không cần đổi gì ở read_functions.py. KHÔNG ảnh hưởng test_results/ket_qua:
    # system_results.py tự gọi two_stage_select lại với đúng từng K khi dựng bảng, không dùng lại
    # topk_a1 này.
    k_a1 = max(cfg["trend_integration"]["K"], *cfg["trend_integration"]["K_sensitivity"])
    momentum_scores = momentum_test_scores()  # không phụ thuộc h — tính một lần, dùng lại cho mọi h

    rank_frames, trend_frames = [], []
    topk_a1_frames, test_results_frames = [], []

    for h in cfg["horizons"]:
        labels_h = labels_all[labels_all["h"] == h]

        l1_params = _frozen_params(frozen, "L1_lambdarank", h)
        l1_labeled = l1.build_labeled_features(features, labels_h)
        l1_scores = l1.walk_forward_test_scores(
            l1_labeled, l1_params, train_start_date, test_start_date, test_end_date, calendar,
            refit_frequency, gbdt_common, seed, fraction,
        )
        l1_test = l1_scores.merge(splits, on="date", how="inner")
        l1_test = l1_test[l1_test["split"] == "test"][["date", "symbol", "score"]].reset_index(drop=True)
        rank_frames.append(pd.DataFrame({
            "ma": l1_test["symbol"],
            "t": l1_test["date"].dt.strftime("%Y-%m-%d"),
            "h": h,
            "diem_xep_hang": l1_test["score"],
        }))

        t2_params = _frozen_params(frozen, "T2_lightgbm", h)
        t2_labeled = t2.build_labeled_features(features, labels_h)
        t2_scores = t2.walk_forward_test_scores(
            t2_labeled, t2_params, train_start_date, test_start_date, test_end_date, calendar,
            refit_frequency, gbdt_common, seed, fraction,
        )
        t2_test = t2_scores.merge(splits, on="date", how="inner")
        t2_test = t2_test[t2_test["split"] == "test"].reset_index(drop=True)
        trend_frames.append(pd.DataFrame({
            "ma": t2_test["symbol"],
            "t": t2_test["date"].dt.strftime("%Y-%m-%d"),
            "h": h,
            "p_tang": t2_test[1],
            "p_ngang": t2_test[0],
            "p_giam": t2_test[-1],
        }))

        # [SỬA, D144] Trước đây chỉ chạy khi `h == A1_HORIZON` (A1 chỉ thật ở h=5, D107/4.13) — nay
        # chạy cho MỌI h (mở rộng giao diện minh họa theo góp ý giảng viên, KHÔNG tái mở H4 chính
        # thức, xem docstring đầu file). rank_scores/trend_scores vốn đã tính đủ mọi h từ trước.
        t2_a1 = t2_test.copy()
        t2_a1["p_diff"] = t2_a1[1] - t2_a1[-1]
        t2_a1 = t2_a1[["date", "symbol", "p_diff"]]
        selected = two_stage_select(
            l1_test[["date", "symbol", "score"]], t2_a1, "p_diff", top_m, k_a1,
        )
        enriched = selected.merge(l1_test, on=["date", "symbol"], how="inner").merge(
            t2_a1, on=["date", "symbol"], how="inner"
        )
        rows = []
        for date, group in enriched.groupby("date"):
            ranked = group.sort_values("p_diff", ascending=False).reset_index(drop=True)
            for pos, r in ranked.iterrows():
                rows.append({
                    "t": date.strftime("%Y-%m-%d"), "h": h, "hang": pos + 1, "ma": r["symbol"],
                    "diem_xep_hang": float(r["score"]), "diem_xu_huong": float(r["p_diff"]),
                })
        topk_a1_frames.append(pd.DataFrame(rows))

        # S8 (D109, D113; mở rộng mọi h ở D144): bảng kết quả cho ket_qua(), tái dùng l1_test/t2_a1.
        rebalance_dates_h = build_rebalance_schedule(test_start_date, test_end_date, calendar, h=h)
        test_results_frames.append(build_system_results_table(
            l1_test[["date", "symbol", "score"]], t2_a1, labels_h, universe, splits,
            momentum_scores, rebalance_dates_h, cfg, h=h,
        ))

    rank_scores = pd.concat(rank_frames, ignore_index=True)
    trend_scores = pd.concat(trend_frames, ignore_index=True)
    topk_a1 = pd.concat(topk_a1_frames, ignore_index=True)
    test_results = pd.concat(test_results_frames, ignore_index=True)

    listed = load_listed_stocks().rename(columns={"symbol": "ma", "exchange": "san"})
    all_ma = sorted(set(rank_scores["ma"]))
    symbols = listed[listed["ma"].isin(all_ma)].reset_index(drop=True)
    san_by_ma = dict(zip(symbols["ma"], symbols["san"]))
    if not topk_a1.empty:
        topk_a1["san"] = topk_a1["ma"].map(san_by_ma)
        topk_a1 = topk_a1[["t", "h", "hang", "ma", "san", "diem_xep_hang", "diem_xu_huong"]]

    manifest = _load_manifest(data_dir)
    return {
        "phien_ban": manifest["phien_ban"],
        "ma_bam": manifest["ma_bam"],
        "tu_ngay": manifest["tu_ngay"],
        "den_ngay": manifest["den_ngay"],
        "symbols": symbols,
        "rank_scores": rank_scores,
        "trend_scores": trend_scores,
        "topk_a1": topk_a1,
        "test_results": test_results,
    }


def nap_artefact_that() -> None:
    """Dựng artefact thật rồi nạp vào `read_functions._ARTEFACT` (thay `nap_du_lieu_mau`)."""
    from vnrank.system.read_functions import nap_artefact

    nap_artefact(build_real_artifact())


if __name__ == "__main__":
    manifest = write_manifest()
    print(f"Da ghi manifest: {manifest}")

    artefact = build_real_artifact()
    print(f"rank_scores: {len(artefact['rank_scores'])} dong, h={sorted(artefact['rank_scores']['h'].unique())}")
    print(f"trend_scores: {len(artefact['trend_scores'])} dong, h={sorted(artefact['trend_scores']['h'].unique())}")
    print(f"topk_a1: {len(artefact['topk_a1'])} dong, h={sorted(artefact['topk_a1']['h'].unique())}")
    print(f"test_results: {len(artefact['test_results'])} dong, h={sorted(artefact['test_results']['h'].unique())}")
    print(f"symbols: {len(artefact['symbols'])} ma")

    from vnrank.system.read_functions import ket_qua, nap_artefact, xep_hang, xu_huong

    nap_artefact(artefact)
    topk_h5 = artefact["topk_a1"][artefact["topk_a1"]["h"] == 5]
    ngay_mau = topk_h5["t"].max()
    print("xep_hang (h=5, K=10, ngay cuoi):", xep_hang(ngay_mau, 5, 10))
    ma_mau = topk_h5.iloc[0]["ma"]
    print(f"xu_huong ({ma_mau}, h=5, ngay cuoi):", xu_huong(ma_mau, ngay_mau, 5))
    print("ket_qua (h=5, K=10, co so):", ket_qua(5, 10, "cơ sở"))
    # D144: h=10/21 nay cung tra ket qua that (mo rong minh hoa), khong con bao loi nua.
    for h_khac in (10, 21):
        topk_h = artefact["topk_a1"][artefact["topk_a1"]["h"] == h_khac]
        ngay_h = topk_h["t"].max()
        print(f"xep_hang (h={h_khac}, K=10, ngay cuoi):", xep_hang(ngay_h, h_khac, 10))
        print(f"ket_qua (h={h_khac}, K=10, co so):", ket_qua(h_khac, 10, "cơ sở"))
