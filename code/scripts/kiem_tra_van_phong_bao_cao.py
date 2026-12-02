"""Công cụ kiểm tra tự động văn phong và độ sạch báo cáo Thực tập 2.

Mục đích: bảo đảm toàn bộ văn bản báo cáo trong `06_Bao_cao_Thuc_tap_2/` (và các tài liệu
RAG mới trong `code/docs/`) không chứa dấu gạch ngang dài (em-dash), không để lọt mã quản lý
nội bộ (D10+, Run, bước X.Y, Lô X, Luồng S, tên file điều hành), và không có liên kết ảnh cục
bộ bị hỏng. Cảnh báo mềm (không làm fail) dùng để rà soát các cụm từ khuôn mẫu kiểu AI.

Cách dùng:
    python code/scripts/kiem_tra_van_phong_bao_cao.py <file_hoac_thu_muc> [...]
    python code/scripts/kiem_tra_van_phong_bao_cao.py 06_Bao_cao_Thuc_tap_2
    python code/scripts/kiem_tra_van_phong_bao_cao.py --tat-ca 06_Bao_cao_Thuc_tap_2
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

EM_DASH = "\u2014"

# File phụ trợ nội bộ được bỏ qua mặc định khi quét cả thư mục (vẫn kiểm nếu truyền trực tiếp).
_BO_QUA_MAC_DINH = (
    re.compile(r"^README.*\.md$", re.IGNORECASE),
    re.compile(r"^bang_nguon_.*\.md$", re.IGNORECASE),
)

_LOI_QUY_TAC: list[tuple[str, re.Pattern[str], str]] = [
    ("em_dash", re.compile(EM_DASH), "Chứa dấu gạch ngang dài (em-dash)."),
    (
        "double_hyphen_dash",
        re.compile(r"(?<!<!)\s--\s(?!>)"),
        "Chứa dấu '--' dùng như gạch ngang trong văn xuôi.",
    ),
    (
        "ma_quyet_dinh",
        re.compile(r"\bD[1-9]\d+\b"),
        "Chứa mã quyết định nội bộ (D10 trở lên).",
    ),
    (
        "ma_run",
        re.compile(r"\bRun\s+\d+\b", re.IGNORECASE),
        "Chứa mã phiên chạy nội bộ (Run <số>).",
    ),
    (
        "ma_buoc",
        re.compile(r"\bbước\s+\d+(?:\.\d+)?[a-z]?\b", re.IGNORECASE),
        "Chứa tham chiếu mã bước nội bộ (bước X.Y).",
    ),
    (
        "ma_lo",
        re.compile(r"\bLô\s+\d+\b"),
        "Chứa mã lô đọc tài liệu nội bộ (Lô <số>).",
    ),
    (
        "ma_luong_s",
        re.compile(r"\bLuồng\s+S\b|\bS(?:1[0-3]|[5-9])\b"),
        "Chứa mã luồng hệ thống nội bộ (Luồng S hoặc S5-S13).",
    ),
    (
        "file_noi_bo",
        re.compile(
            r"\b(?:charter\.md|decision_log\.md|run_log\.md|BRIEF_phien_moi\.md|"
            r"dashboard\.html|schema\.md|papers_master\.csv|PLAN_hoan_thien_thuc_tap_2\.md|"
            r"muc_5_7_[a-z0-9_]+\.md|chuong_[a-z0-9_]+_5_4\.md|han_che_5_3\.md|"
            r"tong_hop_ket_qua_h1_h4\.md|chuong_tong_quan_nhap_[12]\.md)\b",
            re.IGNORECASE,
        ),
        "Chứa tên file quản lý hoặc tên file bản nháp nội bộ.",
    ),
]

_CANH_BAO_AI: list[tuple[str, re.Pattern[str], str]] = [
    (
        "cum_tu_ai",
        re.compile(
            r"trong bối cảnh bùng nổ|tóm lại,\s*có thể thấy|không thể phủ nhận rằng|"
            r"\bđột phá\b|vượt trội toàn diện|tối ưu hoàn hảo|mang tính cách mạng|"
            r"mở ra một kỷ nguyên",
            re.IGNORECASE,
        ),
        "Cụm từ mang sắc thái khuôn mẫu hoặc phóng đại, nên cân nhắc viết lại tự nhiên hơn.",
    ),
]

_ANH_MD_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_S_NGAN_RE = re.compile(r"\bS[1-4]\b")
_TAP_CON_RE = re.compile(r"tập con|subset", re.IGNORECASE)


@dataclass(frozen=True)
class PhatHien:
    muc_do: str  # "LOI" hoặc "CANH_BAO"
    file_path: Path
    dong: int
    ma: str
    mo_ta: str
    trich_doan: str


def _la_bang_phan_cach(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and all(ch in "|-: \t" for ch in stripped)


def kiem_tra_noi_dung(text: str, file_path: Path) -> list[PhatHien]:
    """Kiểm tra nội dung một file Markdown, trả về danh sách phát hiện lỗi và cảnh báo."""
    ket_qua: list[PhatHien] = []
    trong_code_block = False

    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            trong_code_block = not trong_code_block
            continue
        if trong_code_block or _la_bang_phan_cach(line):
            continue

        for ma, pattern, mo_ta in _LOI_QUY_TAC:
            for match in pattern.finditer(line):
                ket_qua.append(
                    PhatHien(
                        muc_do="LOI",
                        file_path=file_path,
                        dong=idx,
                        ma=ma,
                        mo_ta=mo_ta,
                        trich_doan=match.group(0),
                    )
                )

        for match in _ANH_MD_RE.finditer(line):
            target = match.group(1)
            if target.startswith(("http://", "https://", "data:")):
                continue
            target_clean = target.split("#", 1)[0].split("?", 1)[0]
            resolved = (file_path.parent / target_clean).resolve()
            if not resolved.exists():
                ket_qua.append(
                    PhatHien(
                        muc_do="LOI",
                        file_path=file_path,
                        dong=idx,
                        ma="anh_hong",
                        mo_ta=f"Liên kết ảnh cục bộ không tồn tại: {target}",
                        trich_doan=match.group(0),
                    )
                )

        for ma, pattern, mo_ta in _CANH_BAO_AI:
            for match in pattern.finditer(line):
                ket_qua.append(
                    PhatHien(
                        muc_do="CANH_BAO",
                        file_path=file_path,
                        dong=idx,
                        ma=ma,
                        mo_ta=mo_ta,
                        trich_doan=match.group(0),
                    )
                )

        if _S_NGAN_RE.search(line) and not _TAP_CON_RE.search(line):
            for match in _S_NGAN_RE.finditer(line):
                ket_qua.append(
                    PhatHien(
                        muc_do="CANH_BAO",
                        file_path=file_path,
                        dong=idx,
                        ma="ky_hieu_s_ngan",
                        mo_ta="Ký hiệu S1-S4 không đi kèm ngữ cảnh 'tập con'; kiểm xem có phải mã bước hệ thống nội bộ.",
                        trich_doan=match.group(0),
                    )
                )

    return ket_qua


def thu_thap_file(paths: Iterable[str | Path], bao_gom_tat_ca: bool = False) -> list[Path]:
    """Thu thập danh sách file .md cần kiểm tra từ các đường dẫn truyền vào."""
    danh_sach: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy đường dẫn: {p}")
        if p.is_file():
            danh_sach.append(p)
        else:
            for child in sorted(p.rglob("*.md")):
                if not bao_gom_tat_ca and any(rx.match(child.name) for rx in _BO_QUA_MAC_DINH):
                    continue
                danh_sach.append(child)
    return danh_sach


def kiem_tra_nhieu_file(
    paths: Iterable[str | Path], bao_gom_tat_ca: bool = False
) -> tuple[list[Path], list[PhatHien]]:
    files = thu_thap_file(paths, bao_gom_tat_ca=bao_gom_tat_ca)
    tat_ca: list[PhatHien] = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        tat_ca.extend(kiem_tra_noi_dung(text, f))
    return files, tat_ca


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Kiểm tra tự động văn phong học thuật và mã nội bộ trong báo cáo Thực tập 2."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="File .md hoặc thư mục chứa các file báo cáo cần kiểm tra.",
    )
    parser.add_argument(
        "--tat-ca",
        action="store_true",
        help="Bao gồm cả file phụ trợ README*.md và bang_nguon_*.md khi quét thư mục.",
    )
    args = parser.parse_args(argv)

    try:
        files, phat_hien = kiem_tra_nhieu_file(args.paths, bao_gom_tat_ca=args.tat_ca)
    except FileNotFoundError as exc:
        print(f"[LOI] {exc}", file=sys.stderr)
        return 2

    loi = [p for p in phat_hien if p.muc_do == "LOI"]
    canh_bao = [p for p in phat_hien if p.muc_do == "CANH_BAO"]

    print(f"Đã kiểm tra {len(files)} file: {len(loi)} lỗi cứng, {len(canh_bao)} cảnh báo mềm.")
    for item in phat_hien:
        print(
            f"  [{item.muc_do}] {item.file_path}:{item.dong} ({item.ma}) "
            f"'{item.trich_doan}' -> {item.mo_ta}"
        )

    return 1 if loi else 0


if __name__ == "__main__":
    raise SystemExit(main())
