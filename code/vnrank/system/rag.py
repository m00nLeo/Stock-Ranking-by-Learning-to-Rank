"""Truy xuất tăng cường cho chatbot (RAG: Retrieval-Augmented Generation): cho phép chatbot
tra cứu nội dung các báo cáo kỹ thuật trong `code/docs/` để trả lời câu hỏi về phương pháp,
kết quả thực nghiệm và kiến trúc hệ thống (khác các hàm đọc số liệu `xep_hang`, `xu_huong`,
`ket_qua` vốn chỉ trả dữ liệu bảng đã đóng băng).

Thiết kế: dùng thuần Python (list, dict và toán học TF-IDF, cosine) tự cài đặt, không thêm
phụ thuộc thư viện embedding hay cơ sở dữ liệu vector nặng.

Quy trình ba bước:
1. `load_corpus`: đọc toàn bộ file `.md` trong thư mục tài liệu, áp dụng chiến lược phân đoạn
   phân cấp kết hợp cửa sổ trượt có chồng lấn (Hierarchical Markdown + Sliding-Window Chunking):
   - Tách theo heading cấp 2 (`## `).
   - Nếu đoạn vượt ngưỡng `max_words` (mặc định 350 từ), tách tiếp theo heading cấp 3 (`### `).
   - Nếu vẫn vượt `max_words`, tách theo ranh giới đoạn văn/dòng với độ chồng lấn `overlap_words`
     (mặc định 50 từ), bảo đảm mọi chunk đều có độ dài <= `max_words` và giữ nguyên metadata
     `source`, `section`.
2. `build_index`: tính vector TF-IDF chuẩn hóa đơn vị (norm 1) cho từng đoạn (kết hợp cả tiêu
   đề mục `section` và nội dung `text` khi lập chỉ mục để tăng độ chính xác truy xuất theo chủ đề).
3. `search`: tính tương đồng cosine giữa câu hỏi và các đoạn trong chỉ mục, trả về tối đa
   `top_k` đoạn liên quan nhất có điểm > 0.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

# Giữ nguyên mã chữ-số liền nhau (H1-H4, L1, R2, T2, A1, RQ1-RQ4, VN30) thay vì tách chữ và số,
# giúp truy xuất theo ký hiệu giả thuyết và mô hình chính xác hơn nhiều.
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    """Tách từ đơn giản: giữ nguyên chữ tiếng Việt có dấu và số, bỏ dấu câu, chuyển thường."""
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _word_count(text: str) -> int:
    return len(text.split())


def _break_into_units(text: str, max_words: int) -> list[str]:
    """Chia văn bản thành các đơn vị nhỏ hơn hoặc bằng `max_words`, ưu tiên giữ nguyên đoạn/dòng."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        if _word_count(para) <= max_words:
            units.append(para)
            continue
        for line in para.splitlines():
            line = line.strip()
            if not line:
                continue
            if _word_count(line) <= max_words:
                units.append(line)
            else:
                words = line.split()
                for i in range(0, len(words), max_words):
                    units.append(" ".join(words[i : i + max_words]))
    return units


def _split_sliding_window(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Tách văn bản dài thành nhiều đoạn <= `max_words` có chồng lấn ngữ cảnh `overlap_words`."""
    if _word_count(text) <= max_words:
        return [text.strip()]

    units = _break_into_units(text, max_words)
    chunks: list[str] = []
    idx = 0
    n_units = len(units)
    prev_tail_words: list[str] = []

    while idx < n_units:
        first_unit = units[idx]
        first_len = _word_count(first_unit)

        # Lấy tối đa `overlap_words` từ cuối đoạn trước sao cho vẫn đủ chỗ chứa ít nhất 1 đơn vị mới.
        prefix_words: list[str] = []
        if prev_tail_words and overlap_words > 0:
            allowed_prefix = min(overlap_words, max_words - first_len)
            if allowed_prefix > 0:
                prefix_words = prev_tail_words[-allowed_prefix:]

        parts: list[str] = []
        used_words = 0
        if prefix_words:
            parts.append(" ".join(prefix_words))
            used_words += len(prefix_words)

        parts.append(first_unit)
        used_words += first_len
        idx += 1

        while idx < n_units:
            nxt = units[idx]
            nxt_len = _word_count(nxt)
            if used_words + nxt_len > max_words:
                break
            parts.append(nxt)
            used_words += nxt_len
            idx += 1

        chunk_text = "\n\n".join(parts).strip()
        chunks.append(chunk_text)
        prev_tail_words = chunk_text.split()[-overlap_words:] if overlap_words > 0 else []

    return chunks


def _chunk_section(
    source: str,
    section: str,
    body: str,
    max_words: int,
    overlap_words: int,
) -> list[dict]:
    """Phân đoạn một mục cấp 2: tách tiếp theo `### ` nếu vượt `max_words`, sau đó sliding window."""
    body = body.strip()
    if not body:
        return []
    if _word_count(body) <= max_words:
        return [{"source": source, "section": section, "text": body}]

    sub_blocks: list[tuple[str, str]] = []
    h3_parts = re.split(r"(?m)^### ", body)
    if len(h3_parts) > 1:
        lead = h3_parts[0].strip()
        if lead:
            sub_blocks.append((section, lead))
        for part in h3_parts[1:]:
            lines = part.split("\n", 1)
            h3_title = lines[0].strip()
            h3_body = lines[1].strip() if len(lines) > 1 else ""
            if h3_body:
                sub_blocks.append((f"{section} > {h3_title}", h3_body))
    else:
        sub_blocks.append((section, body))

    out: list[dict] = []
    for sub_section, sub_body in sub_blocks:
        pieces = _split_sliding_window(sub_body, max_words=max_words, overlap_words=overlap_words)
        total = len(pieces)
        for pos, piece in enumerate(pieces, start=1):
            label = f"{sub_section} (phần {pos}/{total})" if total > 1 else sub_section
            out.append({"source": source, "section": label, "text": piece})
    return out


def load_corpus(
    docs_dir: str | Path,
    max_words: int = 350,
    overlap_words: int = 50,
) -> list[dict]:
    """Đọc mọi file `.md` trong `docs_dir` và phân đoạn phân cấp có chồng lấn.

    Trả về list[dict] với các khóa "source" (tên file), "section" (tiêu đề mục), và "text".
    Tham số `max_words` giới hạn số từ tối đa mỗi đoạn (mặc định 350), `overlap_words` quy định
    số từ chồng lấn giữa các đoạn kế tiếp khi tách cửa sổ trượt (mặc định 50).
    """
    if max_words <= 0:
        raise ValueError("max_words phải lớn hơn 0.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words phải nằm trong [0, max_words).")

    chunks: list[dict] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        content = path.read_text(encoding="utf-8")
        parts = re.split(r"(?m)^## ", content)
        intro = parts[0].strip()
        if intro:
            chunks.extend(_chunk_section(path.name, "(mở đầu)", intro, max_words, overlap_words))
        for part in parts[1:]:
            lines = part.split("\n", 1)
            title = lines[0].strip()
            body = lines[1].strip() if len(lines) > 1 else ""
            if body:
                chunks.extend(_chunk_section(path.name, title, body, max_words, overlap_words))
    return chunks


def build_index(chunks: list[dict]) -> dict:
    """Tính TF-IDF chuẩn hóa đơn vị (norm 1) cho từng đoạn trong `chunks`."""
    n = len(chunks)
    doc_freq: Counter = Counter()
    token_lists = []
    for c in chunks:
        # Lập chỉ mục cả tiêu đề mục lẫn nội dung để câu hỏi theo chủ đề truy xuất chính xác hơn.
        indexed_text = f"{c.get('section', '')} {c['text']}"
        tokens = _tokenize(indexed_text)
        token_lists.append(tokens)
        doc_freq.update(set(tokens))

    idf = {term: math.log((1 + n) / (1 + df)) + 1.0 for term, df in doc_freq.items()}

    vectors = []
    for tokens in token_lists:
        tf = Counter(tokens)
        weights = {term: count * idf[term] for term, count in tf.items()}
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        vectors.append({term: w / norm for term, w in weights.items()})

    return {"chunks": chunks, "idf": idf, "vectors": vectors}


def _query_vector(query: str, idf: dict) -> dict:
    tokens = _tokenize(query)
    tf = Counter(tokens)
    weights = {term: count * idf[term] for term, count in tf.items() if term in idf}
    norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
    return {term: w / norm for term, w in weights.items()}


def _cosine(a: dict, b: dict) -> float:
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    return sum(w * longer.get(term, 0.0) for term, w in shorter.items())


def search(query: str, index: dict, top_k: int = 3) -> list[dict]:
    """Truy vấn `index`, trả về tối đa `top_k` đoạn có điểm cosine TF-IDF cao nhất (> 0)."""
    qvec = _query_vector(query, index["idf"])
    scored = []
    for chunk, vec in zip(index["chunks"], index["vectors"]):
        score = _cosine(qvec, vec)
        if score > 0:
            scored.append({**chunk, "score": score})
    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:top_k]
