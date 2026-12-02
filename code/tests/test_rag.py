"""Test cho rag.py (truy xuất tăng cường cho chatbot). Dữ liệu tổng hợp nhỏ tự dựng trong
tmp_path, không đọc code/docs/ thật của dự án (giữ test độc lập với nội dung báo cáo có thể
thay đổi)."""
from __future__ import annotations

from vnrank.system.rag import build_index, load_corpus, search


def _write_doc(path, content):
    path.write_text(content, encoding="utf-8")


def test_load_corpus_splits_by_level2_heading(tmp_path):
    _write_doc(
        tmp_path / "a.md",
        "# Tiêu đề A\n\nĐoạn mở đầu.\n\n## Mục 1\n\nNội dung mục 1.\n\n## Mục 2\n\nNội dung mục 2.\n",
    )
    chunks = load_corpus(tmp_path)
    assert len(chunks) == 3
    assert chunks[0]["section"] == "(mở đầu)"
    assert "Đoạn mở đầu" in chunks[0]["text"]
    assert chunks[1]["section"].startswith("Mục 1")
    assert "Nội dung mục 1" in chunks[1]["text"]
    assert chunks[2]["section"].startswith("Mục 2")


def test_load_corpus_reads_multiple_files(tmp_path):
    _write_doc(tmp_path / "a.md", "## X\n\nNội dung X.\n")
    _write_doc(tmp_path / "b.md", "## Y\n\nNội dung Y.\n")
    chunks = load_corpus(tmp_path)
    sources = {c["source"] for c in chunks}
    assert sources == {"a.md", "b.md"}


def test_search_finds_relevant_chunk_by_distinctive_terms(tmp_path):
    _write_doc(
        tmp_path / "leakage.md",
        "## Kiểm tra rò rỉ\n\nXáo trộn nhãn và đo Rank IC trên tập validation, kết quả gần 0, "
        "không có dấu hiệu rò rỉ dữ liệu.\n\n"
        "## Kiểm tra giá\n\nGiá đóng cửa đã điều chỉnh cổ tức, xác nhận bằng sự kiện cổ tức HPG.\n",
    )
    chunks = load_corpus(tmp_path)
    index = build_index(chunks)

    results = search("rò rỉ dữ liệu Rank IC", index, top_k=1)
    assert len(results) == 1
    assert results[0]["section"].startswith("Kiểm tra rò rỉ")
    assert results[0]["score"] > 0


def test_search_returns_empty_when_no_shared_terms(tmp_path):
    _write_doc(tmp_path / "a.md", "## Mục\n\nMèo và chó là động vật nuôi phổ biến.\n")
    chunks = load_corpus(tmp_path)
    index = build_index(chunks)
    results = search("phương trình vi phân đạo hàm riêng", index, top_k=3)
    assert results == []


def test_search_ranks_more_relevant_chunk_higher(tmp_path):
    _write_doc(
        tmp_path / "a.md",
        "## Momentum\n\nMomentum là lợi suất quá khứ. Momentum dùng làm đặc trưng. Momentum "
        "có ba cửa sổ.\n\n"
        "## Khác\n\nMột câu nhắc tới momentum một lần, còn lại nói về chủ đề khác hẳn.\n",
    )
    chunks = load_corpus(tmp_path)
    index = build_index(chunks)
    results = search("momentum", index, top_k=2)
    assert len(results) == 2
    assert results[0]["section"].startswith("Momentum")
    assert results[0]["score"] > results[1]["score"]


def test_build_index_vectors_are_unit_normalized(tmp_path):
    _write_doc(tmp_path / "a.md", "## Mục\n\nMột hai ba bốn năm sáu bảy.\n")
    chunks = load_corpus(tmp_path)
    index = build_index(chunks)
    import math

    norm = math.sqrt(sum(w * w for w in index["vectors"][0].values()))
    assert norm == 1.0 or abs(norm - 1.0) < 1e-9


def test_load_corpus_splits_long_section_by_level3_heading(tmp_path):
    body_a = " ".join(f"tuA{i}" for i in range(40))
    body_b = " ".join(f"tuB{i}" for i in range(40))
    _write_doc(
        tmp_path / "h3.md",
        f"## Mục lớn\n\n### Tiểu mục A\n\n{body_a}\n\n### Tiểu mục B\n\n{body_b}\n",
    )
    chunks = load_corpus(tmp_path, max_words=50, overlap_words=10)
    assert len(chunks) == 2
    assert chunks[0]["section"] == "Mục lớn > Tiểu mục A"
    assert chunks[1]["section"] == "Mục lớn > Tiểu mục B"
    assert all(len(c["text"].split()) <= 50 for c in chunks)


def test_load_corpus_sliding_window_respects_max_words_and_overlap(tmp_path):
    # 4 đoạn văn, mỗi đoạn 20 từ -> tổng 80 từ, vượt max_words=45, buộc phải tách kèm overlap=10.
    paras = [" ".join(f"p{p}w{w}" for w in range(20)) for p in range(4)]
    _write_doc(tmp_path / "long.md", "## Mục dài\n\n" + "\n\n".join(paras) + "\n")

    chunks = load_corpus(tmp_path, max_words=45, overlap_words=10)
    assert len(chunks) >= 2
    assert all(len(c["text"].split()) <= 45 for c in chunks)
    assert "(phần 1/" in chunks[0]["section"]
    # Kiểm tra có chồng lấn ngữ cảnh thật giữa đoạn 1 và đoạn 2.
    tail_first = chunks[0]["text"].split()[-10:]
    head_second = chunks[1]["text"].split()[:10]
    assert tail_first == head_second


def test_load_corpus_validates_chunk_parameters(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        load_corpus(tmp_path, max_words=0)
    with pytest.raises(ValueError):
        load_corpus(tmp_path, max_words=50, overlap_words=-1)
    with pytest.raises(ValueError):
        load_corpus(tmp_path, max_words=50, overlap_words=50)


def test_search_matches_section_heading_terms(tmp_path):
    _write_doc(
        tmp_path / "topic.md",
        "## Giải thích chỉ số DSR và PBO\n\nĐo lường xác suất vượt ngưỡng may mắn khi chọn cấu hình.\n\n"
        "## Mục khác\n\nThông tin chung không liên quan.\n",
    )
    index = build_index(load_corpus(tmp_path))
    results = search("DSR PBO là gì", index, top_k=1)
    assert len(results) == 1
    assert "DSR" in results[0]["section"]


def test_real_code_docs_chunking_and_core_queries():
    from pathlib import Path

    docs_dir = Path(__file__).resolve().parents[1] / "docs"
    chunks = load_corpus(docs_dir, max_words=350, overlap_words=50)
    assert len(chunks) > 100
    assert all(len(c["text"].split()) <= 350 for c in chunks)

    index = build_index(chunks)
    cases = [
        ("DSR và PBO là gì, kết quả bao nhiêu?", "4_14_dsr_pbo_va_co_so_he_thong.md"),
        ("SHAP đặc trưng nào quan trọng nhất trên mô hình L1?", "4_4_den_4_14_ket_qua_mo_hinh_va_kiem_dinh.md"),
        ("Kết quả kiểm định H4 và precision@K của A1 so với A0 thế nào?", "4_4_den_4_14_ket_qua_mo_hinh_va_kiem_dinh.md"),
        ("Chatbot dùng chiến lược chunking và RAG như thế nào?", "5_kien_truc_he_thong_va_chatbot.md"),
    ]
    for query, expected_source in cases:
        top3 = search(query, index, top_k=3)
        sources = [r["source"] for r in top3]
        assert expected_source in sources, f"Query '{query}' trả {sources}, thiếu {expected_source}"


def test_search_distinguishes_hypothesis_code_h4(tmp_path):
    _write_doc(
        tmp_path / "other.md",
        "## Kết quả hồi quy\n\nKhung thời gian h = 5 và 4 cấu hình hồi quy.\n",
    )
    _write_doc(
        tmp_path / "h4.md",
        "## Kết quả kiểm định H4\n\nH4 kiểm tra A1 so với A0 theo precision@K.\n",
    )
    index = build_index(load_corpus(tmp_path))
    top1 = search("H4 kết quả thế nào?", index, top_k=1)
    assert len(top1) == 1
    assert top1[0]["source"] == "h4.md"
