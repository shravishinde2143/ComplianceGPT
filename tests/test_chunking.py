from ingestion.chunking.chunk import (
    CHUNK_SIZE_TOKENS,
    build_offset_to_page_map,
    chunk_document,
    clean_page_text,
    count_tokens,
    detect_section_label,
    embedding_text,
    find_repeated_edge_lines,
    is_garbled_line,
    pages_for_offset_range,
    text_hash,
)


def make_doc(pages: list[str]) -> dict:
    return {
        "doc_id": "doc1",
        "title": "Test Circular",
        "reference_no": "REF/1",
        "date": "01-01-2025",
        "category": "circulars",
        "binding_status": "binding",
        "pdf_url": "https://example.com/a.pdf",
        "version": "1",
        "pages": [{"page_number": i, "text": t} for i, t in enumerate(pages, start=1)],
    }


def test_offset_map_covers_each_page():
    text, ranges = build_offset_to_page_map([
        {"page_number": 1, "text": "aaaa"},
        {"page_number": 2, "text": "bb"},
    ])
    assert text == "aaaa\n\nbb\n\n"
    assert ranges == [(0, 4, 1), (6, 8, 2)]


def test_pages_for_range_spanning_a_page_break():
    _, ranges = build_offset_to_page_map([
        {"page_number": 1, "text": "a" * 100},
        {"page_number": 2, "text": "b" * 100},
    ])
    assert pages_for_offset_range(0, 50, ranges) == [1]
    assert pages_for_offset_range(90, 120, ranges) == [1, 2]
    assert pages_for_offset_range(150, 160, ranges) == [2]


def test_section_label_detection():
    assert detect_section_label("3.2 Applicability of these guidelines") == "Clause 3.2"
    assert detect_section_label("1. Introduction") == "Clause 1"
    assert detect_section_label("Annexure A\nFormat of disclosure") == "Annexure A"
    assert detect_section_label("The insurer shall disclose") == ""


def test_chunk_document_carries_metadata_and_pages():
    page = "1. Scope\n" + ("Insurers shall disclose all charges to the policyholder. " * 40)
    chunks = chunk_document(make_doc([page, page]))

    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.chunk_id == f"doc1_c{c.chunk_index:04d}" for c in chunks)
    assert all(c.title == "Test Circular" and c.binding_status == "binding" for c in chunks)
    assert chunks[0].page_numbers[0] == 1
    assert 2 in chunks[-1].page_numbers


def test_empty_document_gives_no_chunks():
    assert chunk_document(make_doc([])) == []


# ---------------------------------------------------------------- v2 cleaning

def test_hindi_lines_dropped_and_bilingual_lines_keep_english():
    text = (
        "बीमा विनियामक और विकास प्राधिकरण\n"
        "Insurance Regulatory and Development Authority of India\n"
        "पॉलिसीधारकों के हितों का संरक्षण _ Protection of Policyholders' Interests"
    )
    cleaned = clean_page_text(text, set())
    assert "बीमा" not in cleaned
    assert "Insurance Regulatory and Development Authority of India" in cleaned
    assert "Protection of Policyholders' Interests" in cleaned


def test_legacy_font_hindi_is_garbled_but_references_and_names_are_not():
    assert is_garbled_line("ubZ fnYyh] c`gLifrokj] tuojh 29] 2015@ek?k 9] 1936")
    assert is_garbled_line("Hkkjr dk jkti=k % vlk/kj.k izkf/dkj ls izdkf'kr")
    assert is_garbled_line("3WITT'III : ~%~~")
    assert not is_garbled_line("Ref: IRDAI/HLT/GDL/CIR/122/07/2019")
    assert not is_garbled_line("Insurers shall settle the claim within 30 days of receipt of documents.")
    assert not is_garbled_line("MANOJ KUMAR VERMA")


def test_repeated_page_headers_and_page_numbers_removed():
    bodies = ["Premiums are payable yearly.", "Claims are settled promptly.", "Agents must be licensed.",
              "Records are kept for ten years.", "Grievances are resolved quickly."]
    pages = [
        {"page_number": i, "text": f"THE GAZETTE OF INDIA : EXTRAORDINARY\n{body}\nPage {i} of 5"}
        for i, body in enumerate(bodies, start=1)
    ]
    repeated = find_repeated_edge_lines(pages)
    cleaned = clean_page_text(pages[2]["text"], repeated)
    assert cleaned == "Agents must be licensed."


def test_runs_of_bare_numbers_removed_but_single_clause_number_kept():
    text = "Opening line.\nSecond line.\nThird line.\n5.\n5.\n6.\n(ii)\nXII\nReal text follows here.\n7.\nMore real text.\nA.\nB.\nC."
    cleaned = clean_page_text(text, set())
    assert "5." not in cleaned and "XII" not in cleaned
    assert "Real text follows here.\n7.\nMore real text." in cleaned


def test_chunks_fit_embedding_limit_with_header():
    body = "\n".join(f"{i}.1 Requirement {i}. " + "The insurer shall maintain records of all policies issued. " * 12
                     for i in range(1, 30))
    chunks = chunk_document(make_doc([body]))
    assert len(chunks) > 5
    for c in chunks:
        assert c.token_count <= CHUNK_SIZE_TOKENS + 10
        assert count_tokens(embedding_text(vars(c))) <= 510


def test_section_label_carries_forward_into_later_chunks():
    body = "4.2 Disclosure Requirements\n" + "The insurer shall disclose the charges levied on the policy. " * 120
    chunks = chunk_document(make_doc([body]))
    assert len(chunks) > 1
    assert all(c.section_label == "Clause 4.2" for c in chunks)


def test_embedding_text_has_title_and_section_header():
    text = embedding_text({"title": "Master Circular", "section_label": "Clause 4.2", "text": "Body."})
    assert text == "Master Circular | Clause 4.2\n\nBody."


def test_text_hash_ignores_whitespace_and_case():
    assert text_hash("Free  look\nPeriod") == text_hash("free look period")
