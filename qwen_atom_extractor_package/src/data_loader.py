import hashlib
import os
import re
from pathlib import Path
from typing import List

from docx import Document
from docx.document import Document as _Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table, _Cell
from docx.text.paragraph import Paragraph

DEFAULT_PDF_OCR_LANGUAGE = os.environ.get("PDF_OCR_LANGUAGE", "chi_sim+eng")
DEFAULT_PDF_OCR_DPI = int(os.environ.get("PDF_OCR_DPI", "300") or "300")
DEFAULT_PDF_OCR_MIN_TEXT = int(os.environ.get("PDF_OCR_MIN_TEXT", "40") or "40")
KNOWN_TESSDATA_DIRS = (
    r"C:\Program Files\Tesseract-OCR\tessdata",
    r"C:\Program Files (x86)\Tesseract-OCR\tessdata",
    r"C:\Users\86152\AppData\Local\Programs\Tesseract-OCR\tessdata",
)

CHAPTER_PATTERN = re.compile(r"^\s*(第[零〇一二三四五六七八九十百千万\d]+章)\s*(.*)")
SECTION_PATTERN = re.compile(r"^\s*(第[零〇一二三四五六七八九十百千万\d]+节)\s*(.*)")
ARTICLE_PATTERN = re.compile(r"^\s*(第[零〇一二三四五六七八九十百千万\d]+条)\s*(.*)")
ITEM_PATTERN = re.compile(
    r"^\s*((?:[一二三四五六七八九十]+、)|(?:（[一二三四五六七八九十]+）)|"
    r"(?:\([一二三四五六七八九十]+\))|(?:\d+[.、]))\s*(.*)"
)


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]", "", text)
    return text.strip()


def iter_block_items(parent):
    if isinstance(parent, _Document):
        parent_elm = parent.element.body
    elif isinstance(parent, _Cell):
        parent_elm = parent._tc
    else:
        raise ValueError("Unsupported document parent")

    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_structure_path(*parts: str) -> str:
    return " > ".join(part for part in parts if part)


def split_oversized_lines(lines: List[str], chunk_size_limit: int) -> List[List[str]]:
    groups: List[List[str]] = []
    current: List[str] = []
    current_length = 0
    for line in lines:
        line_length = len(line)
        if current and current_length + line_length > chunk_size_limit:
            groups.append(current)
            current = []
            current_length = 0
        current.append(line)
        current_length += line_length
    if current:
        groups.append(current)
    return groups


def build_chunk_record(
    *,
    lines: List[str],
    structure_level: str,
    chapter_title: str = "",
    section_title: str = "",
    article_reference: str = "",
    clause_index: str = "",
    item_index: str = "",
    fallback_path: str = "",
    split_index: int = 1,
    split_total: int = 1,
) -> dict[str, object]:
    content = "\n".join(line for line in lines if line).strip()
    structure_path = make_structure_path(chapter_title, section_title, article_reference, fallback_path)
    if split_total > 1:
        split_suffix = f"part {split_index}/{split_total}"
        structure_path = make_structure_path(structure_path, split_suffix)
    return {
        "content": content,
        "chunk_hash": text_hash(content),
        "structure_level": structure_level,
        "structure_path": structure_path,
        "chapter_title": chapter_title,
        "section_title": section_title,
        "article_reference": article_reference,
        "clause_index": clause_index,
        "item_index": item_index,
        "split_index": split_index,
        "split_total": split_total,
    }


def append_chunk(records: list[dict[str, object]], seen_hashes: set[str], record: dict[str, object]) -> None:
    content = str(record.get("content", "") or "").strip()
    if not content:
        return
    chunk_hash = str(record.get("chunk_hash", "") or text_hash(content))
    if chunk_hash in seen_hashes:
        return
    seen_hashes.add(chunk_hash)
    records.append(record)


def emit_logical_chunk(
    records: list[dict[str, object]],
    seen_hashes: set[str],
    *,
    lines: List[str],
    structure_level: str,
    chunk_size_limit: int,
    chapter_title: str = "",
    section_title: str = "",
    article_reference: str = "",
    clause_index: str = "",
    item_index: str = "",
    fallback_path: str = "",
) -> None:
    if not lines:
        return
    groups = split_oversized_lines(lines, chunk_size_limit=chunk_size_limit)
    for index, group in enumerate(groups, start=1):
        append_chunk(
            records,
            seen_hashes,
            build_chunk_record(
                lines=group,
                structure_level=structure_level,
                chapter_title=chapter_title,
                section_title=section_title,
                article_reference=article_reference,
                clause_index=clause_index,
                item_index=item_index,
                fallback_path=fallback_path,
                split_index=index,
                split_total=len(groups),
            ),
        )


def chunk_text_lines_structured(full_text: List[str], chunk_size_limit: int = 1000) -> List[dict[str, object]]:
    records: list[dict[str, object]] = []
    seen_hashes: set[str] = set()
    chapter_title = ""
    section_title = ""
    current_article = ""
    current_lines: list[str] = []
    current_item = ""
    current_item_lines: list[str] = []
    fallback_lines: list[str] = []
    fallback_counter = 1

    def flush_article() -> None:
        nonlocal current_article, current_lines
        emit_logical_chunk(
            records,
            seen_hashes,
            lines=current_lines,
            structure_level="article",
            chunk_size_limit=chunk_size_limit,
            chapter_title=chapter_title,
            section_title=section_title,
            article_reference=current_article,
        )
        current_article = ""
        current_lines = []

    def flush_item() -> None:
        nonlocal current_item, current_item_lines
        emit_logical_chunk(
            records,
            seen_hashes,
            lines=current_item_lines,
            structure_level="item",
            chunk_size_limit=chunk_size_limit,
            chapter_title=chapter_title,
            section_title=section_title,
            item_index=current_item,
        )
        current_item = ""
        current_item_lines = []

    def flush_fallback() -> None:
        nonlocal fallback_lines, fallback_counter
        if not fallback_lines:
            return
        emit_logical_chunk(
            records,
            seen_hashes,
            lines=fallback_lines,
            structure_level="paragraph",
            chunk_size_limit=chunk_size_limit,
            chapter_title=chapter_title,
            section_title=section_title,
            fallback_path=f"paragraph {fallback_counter}",
        )
        fallback_lines = []
        fallback_counter += 1

    for raw_line in full_text:
        line = clean_text(raw_line)
        if not line:
            continue

        if CHAPTER_PATTERN.match(line):
            flush_article()
            flush_item()
            flush_fallback()
            chapter_title = line
            section_title = ""
            continue

        if SECTION_PATTERN.match(line):
            flush_article()
            flush_item()
            flush_fallback()
            section_title = line
            continue

        article_match = ARTICLE_PATTERN.match(line)
        if article_match:
            flush_article()
            flush_item()
            flush_fallback()
            current_article = article_match.group(1)
            current_lines = [line]
            continue

        item_match = ITEM_PATTERN.match(line)
        if item_match:
            if current_lines:
                current_lines.append(line)
                continue
            flush_item()
            flush_fallback()
            current_item = item_match.group(1)
            current_item_lines = [line]
            continue

        if current_lines:
            current_lines.append(line)
        elif current_item_lines:
            current_item_lines.append(line)
        else:
            fallback_lines.append(line)

    flush_article()
    flush_item()
    flush_fallback()
    return records


def chunk_text_lines(full_text: List[str], chunk_size_limit: int = 1000) -> List[str]:
    return [
        str(chunk["content"])
        for chunk in chunk_text_lines_structured(full_text, chunk_size_limit=chunk_size_limit)
    ]


def load_docx_lines(file_path: str) -> List[str]:
    if not os.path.exists(file_path):
        print(f"Error: file not found -> {file_path}")
        return []

    try:
        doc = Document(file_path)
    except Exception as exc:
        print(f"Failed to read docx: {exc}")
        return []

    full_text = []
    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            cleaned = clean_text(block.text)
            if cleaned:
                full_text.append(cleaned)
        elif isinstance(block, Table):
            for row in block.rows:
                row_cells = [clean_text(cell.text) for cell in row.cells]
                if any(row_cells):
                    full_text.append(f"[TABLE] {' | '.join(row_cells)}")
    return full_text


def load_pdf_lines(file_path: str) -> List[str]:
    if not os.path.exists(file_path):
        print(f"Error: file not found -> {file_path}")
        return []

    try:
        import fitz
    except Exception as exc:
        print(f"PDF dependency unavailable: {exc}")
        return []

    full_text = []
    ocr_warning_printed = False
    try:
        with fitz.open(file_path) as pdf:
            for page in pdf:
                text = page.get_text("text") or ""
                lines = [clean_text(line) for line in text.splitlines()]
                lines = [line for line in lines if line]

                if pdf_page_needs_ocr(lines):
                    ocr_lines = try_ocr_pdf_page(page)
                    if ocr_lines:
                        lines = ocr_lines
                    elif not ocr_warning_printed:
                        print("Warning: no available Tesseract/tessdata detected; scanned PDFs cannot be OCRed.")
                        ocr_warning_printed = True

                for line in lines:
                    cleaned = clean_text(line)
                    if cleaned:
                        full_text.append(cleaned)
    except Exception as exc:
        print(f"Failed to read PDF: {exc}")
        return []
    return full_text


def pdf_page_needs_ocr(lines: List[str]) -> bool:
    if not lines:
        return True
    joined = "".join(lines).strip()
    return len(joined) < DEFAULT_PDF_OCR_MIN_TEXT


def _pdf_page_needs_ocr(lines: List[str]) -> bool:
    return pdf_page_needs_ocr(lines)


def resolve_tessdata_path() -> str | None:
    env_path = str(os.environ.get("TESSDATA_PREFIX", "") or "").strip()
    if env_path and Path(env_path).exists():
        return env_path

    for path in KNOWN_TESSDATA_DIRS:
        if Path(path).exists():
            return path
    return None


def try_ocr_pdf_page(page) -> List[str]:
    tessdata = resolve_tessdata_path()
    if not tessdata:
        return []

    try:
        textpage = page.get_textpage_ocr(
            language=DEFAULT_PDF_OCR_LANGUAGE,
            dpi=DEFAULT_PDF_OCR_DPI,
            full=True,
            tessdata=tessdata,
        )
        text = page.get_text("text", textpage=textpage) or ""
    except Exception as exc:
        print(f"OCR failed: {exc}")
        return []

    lines = [clean_text(line) for line in text.splitlines()]
    return [line for line in lines if line]


def load_and_chunk_docx_structured(file_path: str, chunk_size_limit: int = 1000) -> List[dict[str, object]]:
    full_text = load_docx_lines(file_path)
    chunks = chunk_text_lines_structured(full_text, chunk_size_limit=chunk_size_limit)
    print(f"Loaded {os.path.basename(file_path)}, lines={len(full_text)}, chunks={len(chunks)}")
    return chunks


def load_and_chunk_pdf_structured(file_path: str, chunk_size_limit: int = 1000) -> List[dict[str, object]]:
    full_text = load_pdf_lines(file_path)
    chunks = chunk_text_lines_structured(full_text, chunk_size_limit=chunk_size_limit)
    print(f"Loaded {os.path.basename(file_path)}, lines={len(full_text)}, chunks={len(chunks)}")
    return chunks


def load_and_chunk_document_structured(file_path: str, chunk_size_limit: int = 1000) -> List[dict[str, object]]:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".docx":
        return load_and_chunk_docx_structured(file_path, chunk_size_limit=chunk_size_limit)
    if suffix == ".pdf":
        return load_and_chunk_pdf_structured(file_path, chunk_size_limit=chunk_size_limit)
    print(f"Unsupported file type: {file_path}")
    return []


def load_and_chunk_docx(file_path: str, chunk_size_limit: int = 1000) -> List[str]:
    return [
        str(chunk["content"])
        for chunk in load_and_chunk_docx_structured(file_path, chunk_size_limit=chunk_size_limit)
    ]


def load_and_chunk_pdf(file_path: str, chunk_size_limit: int = 1000) -> List[str]:
    return [
        str(chunk["content"])
        for chunk in load_and_chunk_pdf_structured(file_path, chunk_size_limit=chunk_size_limit)
    ]


def load_and_chunk_document(file_path: str, chunk_size_limit: int = 1000) -> List[str]:
    return [
        str(chunk["content"])
        for chunk in load_and_chunk_document_structured(file_path, chunk_size_limit=chunk_size_limit)
    ]


if __name__ == "__main__":
    print("Data loader loaded")
