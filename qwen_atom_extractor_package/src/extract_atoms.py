import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

try:
    from .data_loader import load_and_chunk_document, load_and_chunk_document_structured
    from .dictionary_builder import build_entity_dictionary
    from .prompt import build_stage1_prompt, build_stage2_prompt, build_stage3_ee_prompt
    from .qwen_client import call_qwen, get_default_model, normalize_api_config
    from .schema import EventAssemblyResult, generate_atom_id
except ImportError:
    from data_loader import load_and_chunk_document, load_and_chunk_document_structured
    from dictionary_builder import build_entity_dictionary
    from prompt import build_stage1_prompt, build_stage2_prompt, build_stage3_ee_prompt
    from qwen_client import call_qwen, get_default_model, normalize_api_config
    from schema import EventAssemblyResult, generate_atom_id


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "legal_atoms_extracted.jsonl"
SUPPORTED_EXTENSIONS = {".docx", ".pdf"}

WIDE_ATOM_FIELDS = [
    "atom_id",
    "source_document",
    "source_file",
    "document_hash",
    "chunk_index",
    "chunk_hash",
    "structure_level",
    "structure_path",
    "chapter_title",
    "section_title",
    "article_reference",
    "article_title",
    "clause_index",
    "item_index",
    "content_original",
    "rule_type",
    "relation_type",
    "parent_atom_id",
    "is_exception",
    "is_exclusion",
    "is_ambiguous",
    "review_reason",
    "confidence",
    "who",
    "who_terms",
    "who_normalized",
    "what",
    "what_terms",
    "what_normalized",
    "when",
    "when_terms",
    "when_normalized",
    "where",
    "where_terms",
    "where_normalized",
    "how",
    "condition",
    "exception",
    "prohibition",
    "obligation",
    "permission",
    "procedure",
    "material_requirement",
    "time_limit",
    "amount_threshold",
    "legal_level",
    "issuer",
    "publish_date",
    "effective_date",
    "status",
    "source_url",
    "business_topic",
    "business_scene",
    "risk_level",
    "evidence_role",
    "extraction_status",
    "error",
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_json_string(raw_str: str) -> str:
    if not raw_str:
        return ""
    cleaned = re.sub(r"```json\s*", "", raw_str)
    cleaned = re.sub(r"```\s*", "", cleaned)
    return cleaned.strip()


def resolve_entity_dict_path() -> Path:
    data_dir = PROJECT_ROOT / "data"
    candidates = sorted(data_dir.glob("*entity_table_unified_v3.xlsx"))
    if not candidates:
        raise FileNotFoundError("Could not find entity dictionary xlsx under data/.")
    return candidates[0]


def extract_3stage_with_retry(
    text_chunk: str,
    source_filename: str,
    entity_dict: dict[str, list[str]],
    model: str | None = None,
    max_retries: int = 3,
    api_config: dict[str, str] | None = None,
) -> list[dict[str, object]]:
    selected_model = model or get_default_model()
    for attempt in range(max_retries):
        try:
            stage1_prompt = build_stage1_prompt(text_chunk)
            stage1_response = call_qwen(stage1_prompt, model=selected_model, timeout=600, api_config=api_config)
            if not stage1_response or stage1_response.strip() in {"?", "[]", "无"}:
                return []

            identified_categories = [cat.strip() for cat in stage1_response.split(",") if cat.strip()]
            all_extracted_entities: list[dict[str, object]] = []
            for category in identified_categories:
                reference_words = entity_dict.get(category, [])
                stage2_prompt = build_stage2_prompt(text_chunk, category, reference_words)
                stage2_response = call_qwen(stage2_prompt, model=selected_model, timeout=600, api_config=api_config)
                json_str = clean_json_string(stage2_response)
                if not json_str or json_str == "[]":
                    continue
                try:
                    parsed_entities = json.loads(json_str)
                    if isinstance(parsed_entities, list):
                        all_extracted_entities.extend(parsed_entities)
                except json.JSONDecodeError:
                    continue

            if not all_extracted_entities:
                return []

            ner_entities_json = json.dumps(all_extracted_entities, ensure_ascii=False)
            stage3_prompt = build_stage3_ee_prompt(text_chunk, ner_entities_json)
            stage3_response = call_qwen(stage3_prompt, model=selected_model, timeout=600, api_config=api_config)
            final_data = json.loads(clean_json_string(stage3_response))
            result = EventAssemblyResult.model_validate(final_data)

            clean_source = Path(source_filename).stem.replace("(1)", "")
            atoms = []
            for atom in result.atoms:
                atom_dict = atom.model_dump()
                atom_dict["source_document"] = clean_source
                atoms.append(atom_dict)
            return atoms
        except Exception as exc:
            if attempt + 1 >= max_retries:
                raise exc
            time.sleep(2)
    return []


def flatten_atom_rows(atom_rows: list[dict[str, object]], counter_start: int = 1) -> tuple[list[dict[str, object]], int]:
    rows = []
    counter = counter_start
    for atom_row in atom_rows:
        item = dict(atom_row)
        behavior = item.pop("behavior_struct", None)
        if isinstance(behavior, dict):
            item["who"] = behavior.get("who")
            item["when"] = behavior.get("when")
            item["where"] = behavior.get("where")
            item["what"] = behavior.get("what")
            item["how"] = behavior.get("how")
        source = str(item.get("source_document", "UNKNOWN_SOURCE") or "UNKNOWN_SOURCE")
        rule_type = str(item.get("rule_type", "UNKNOWN") or "UNKNOWN")
        item["atom_id"] = generate_atom_id(source, rule_type, counter)
        rows.append(item)
        counter += 1
    return rows, counter


def empty_wide_row() -> dict[str, object]:
    return {field: "" for field in WIDE_ATOM_FIELDS}


def build_empty_atom_row(
    *,
    atom_id: str,
    source_document: str,
    source_file: str,
    document_hash: str,
    chunk_index: int,
    chunk_hash: str,
    content_original: str,
    structure_level: str = "",
    structure_path: str = "",
    chapter_title: str = "",
    section_title: str = "",
    article_reference: str = "",
    clause_index: str = "",
    item_index: str = "",
    extraction_status: str = "pending",
    error: str = "",
) -> dict[str, object]:
    row = empty_wide_row()
    row.update(
        {
            "atom_id": atom_id,
            "source_document": source_document,
            "source_file": source_file,
            "document_hash": document_hash,
            "chunk_index": chunk_index,
            "chunk_hash": chunk_hash,
            "structure_level": structure_level,
            "structure_path": structure_path,
            "chapter_title": chapter_title,
            "section_title": section_title,
            "article_reference": article_reference,
            "clause_index": clause_index,
            "item_index": item_index,
            "content_original": content_original,
            "extraction_status": extraction_status,
            "error": error,
        }
    )
    return row


def collect_input_documents(input_path: Path, keywords: Iterable[str] | None = None) -> list[Path]:
    keywords = [str(keyword).strip() for keyword in (keywords or []) if str(keyword).strip()]
    if input_path.is_file():
        candidates = [input_path]
    elif input_path.is_dir():
        candidates = sorted(
            path
            for path in input_path.iterdir()
            if path.is_file()
            and not path.name.startswith("~$")
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    if keywords:
        candidates = [path for path in candidates if any(keyword in path.name for keyword in keywords)]
    return candidates


def normalize_source_document(path: Path) -> str:
    return path.stem.replace("(1)", "").strip()


def normalize_atom_row(
    raw_row: dict[str, object],
    *,
    source_file: str,
    document_hash: str,
    chunk_index: int,
    chunk_hash: str,
    content_original: str,
    chunk_meta: dict[str, object] | None = None,
) -> dict[str, object]:
    row = empty_wide_row()
    chunk_meta = chunk_meta or {}
    relation_type = str(raw_row.get("relation_type", "") or "").strip()
    rule_type = str(raw_row.get("rule_type", "") or "").strip()
    row.update(
        {
            "atom_id": str(raw_row.get("atom_id", "") or "").strip(),
            "source_document": str(raw_row.get("source_document", "") or "").strip(),
            "source_file": source_file,
            "document_hash": document_hash,
            "chunk_index": chunk_index,
            "chunk_hash": chunk_hash,
            "structure_level": str(chunk_meta.get("structure_level", "") or "").strip(),
            "structure_path": str(chunk_meta.get("structure_path", "") or "").strip(),
            "chapter_title": str(chunk_meta.get("chapter_title", "") or "").strip(),
            "section_title": str(chunk_meta.get("section_title", "") or "").strip(),
            "article_reference": str(
                raw_row.get("article_reference", "") or chunk_meta.get("article_reference", "") or ""
            ).strip(),
            "clause_index": str(chunk_meta.get("clause_index", "") or "").strip(),
            "item_index": str(chunk_meta.get("item_index", "") or "").strip(),
            "content_original": str(raw_row.get("content_original", "") or content_original).strip(),
            "rule_type": rule_type,
            "relation_type": relation_type,
            "parent_atom_id": str(raw_row.get("parent_atom_id", "") or "").strip(),
            "is_exception": relation_type == "EXCEPTION",
            "is_exclusion": relation_type == "EXCLUSION",
            "is_ambiguous": bool(raw_row.get("is_ambiguous", False)),
            "review_reason": str(raw_row.get("review_reason", "") or "").strip(),
            "confidence": str(raw_row.get("confidence", "") or "").strip(),
            "who": str(raw_row.get("who", "") or "").strip(),
            "what": str(raw_row.get("what", "") or "").strip(),
            "when": str(raw_row.get("when", "") or "").strip(),
            "where": str(raw_row.get("where", "") or "").strip(),
            "how": str(raw_row.get("how", "") or "").strip(),
            "extraction_status": "ok",
            "error": "",
        }
    )
    return row


def write_rows(rows: list[dict[str, object]], output_path: Path, output_format: str) -> None:
    output_format = output_format.lower()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_rows = [{field: row.get(field, "") for field in WIDE_ATOM_FIELDS} for row in rows]

    if output_format == "jsonl":
        with output_path.open("w", encoding="utf-8") as handle:
            for row in normalized_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return

    if output_format == "json":
        output_path.write_text(
            json.dumps(normalized_rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return

    if output_format == "xlsx":
        pd.DataFrame(normalized_rows, columns=WIDE_ATOM_FIELDS).to_excel(output_path, index=False)
        return

    raise ValueError(f"Unsupported output format: {output_format}")


def extract_documents(
    *,
    documents: list[Path],
    dry_run: bool = False,
    model: str | None = None,
    max_chunks_per_doc: int = 0,
    api_config: dict[str, str] | None = None,
    chunk_loader: Callable[[str], list[str]] = load_and_chunk_document,
    structured_chunk_loader: Callable[[str], list[dict[str, object]]] | None = load_and_chunk_document_structured,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if not dry_run:
        entity_dict = build_entity_dictionary(str(resolve_entity_dict_path()))
    else:
        entity_dict = None
    global_counter = 1

    for document in documents:
        source_document = normalize_source_document(document)
        source_file = document.name
        document_hash = sha256_file(document)
        if structured_chunk_loader is not None and chunk_loader is load_and_chunk_document:
            chunk_records = structured_chunk_loader(str(document))
        else:
            chunk_records = [{"content": chunk, "chunk_hash": sha256_text(chunk)} for chunk in chunk_loader(str(document))]
        seen_chunk_hashes: set[str] = set()
        deduped_chunk_records = []
        for chunk_record in chunk_records:
            chunk_content = str(chunk_record.get("content", "") or "")
            chunk_hash = str(chunk_record.get("chunk_hash", "") or sha256_text(chunk_content))
            if not chunk_content.strip() or chunk_hash in seen_chunk_hashes:
                continue
            seen_chunk_hashes.add(chunk_hash)
            normalized_record = dict(chunk_record)
            normalized_record["chunk_hash"] = chunk_hash
            deduped_chunk_records.append(normalized_record)
        if max_chunks_per_doc and max_chunks_per_doc > 0:
            deduped_chunk_records = deduped_chunk_records[:max_chunks_per_doc]

        for chunk_index, chunk_record in enumerate(deduped_chunk_records, start=1):
            chunk = str(chunk_record.get("content", "") or "")
            chunk_hash = str(chunk_record.get("chunk_hash", "") or sha256_text(chunk))
            if dry_run:
                rows.append(
                    build_empty_atom_row(
                        atom_id=f"DRY-{len(rows) + 1:05d}",
                        source_document=source_document,
                        source_file=source_file,
                        document_hash=document_hash,
                        chunk_index=chunk_index,
                        chunk_hash=chunk_hash,
                        content_original=chunk,
                        structure_level=str(chunk_record.get("structure_level", "") or ""),
                        structure_path=str(chunk_record.get("structure_path", "") or ""),
                        chapter_title=str(chunk_record.get("chapter_title", "") or ""),
                        section_title=str(chunk_record.get("section_title", "") or ""),
                        article_reference=str(chunk_record.get("article_reference", "") or ""),
                        clause_index=str(chunk_record.get("clause_index", "") or ""),
                        item_index=str(chunk_record.get("item_index", "") or ""),
                        extraction_status="dry_run",
                    )
                )
                continue

            try:
                atoms = extract_3stage_with_retry(
                    chunk,
                    source_file,
                    entity_dict,
                    model=model,
                    api_config=api_config,
                )
                atom_rows, global_counter = flatten_atom_rows(atoms, global_counter)
                for atom_row in atom_rows:
                    rows.append(
                        normalize_atom_row(
                            atom_row,
                            source_file=source_file,
                            document_hash=document_hash,
                            chunk_index=chunk_index,
                            chunk_hash=chunk_hash,
                            content_original=chunk,
                            chunk_meta=chunk_record,
                        )
                    )
            except Exception as exc:
                rows.append(
                    build_empty_atom_row(
                        atom_id=f"ERR-{len(rows) + 1:05d}",
                        source_document=source_document,
                        source_file=source_file,
                        document_hash=document_hash,
                        chunk_index=chunk_index,
                        chunk_hash=chunk_hash,
                        content_original=chunk,
                        structure_level=str(chunk_record.get("structure_level", "") or ""),
                        structure_path=str(chunk_record.get("structure_path", "") or ""),
                        chapter_title=str(chunk_record.get("chapter_title", "") or ""),
                        section_title=str(chunk_record.get("section_title", "") or ""),
                        article_reference=str(chunk_record.get("article_reference", "") or ""),
                        clause_index=str(chunk_record.get("clause_index", "") or ""),
                        item_index=str(chunk_record.get("item_index", "") or ""),
                        extraction_status="error",
                        error=str(exc),
                    )
                )

    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract wide-schema financial regulation atoms from docx/pdf documents."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT_DIR), help="Input docx/pdf file or directory.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output path.")
    parser.add_argument("--format", choices=["jsonl", "json", "xlsx"], default="jsonl")
    parser.add_argument("--doc-keyword", action="append", dest="doc_keywords", help="Repeatable filename filter.")
    parser.add_argument("--model", default=None, help="Model name. Defaults to QWEN_MODEL.")
    parser.add_argument("--api-key", default=None, help="Optional API key override. Prefer environment variables.")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL override.")
    parser.add_argument("--qwen-api-key", default=None, help="Qwen/DashScope API key override.")
    parser.add_argument("--qwen-base-url", default=None, help="Qwen OpenAI-compatible base URL override.")
    parser.add_argument("--qwen-model", default=None, help="Qwen model override, for example qwen-plus.")
    parser.add_argument("--max-docs", type=int, default=0, help="Limit number of input documents.")
    parser.add_argument("--max-chunks-per-doc", type=int, default=0, help="Limit chunks per document.")
    parser.add_argument("--dry-run", action="store_true", help="Parse and chunk documents without calling the model.")
    return parser


def main(argv: list[str] | None = None) -> Path:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input)
    output_path = Path(args.output)
    documents = collect_input_documents(input_path, keywords=args.doc_keywords)
    if args.max_docs and args.max_docs > 0:
        documents = documents[: args.max_docs]
    if not documents:
        raise FileNotFoundError(f"No supported documents matched input: {input_path}")

    selected_model = args.qwen_model or args.model
    api_config = normalize_api_config(
        api_key=args.qwen_api_key or args.api_key,
        base_url=args.qwen_base_url or args.base_url,
        model=selected_model,
    )
    rows = extract_documents(
        documents=documents,
        dry_run=args.dry_run,
        model=selected_model,
        max_chunks_per_doc=args.max_chunks_per_doc,
        api_config=api_config,
    )
    write_rows(rows, output_path, args.format)
    print(f"documents={len(documents)} rows={len(rows)} output={output_path}")
    return output_path


if __name__ == "__main__":
    main()
