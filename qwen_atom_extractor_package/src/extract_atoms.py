import argparse
import hashlib
import json
import time
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError, as_completed
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

try:
    from .data_loader import load_and_chunk_document, load_and_chunk_document_structured
    from .dictionary_builder import build_entity_dictionary
    from .qwen_client import call_qwen, normalize_api_config
except ImportError:
    from data_loader import load_and_chunk_document, load_and_chunk_document_structured
    from dictionary_builder import build_entity_dictionary
    from qwen_client import call_qwen, normalize_api_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "legal_atoms_extracted.jsonl"
SUPPORTED_EXTENSIONS = {".docx", ".pdf"}
COMPLETED_EXTRACTION_STATUSES = {"ok", "no_atoms", "dry_run", "pending", ""}
ERROR_EXTRACTION_STATUSES = {"error"}
EXTRACTION_MODES = {"staged", "direct"}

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


def load_extraction_runtime():
    try:
        from .main import extract_3stage_with_retry, flatten_atom_rows, resolve_entity_dict_path
    except ImportError:
        src_dir = str(PROJECT_ROOT / "src")
        if src_dir not in sys.path:
            sys.path.insert(0, src_dir)
        from main import extract_3stage_with_retry, flatten_atom_rows, resolve_entity_dict_path

    return extract_3stage_with_retry, flatten_atom_rows, resolve_entity_dict_path


def clean_json_string(raw_str: str) -> str:
    if not raw_str:
        return ""
    cleaned = raw_str.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        cleaned = cleaned.removesuffix("```").strip()
    return cleaned


def build_direct_extraction_prompt(text_chunk: str) -> str:
    return f"""你是一名金融法规知识图谱抽取工程师。请从下面的法规原文片段中抽取可用于构建知识图谱的原子规则。

抽取目标：
1. 每条原子规则必须尽量包含 4W1H：who, what, when, where, how。
2. 支持监管规则关系：DEFAULT, EXCEPTION, EXCLUSION；如存在但书、除外、例外，请拆成独立 atom 并填写 parent_atom_id。
3. rule_type 必须从以下值中选择：
   OBL_MANDATORY, PRO_FORBIDDEN, PER_AUTH, EVT_TRIGGER, VAL_THRESHOLD, PRC_FLOW, OBL_ONGOING, RPT_DISCLOSURE。
4. 如果文本没有可抽取的实质性监管规则，返回 {{"atoms":[]}}。
5. 不要臆造原文不存在的主体、条件、期限、金额或程序。
6. 若存在模糊词、缺少处罚/期限/条件等关键参数，设置 is_ambiguous=true，并填写 review_reason 为 AMBIGUOUS_TEXT 或 MISSING_PARAM，否则为 NONE。

请只输出合法 JSON 对象，不要输出 Markdown、解释或代码块。结构如下：
{{
  "atoms": [
    {{
      "temp_id": "1",
      "rule_type": "OBL_MANDATORY",
      "relation_type": "DEFAULT",
      "parent_atom_id": null,
      "is_ambiguous": false,
      "review_reason": "NONE",
      "confidence": "0.80",
      "who": "执行主体或适用主体；没有则填未指定",
      "what": "核心对象/事项；没有则填未指定",
      "when": "时间、期限或触发时点；没有则填未指定",
      "where": "适用场景、地域或系统；没有则填未指定",
      "how": "具体义务、禁止、许可、程序或阈值",
      "condition": "适用条件；没有则为空字符串",
      "exception": "例外条件；没有则为空字符串",
      "prohibition": "禁止内容；没有则为空字符串",
      "obligation": "义务内容；没有则为空字符串",
      "permission": "授权/许可内容；没有则为空字符串",
      "procedure": "程序要求；没有则为空字符串",
      "material_requirement": "材料要求；没有则为空字符串",
      "time_limit": "期限要求；没有则为空字符串",
      "amount_threshold": "金额/比例/数量阈值；没有则为空字符串",
      "legal_level": "法律层级；没有则为空字符串",
      "issuer": "发文机构；没有则为空字符串",
      "publish_date": "发布日期；没有则为空字符串",
      "effective_date": "施行日期；没有则为空字符串",
      "status": "有效/废止/修订/未知；没有则为空字符串",
      "business_topic": "业务主题；没有则为空字符串",
      "business_scene": "业务场景；没有则为空字符串",
      "risk_level": "高/中/低/未知；没有则为空字符串",
      "evidence_role": "rule/evidence/definition/exception/procedure/threshold",
      "content_original": "对应的最小原文证据"
    }}
  ]
}}

法规原文片段：
{text_chunk}
"""


def extract_direct_with_retry(
    text_chunk: str,
    source_filename: str,
    model: str | None = None,
    max_retries: int = 3,
    api_config: dict[str, str] | None = None,
    request_timeout: int = 300,
) -> list[dict[str, object]]:
    for attempt in range(max_retries):
        try:
            response = call_qwen(
                build_direct_extraction_prompt(text_chunk),
                model=model,
                timeout=request_timeout,
                api_config=api_config,
            )
            payload = json.loads(clean_json_string(response))
            atoms = payload.get("atoms", []) if isinstance(payload, dict) else []
            if not isinstance(atoms, list):
                return []
            clean_source = Path(source_filename).stem.replace("(1)", "").strip()
            normalized_atoms: list[dict[str, object]] = []
            for atom in atoms:
                if not isinstance(atom, dict):
                    continue
                item = dict(atom)
                item["source_document"] = str(item.get("source_document") or clean_source)
                normalized_atoms.append(item)
            return normalized_atoms
        except Exception as exc:
            print(f"    [Direct retry {attempt + 1}/{max_retries}] {exc}", flush=True)
            time.sleep(2)
            if attempt + 1 >= max_retries:
                raise
    return []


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


def collect_input_documents(
    input_path: Path,
    keywords: Iterable[str] | None = None,
    exclude_keywords: Iterable[str] | None = None,
) -> list[Path]:
    keywords = [str(keyword).strip() for keyword in (keywords or []) if str(keyword).strip()]
    exclude_keywords = [str(keyword).strip() for keyword in (exclude_keywords or []) if str(keyword).strip()]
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
    if exclude_keywords:
        candidates = [path for path in candidates if not any(keyword in path.name for keyword in exclude_keywords)]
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
    raw_relation_type = raw_row.get("relation_type", "") or ""
    if hasattr(raw_relation_type, "value"):
        raw_relation_type = raw_relation_type.value
    relation_type = str(raw_relation_type).replace("RelationType.", "").strip()
    rule_type = str(raw_row.get("rule_type", "") or "").strip()
    raw_review_reason = raw_row.get("review_reason", "") or ""
    if hasattr(raw_review_reason, "value"):
        raw_review_reason = raw_review_reason.value
    review_reason = str(raw_review_reason).replace("ReviewReason.", "").strip()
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
            "review_reason": review_reason,
            "confidence": str(raw_row.get("confidence", "") or "").strip(),
            "who": str(raw_row.get("who", "") or "").strip(),
            "who_terms": raw_row.get("who_terms", "") or "",
            "who_normalized": raw_row.get("who_normalized", "") or "",
            "what": str(raw_row.get("what", "") or "").strip(),
            "what_terms": raw_row.get("what_terms", "") or "",
            "what_normalized": raw_row.get("what_normalized", "") or "",
            "when": str(raw_row.get("when", "") or "").strip(),
            "when_terms": raw_row.get("when_terms", "") or "",
            "when_normalized": raw_row.get("when_normalized", "") or "",
            "where": str(raw_row.get("where", "") or "").strip(),
            "where_terms": raw_row.get("where_terms", "") or "",
            "where_normalized": raw_row.get("where_normalized", "") or "",
            "how": str(raw_row.get("how", "") or "").strip(),
            "condition": str(raw_row.get("condition", "") or "").strip(),
            "exception": str(raw_row.get("exception", "") or "").strip(),
            "prohibition": str(raw_row.get("prohibition", "") or "").strip(),
            "obligation": str(raw_row.get("obligation", "") or "").strip(),
            "permission": str(raw_row.get("permission", "") or "").strip(),
            "procedure": str(raw_row.get("procedure", "") or "").strip(),
            "material_requirement": str(raw_row.get("material_requirement", "") or "").strip(),
            "time_limit": str(raw_row.get("time_limit", "") or "").strip(),
            "amount_threshold": str(raw_row.get("amount_threshold", "") or "").strip(),
            "legal_level": str(raw_row.get("legal_level", "") or "").strip(),
            "issuer": str(raw_row.get("issuer", "") or "").strip(),
            "publish_date": str(raw_row.get("publish_date", "") or "").strip(),
            "effective_date": str(raw_row.get("effective_date", "") or "").strip(),
            "status": str(raw_row.get("status", "") or "").strip(),
            "source_url": str(raw_row.get("source_url", "") or "").strip(),
            "business_topic": str(raw_row.get("business_topic", "") or "").strip(),
            "business_scene": str(raw_row.get("business_scene", "") or "").strip(),
            "risk_level": str(raw_row.get("risk_level", "") or "").strip(),
            "evidence_role": str(raw_row.get("evidence_role", "") or "").strip(),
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


def normalize_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{field: row.get(field, "") for field in WIDE_ATOM_FIELDS} for row in rows]


def append_rows_jsonl(rows: list[dict[str, object]], output_path: Path) -> None:
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        for row in normalize_rows(rows):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def load_completed_chunk_keys(output_path: Path, include_errors: bool = False) -> set[tuple[str, str]]:
    completed: set[tuple[str, str]] = set()
    if not output_path.exists():
        return completed
    with output_path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            document_hash = str(row.get("document_hash", "") or "").strip()
            chunk_hash = str(row.get("chunk_hash", "") or "").strip()
            extraction_status = str(row.get("extraction_status", "") or "").strip()
            completed_statuses = set(COMPLETED_EXTRACTION_STATUSES)
            if include_errors:
                completed_statuses.update(ERROR_EXTRACTION_STATUSES)
            if document_hash and chunk_hash and extraction_status in completed_statuses:
                completed.add((document_hash, chunk_hash))
    return completed


def count_jsonl_rows(output_path: Path) -> int:
    if not output_path.exists():
        return 0
    with output_path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def run_with_optional_timeout(
    func: Callable[[], list[dict[str, object]]],
    timeout_seconds: float = 0,
) -> list[dict[str, object]]:
    if not timeout_seconds or timeout_seconds <= 0:
        return func()
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func)
        try:
            return future.result(timeout=timeout_seconds)
        except FutureTimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"chunk extraction timed out after {timeout_seconds} seconds") from exc


def build_chunk_error_row(
    *,
    rows_seen: int,
    source_document: str,
    source_file: str,
    document_hash: str,
    chunk_index: int,
    chunk_hash: str,
    content_original: str,
    chunk_meta: dict[str, object],
    exc: Exception,
) -> dict[str, object]:
    return build_empty_atom_row(
        atom_id=f"ERR-{rows_seen + 1:05d}",
        source_document=source_document,
        source_file=source_file,
        document_hash=document_hash,
        chunk_index=chunk_index,
        chunk_hash=chunk_hash,
        content_original=content_original,
        structure_level=str(chunk_meta.get("structure_level", "") or ""),
        structure_path=str(chunk_meta.get("structure_path", "") or ""),
        chapter_title=str(chunk_meta.get("chapter_title", "") or ""),
        section_title=str(chunk_meta.get("section_title", "") or ""),
        article_reference=str(chunk_meta.get("article_reference", "") or ""),
        clause_index=str(chunk_meta.get("clause_index", "") or ""),
        item_index=str(chunk_meta.get("item_index", "") or ""),
        extraction_status="error",
        error=f"{type(exc).__name__}: {exc}",
    )


def summarize_statuses(batch_rows: list[dict[str, object]]) -> dict[str, int]:
    status_summary: dict[str, int] = {}
    for row in batch_rows:
        status = str(row.get("extraction_status", "") or "")
        status_summary[status] = status_summary.get(status, 0) + 1
    return status_summary


def extract_documents(
    *,
    documents: list[Path],
    dry_run: bool = False,
    model: str | None = None,
    max_chunks_per_doc: int = 0,
    max_new_chunks: int = 0,
    max_workers: int = 1,
    max_retries: int = 3,
    request_timeout: int = 600,
    chunk_timeout: float = 0,
    extraction_mode: str = "staged",
    api_config: dict[str, str] | None = None,
    chunk_loader: Callable[[str], list[str]] = load_and_chunk_document,
    structured_chunk_loader: Callable[[str], list[dict[str, object]]] | None = load_and_chunk_document_structured,
    output_path: Path | None = None,
    stream_jsonl: bool = False,
    completed_chunk_keys: set[tuple[str, str]] | None = None,
    direct_extractor: Callable[..., list[dict[str, object]]] = extract_direct_with_retry,
) -> list[dict[str, object]]:
    if extraction_mode not in EXTRACTION_MODES:
        raise ValueError(f"Unsupported extraction mode: {extraction_mode}")
    rows: list[dict[str, object]] = []
    runtime = None if dry_run or extraction_mode == "direct" else load_extraction_runtime()
    if runtime:
        extract_3stage_with_retry, flatten_atom_rows, resolve_entity_dict_path = runtime
        entity_dict = build_entity_dictionary(str(resolve_entity_dict_path()))
    else:
        extract_3stage_with_retry = None
        flatten_atom_rows = None
        entity_dict = None
    global_counter = 1
    completed_chunk_keys = completed_chunk_keys or set()
    attempted_new_chunks = 0
    worker_count = max(1, int(max_workers or 1))
    emitted_row_count = count_jsonl_rows(output_path) if stream_jsonl and output_path else 0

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

        document_tasks: list[dict[str, object]] = []
        stop_after_document = False
        for chunk_index, chunk_record in enumerate(deduped_chunk_records, start=1):
            chunk = str(chunk_record.get("content", "") or "")
            chunk_hash = str(chunk_record.get("chunk_hash", "") or sha256_text(chunk))
            chunk_key = (document_hash, chunk_hash)
            if chunk_key in completed_chunk_keys:
                continue
            if max_new_chunks and attempted_new_chunks >= max_new_chunks:
                stop_after_document = True
                break
            print(
                f"[chunk] start document={source_file} chunk={chunk_index}/{len(deduped_chunk_records)}",
                flush=True,
            )
            attempted_new_chunks += 1
            chunk_started_at = time.monotonic()
            if dry_run:
                batch_rows: list[dict[str, object]] = []
                batch_rows.append(
                    build_empty_atom_row(
                        atom_id=f"DRY-{emitted_row_count + 1:05d}",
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
                if stream_jsonl and output_path:
                    append_rows_jsonl(batch_rows, output_path)
                    completed_chunk_keys.add(chunk_key)
                else:
                    rows.extend(batch_rows)
                emitted_row_count += len(batch_rows)
                elapsed = time.monotonic() - chunk_started_at
                print(
                    f"[chunk] done document={source_file} chunk={chunk_index}/{len(deduped_chunk_records)} "
                    f"rows={len(batch_rows)} statuses={{'dry_run': {len(batch_rows)}}} elapsed_sec={elapsed:.1f}",
                    flush=True,
                )
                continue

            document_tasks.append(
                {
                    "source_document": source_document,
                    "source_file": source_file,
                    "document_hash": document_hash,
                    "chunk_index": chunk_index,
                    "chunk_count": len(deduped_chunk_records),
                    "chunk": chunk,
                    "chunk_hash": chunk_hash,
                    "chunk_key": chunk_key,
                    "chunk_record": chunk_record,
                    "started_at": chunk_started_at,
                    "sequence": attempted_new_chunks,
                }
            )

        def run_model_task(task: dict[str, object]) -> list[dict[str, object]]:
            chunk = str(task["chunk"])
            source_file_for_task = str(task["source_file"])

            def run_model_extraction() -> list[dict[str, object]]:
                if extraction_mode == "direct":
                    return direct_extractor(
                        chunk,
                        source_file_for_task,
                        model=model,
                        max_retries=max_retries,
                        request_timeout=request_timeout,
                        api_config=api_config,
                    )
                return extract_3stage_with_retry(
                    chunk,
                    source_file_for_task,
                    entity_dict,
                    model=model,
                    max_retries=max_retries,
                    request_timeout=request_timeout,
                    api_config=api_config,
                )

            return run_with_optional_timeout(run_model_extraction, timeout_seconds=chunk_timeout)

        def finish_model_task(
            task: dict[str, object],
            atom_rows: list[dict[str, object]] | None = None,
            error: Exception | None = None,
        ) -> None:
            nonlocal global_counter, emitted_row_count
            chunk = str(task["chunk"])
            chunk_record = dict(task["chunk_record"])
            chunk_hash = str(task["chunk_hash"])
            chunk_index = int(task["chunk_index"])
            chunk_key = task["chunk_key"]
            source_document_for_task = str(task["source_document"])
            source_file_for_task = str(task["source_file"])
            document_hash_for_task = str(task["document_hash"])
            batch_rows: list[dict[str, object]] = []
            if error is not None:
                batch_rows.append(
                    build_chunk_error_row(
                        rows_seen=emitted_row_count,
                        source_document=source_document_for_task,
                        source_file=source_file_for_task,
                        document_hash=document_hash_for_task,
                        chunk_index=chunk_index,
                        chunk_hash=chunk_hash,
                        content_original=chunk,
                        chunk_meta=chunk_record,
                        exc=error,
                    )
                )
            else:
                extracted_rows = atom_rows or []
                if extraction_mode == "staged":
                    staged_rows, global_counter = flatten_atom_rows(extracted_rows, global_counter)
                    extracted_rows = staged_rows
                else:
                    for direct_row in extracted_rows:
                        direct_row.setdefault("atom_id", f"DIRECT-{global_counter:05d}")
                        global_counter += 1
                for atom_row in extracted_rows:
                    batch_rows.append(
                        normalize_atom_row(
                            atom_row,
                            source_file=source_file_for_task,
                            document_hash=document_hash_for_task,
                            chunk_index=chunk_index,
                            chunk_hash=chunk_hash,
                            content_original=chunk,
                            chunk_meta=chunk_record,
                        )
                    )
                if not batch_rows:
                    batch_rows.append(
                        build_empty_atom_row(
                            atom_id=f"EMPTY-{emitted_row_count + 1:05d}",
                            source_document=source_document_for_task,
                            source_file=source_file_for_task,
                            document_hash=document_hash_for_task,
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
                            extraction_status="no_atoms",
                        )
                    )
            if stream_jsonl and output_path:
                append_rows_jsonl(batch_rows, output_path)
                completed_chunk_keys.add(chunk_key)
            else:
                rows.extend(batch_rows)
            emitted_row_count += len(batch_rows)
            elapsed = time.monotonic() - float(task["started_at"])
            print(
                f"[chunk] done document={source_file_for_task} chunk={chunk_index}/{int(task['chunk_count'])} "
                f"rows={len(batch_rows)} statuses={summarize_statuses(batch_rows)} elapsed_sec={elapsed:.1f}",
                flush=True,
            )

        if document_tasks:
            if worker_count <= 1 or len(document_tasks) == 1:
                for task in document_tasks:
                    try:
                        finish_model_task(task, atom_rows=run_model_task(task))
                    except Exception as exc:
                        finish_model_task(task, error=exc)
            else:
                active_workers = min(worker_count, len(document_tasks))
                with ThreadPoolExecutor(max_workers=active_workers) as executor:
                    future_to_task = {executor.submit(run_model_task, task): task for task in document_tasks}
                    if stream_jsonl and output_path:
                        for future in as_completed(future_to_task):
                            task = future_to_task[future]
                            try:
                                finish_model_task(task, atom_rows=future.result())
                            except Exception as exc:
                                finish_model_task(task, error=exc)
                    else:
                        task_results: dict[int, tuple[list[dict[str, object]] | None, Exception | None]] = {}
                        for future in as_completed(future_to_task):
                            task = future_to_task[future]
                            sequence = int(task["sequence"])
                            try:
                                task_results[sequence] = (future.result(), None)
                            except Exception as exc:
                                task_results[sequence] = (None, exc)
                        for task in sorted(document_tasks, key=lambda item: int(item["sequence"])):
                            atom_rows, error = task_results[int(task["sequence"])]
                            finish_model_task(task, atom_rows=atom_rows, error=error)

        if stop_after_document:
            return rows

    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract wide-schema financial regulation atoms from docx/pdf documents."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT_DIR), help="Input docx/pdf file or directory.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output path.")
    parser.add_argument("--format", choices=["jsonl", "json", "xlsx"], default="jsonl")
    parser.add_argument("--doc-keyword", action="append", dest="doc_keywords", help="Repeatable filename filter.")
    parser.add_argument(
        "--exclude-doc-keyword",
        action="append",
        dest="exclude_doc_keywords",
        help="Repeatable filename exclusion filter.",
    )
    parser.add_argument("--model", default=None, help="Model name. Defaults to QWEN_MODEL.")
    parser.add_argument("--api-key", default=None, help="Optional API key override. Prefer environment variables.")
    parser.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL override.")
    parser.add_argument("--qwen-api-key", default=None, help="Qwen/DashScope API key override.")
    parser.add_argument("--qwen-base-url", default=None, help="Qwen OpenAI-compatible base URL override.")
    parser.add_argument("--qwen-model", default=None, help="Qwen model override, for example qwen-plus.")
    parser.add_argument(
        "--extraction-mode",
        choices=sorted(EXTRACTION_MODES),
        default="staged",
        help="Use staged for the original 3-stage chain, or direct for one-call wide-schema extraction.",
    )
    parser.add_argument("--max-docs", type=int, default=0, help="Limit number of input documents.")
    parser.add_argument("--max-chunks-per-doc", type=int, default=0, help="Limit chunks per document.")
    parser.add_argument(
        "--max-new-chunks",
        type=int,
        default=0,
        help="Process at most this many not-yet-completed chunks in this run. 0 means no limit.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Concurrent chunk extraction workers. Keep 1 for serial mode; increase based on API rate limits.",
    )
    parser.add_argument("--max-retries", type=int, default=3, help="Retry count per chunk extraction.")
    parser.add_argument("--qwen-timeout", type=int, default=600, help="Timeout seconds for each Qwen API call.")
    parser.add_argument(
        "--chunk-timeout",
        type=float,
        default=0,
        help="Optional wall-clock timeout seconds per chunk. 0 disables chunk-level timeout.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Parse and chunk documents without calling the model.")
    parser.add_argument("--resume", action="store_true", help="For JSONL output, skip chunks already present in output.")
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        help="With --resume, also skip chunks that already have error rows. Use this for batch progress.",
    )
    parser.add_argument("--stream-jsonl", action="store_true", help="Append JSONL rows after each chunk.")
    return parser


def main(argv: list[str] | None = None) -> Path:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input)
    output_path = Path(args.output)
    documents = collect_input_documents(
        input_path,
        keywords=args.doc_keywords,
        exclude_keywords=args.exclude_doc_keywords,
    )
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
    stream_jsonl = bool(args.stream_jsonl or args.resume)
    if stream_jsonl and args.format != "jsonl":
        raise ValueError("--stream-jsonl/--resume only support --format jsonl.")
    if stream_jsonl and output_path.exists() and not args.resume:
        output_path.unlink()
    completed_chunk_keys = load_completed_chunk_keys(output_path, include_errors=args.skip_errors) if args.resume else set()
    rows = extract_documents(
        documents=documents,
        dry_run=args.dry_run,
        model=selected_model,
        max_chunks_per_doc=args.max_chunks_per_doc,
        max_new_chunks=args.max_new_chunks,
        max_workers=args.max_workers,
        max_retries=args.max_retries,
        request_timeout=args.qwen_timeout,
        chunk_timeout=args.chunk_timeout,
        extraction_mode=args.extraction_mode,
        api_config=api_config,
        output_path=output_path,
        stream_jsonl=stream_jsonl,
        completed_chunk_keys=completed_chunk_keys,
    )
    if not stream_jsonl:
        write_rows(rows, output_path, args.format)
    elif not output_path.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("", encoding="utf-8")
    row_count = count_jsonl_rows(output_path) if stream_jsonl else len(rows)
    print(f"documents={len(documents)} rows={row_count} output={output_path}")
    return output_path


if __name__ == "__main__":
    main()
