# Qwen Financial Regulation Atom Extractor

This package contains only the Qwen-based extraction interface, prompt resources, and the entity dictionary needed to extract wide-schema legal atoms from local `.docx` / `.pdf` regulation files.

It does not include extraction outputs, processed datasets, logs, Neo4j/MySQL code, or API secrets.

## Setup

```powershell
python -m venv venv
.\venv\Scripts\pip.exe install pandas openpyxl python-docx python-dotenv openai pydantic PyMuPDF
```

Configure Qwen / DashScope with environment variables:

```powershell
$env:DASHSCOPE_API_KEY="your_real_key"
$env:DASHSCOPE_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
$env:QWEN_MODEL="qwen-plus"
```

Or copy `qwen.env.example` to `qwen.env` locally and fill in real values. Do not upload `qwen.env`.

## Input Documents

Place regulation documents under a local folder, for example:

```text
input_docs/
  regulation_1.docx
  regulation_2.pdf
```

## Dry Run

Dry run parses and chunks documents without calling Qwen. Use it to inspect the structure-aware chunks before paid/model extraction:

```powershell
.\venv\Scripts\python.exe -m src.extract_atoms `
  --input .\input_docs `
  --output .\outputs\atoms_dry_run.xlsx `
  --format xlsx `
  --dry-run `
  --max-docs 3 `
  --max-chunks-per-doc 5
```

## Verification

Run the packaged interface tests from this directory:

```powershell
.\venv\Scripts\python.exe -m unittest tests.test_extract_atoms_interface -v
```

## Chunking Strategy

The extractor uses structure-aware legal text chunking instead of fixed-size word chunking:

```text
chapter/section/article detected -> use native legal structure
article-only document            -> use article as the main extraction unit
numbered item-only document      -> use numbered item as the fallback extraction unit
no legal numbering               -> fall back to paragraph chunks
oversized unit                   -> split with part index while preserving structure_path
duplicate chunk text             -> skip by chunk_hash within the same document
```

Each output row carries chunk provenance fields:

```text
structure_level, structure_path, chapter_title, section_title,
article_reference, clause_index, item_index, chunk_hash
```

## Qwen Extraction

By default, the extractor uses the original staged chain:

```powershell
.\venv\Scripts\python.exe -m src.extract_atoms `
  --input .\input_docs `
  --output .\outputs\legal_atoms_extracted.jsonl `
  --format jsonl `
  --qwen-model qwen-plus
```

For a one-call wide-schema extraction prompt, use direct mode:

```powershell
.\venv\Scripts\python.exe -m src.extract_atoms `
  --input .\input_docs `
  --output .\outputs\legal_atoms_direct.jsonl `
  --format jsonl `
  --extraction-mode direct `
  --qwen-model qwen-plus
```

You can also pass API options explicitly:

```powershell
.\venv\Scripts\python.exe -m src.extract_atoms `
  --input .\input_docs `
  --output .\outputs\legal_atoms_extracted.xlsx `
  --format xlsx `
  --qwen-api-key "your_real_key" `
  --qwen-base-url "https://dashscope.aliyuncs.com/compatible-mode/v1" `
  --qwen-model qwen-plus
```

For long batch runs, JSONL output can be streamed chunk by chunk and resumed:

```powershell
.\venv\Scripts\python.exe -m src.extract_atoms `
  --input .\input_docs `
  --output .\outputs\legal_atoms_extracted.jsonl `
  --format jsonl `
  --resume `
  --stream-jsonl `
  --max-new-chunks 20 `
  --max-retries 2 `
  --qwen-timeout 600 `
  --chunk-timeout 900
```

For large corpora, run chunk extraction concurrently. Start conservatively and raise `--max-workers` only within your DashScope/Qwen rate limit:

```powershell
.\venv\Scripts\python.exe -m src.extract_atoms `
  --input .\input_docs `
  --output .\outputs\legal_atoms_extracted.jsonl `
  --format jsonl `
  --extraction-mode direct `
  --resume `
  --stream-jsonl `
  --max-workers 4 `
  --max-new-chunks 500 `
  --max-retries 2 `
  --qwen-timeout 600 `
  --chunk-timeout 900
```

`--max-workers 1` keeps the previous serial behavior. With multiple workers, JSONL rows may be appended in completion order, while `document_hash`, `chunk_hash`, and `chunk_index` preserve provenance for resume and audit.

Useful runtime arguments:

```text
--extraction-mode staged|direct
--exclude-doc-keyword KEYWORD
--max-new-chunks N
--max-workers N
--max-retries N
--qwen-timeout SECONDS
--chunk-timeout SECONDS
--resume
--skip-errors
--stream-jsonl
```

## Output Schema

The extractor writes a wide atom schema. Core fields include:

```text
atom_id, source_document, source_file, document_hash,
chunk_index, chunk_hash, structure_level, structure_path,
chapter_title, section_title, article_reference, content_original,
rule_type, relation_type, parent_atom_id,
who, when, where, what, how,
is_ambiguous, review_reason, extraction_status, error
```

Reserved fields such as `who_terms`, `what_normalized`, `condition`, `exception`, `legal_level`, `issuer`, `business_scene`, and `risk_level` are kept for later normalization, graph construction, manual review, or paper annotation.

## Do Not Upload

```text
qwen.env
.env
venv/
outputs/
data/processed/
logs/
__pycache__/
```
