import json
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import load_workbook

from src import data_loader
from src import extract_atoms
from src import main as extraction_main


class ExtractAtomsInterfaceTest(unittest.TestCase):
    def test_empty_atom_row_contains_wide_schema_fields(self):
        row = extract_atoms.build_empty_atom_row(
            atom_id="YZ-GEN-UNK-00001",
            source_document="test regulation",
            source_file="test regulation.docx",
            document_hash="doc-hash",
            chunk_index=1,
            chunk_hash="chunk-hash",
            content_original="source text",
        )

        self.assertEqual(row["atom_id"], "YZ-GEN-UNK-00001")
        self.assertEqual(row["source_document"], "test regulation")
        self.assertEqual(row["who"], "")
        self.assertEqual(row["what_normalized"], "")
        self.assertEqual(row["business_scene"], "")
        self.assertEqual(row["extraction_status"], "pending")
        self.assertIn("material_requirement", row)
        self.assertEqual(list(row.keys()), extract_atoms.WIDE_ATOM_FIELDS)

    def test_collect_input_documents_filters_supported_files_and_keywords(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "payment_rules.docx").write_text("a", encoding="utf-8")
            (root / "bill_rules.pdf").write_text("b", encoding="utf-8")
            (root / "notes.txt").write_text("c", encoding="utf-8")
            (root / "~$temp.docx").write_text("d", encoding="utf-8")

            docs = extract_atoms.collect_input_documents(root, keywords=["payment"])

        self.assertEqual([path.name for path in docs], ["payment_rules.docx"])

    def test_collect_input_documents_excludes_keywords(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "regulation.docx").write_text("a", encoding="utf-8")
            (root / "prompt_resource.docx").write_text("b", encoding="utf-8")

            docs = extract_atoms.collect_input_documents(root, exclude_keywords=["prompt"])

        self.assertEqual([path.name for path in docs], ["regulation.docx"])

    def test_write_rows_supports_jsonl_and_xlsx(self):
        row = extract_atoms.build_empty_atom_row(
            atom_id="YZ-GEN-UNK-00001",
            source_document="test regulation",
            source_file="test regulation.docx",
            document_hash="doc-hash",
            chunk_index=1,
            chunk_hash="chunk-hash",
            content_original="source text",
        )

        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            jsonl_path = root / "atoms.jsonl"
            xlsx_path = root / "atoms.xlsx"

            extract_atoms.write_rows([row], jsonl_path, output_format="jsonl")
            extract_atoms.write_rows([row], xlsx_path, output_format="xlsx")

            jsonl_payload = json.loads(jsonl_path.read_text(encoding="utf-8").strip())
            workbook = load_workbook(xlsx_path)
            sheet = workbook.active

        self.assertEqual(jsonl_payload["atom_id"], "YZ-GEN-UNK-00001")
        self.assertEqual(sheet["A1"].value, "atom_id")
        self.assertEqual(sheet["A2"].value, "YZ-GEN-UNK-00001")

    def test_load_completed_chunk_keys_can_include_or_exclude_error_rows(self):
        ok_row = extract_atoms.build_empty_atom_row(
            atom_id="YZ-GEN-UNK-00001",
            source_document="test",
            source_file="test.docx",
            document_hash="doc-hash-ok",
            chunk_index=1,
            chunk_hash="chunk-hash-ok",
            content_original="text",
            extraction_status="ok",
        )
        error_row = extract_atoms.build_empty_atom_row(
            atom_id="ERR-00001",
            source_document="test",
            source_file="test.docx",
            document_hash="doc-hash-error",
            chunk_index=2,
            chunk_hash="chunk-hash-error",
            content_original="text",
            extraction_status="error",
            error="APITimeoutError: Request timed out.",
        )

        with TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "atoms.jsonl"
            extract_atoms.append_rows_jsonl([ok_row, error_row], output)

            default_keys = extract_atoms.load_completed_chunk_keys(output)
            include_error_keys = extract_atoms.load_completed_chunk_keys(output, include_errors=True)

        self.assertEqual(default_keys, {("doc-hash-ok", "chunk-hash-ok")})
        self.assertEqual(
            include_error_keys,
            {("doc-hash-ok", "chunk-hash-ok"), ("doc-hash-error", "chunk-hash-error")},
        )

    def test_extract_documents_dry_run_outputs_structure_metadata(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "regulation.docx"
            source.write_text("not a real docx", encoding="utf-8")

            rows = extract_atoms.extract_documents(
                documents=[source],
                dry_run=True,
                structured_chunk_loader=lambda _: [
                    {
                        "content": "Article 1 banks keep records",
                        "chunk_hash": "same-hash",
                        "structure_level": "article",
                        "structure_path": "Chapter 1 > Article 1",
                        "chapter_title": "Chapter 1",
                        "article_reference": "Article 1",
                    },
                    {
                        "content": "Article 1 banks keep records",
                        "chunk_hash": "same-hash",
                        "structure_level": "article",
                        "structure_path": "Chapter 1 > Article 1",
                        "chapter_title": "Chapter 1",
                        "article_reference": "Article 1",
                    },
                ],
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["extraction_status"], "dry_run")
        self.assertEqual(rows[0]["structure_level"], "article")
        self.assertEqual(rows[0]["structure_path"], "Chapter 1 > Article 1")
        self.assertEqual(rows[0]["article_reference"], "Article 1")

    def test_structured_chunking_prefers_legal_structure_and_falls_back(self):
        structured_lines = [
            "第一章 总则",
            "第一条 为规范支付结算业务，制定本办法。",
            "第二条 银行办理支付结算，应当遵守本办法。",
        ]
        fallback_lines = [
            "无条号说明段落。",
            "后续说明段落。",
        ]

        chunks = data_loader.chunk_text_lines_structured(structured_lines, chunk_size_limit=500)
        fallback_chunks = data_loader.chunk_text_lines_structured(fallback_lines, chunk_size_limit=500)

        self.assertEqual([chunk["structure_level"] for chunk in chunks], ["article", "article"])
        self.assertEqual(chunks[0]["chapter_title"], "第一章 总则")
        self.assertEqual(chunks[0]["article_reference"], "第一条")
        self.assertEqual(chunks[0]["structure_path"], "第一章 总则 > 第一条")
        self.assertEqual([chunk["structure_level"] for chunk in fallback_chunks], ["paragraph"])
        self.assertIn("后续说明段落", fallback_chunks[0]["content"])

    def test_parser_accepts_packaged_runtime_arguments(self):
        parser = extract_atoms.build_parser()

        args = parser.parse_args(
            [
                "--input",
                "data/raw",
                "--output",
                "out.jsonl",
                "--exclude-doc-keyword",
                "prompt",
                "--extraction-mode",
                "direct",
                "--qwen-timeout",
                "120",
                "--max-retries",
                "1",
                "--chunk-timeout",
                "45",
                "--max-new-chunks",
                "2",
                "--max-workers",
                "4",
                "--resume",
                "--skip-errors",
                "--stream-jsonl",
            ]
        )

        self.assertEqual(args.exclude_doc_keywords, ["prompt"])
        self.assertEqual(args.extraction_mode, "direct")
        self.assertEqual(args.qwen_timeout, 120)
        self.assertEqual(args.max_retries, 1)
        self.assertEqual(args.chunk_timeout, 45)
        self.assertEqual(args.max_new_chunks, 2)
        self.assertEqual(args.max_workers, 4)
        self.assertTrue(args.resume)
        self.assertTrue(args.skip_errors)
        self.assertTrue(args.stream_jsonl)

    def test_extract_documents_direct_mode_normalizes_qwen_atoms(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "regulation.docx"
            source.write_text("not a real docx", encoding="utf-8")

            def fake_direct_extractor(chunk, source_file, model=None, api_config=None, request_timeout=600, max_retries=3):
                return [
                    {
                        "source_document": "regulation",
                        "rule_type": "OBL_MANDATORY",
                        "relation_type": "DEFAULT",
                        "is_ambiguous": False,
                        "review_reason": "NONE",
                        "who": "bank",
                        "what": "report",
                        "when": "monthly",
                        "where": "system",
                        "how": "submit data",
                        "content_original": chunk,
                    }
                ]

            rows = extract_atoms.extract_documents(
                documents=[source],
                dry_run=False,
                extraction_mode="direct",
                structured_chunk_loader=lambda _: [
                    {
                        "content": "Article 1 banks submit monthly data",
                        "chunk_hash": "chunk-hash",
                        "structure_level": "article",
                        "structure_path": "Article 1",
                        "article_reference": "Article 1",
                    }
                ],
                direct_extractor=fake_direct_extractor,
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["extraction_status"], "ok")
        self.assertEqual(rows[0]["rule_type"], "OBL_MANDATORY")
        self.assertEqual(rows[0]["who"], "bank")
        self.assertEqual(rows[0]["structure_path"], "Article 1")

    def test_extract_documents_records_error_when_chunk_timeout_expires(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "regulation.docx"
            source.write_text("not a real docx", encoding="utf-8")

            def slow_direct_extractor(*args, **kwargs):
                time.sleep(0.2)
                return []

            rows = extract_atoms.extract_documents(
                documents=[source],
                dry_run=False,
                extraction_mode="direct",
                structured_chunk_loader=lambda _: [
                    {
                        "content": "Article 1 banks submit monthly data",
                        "chunk_hash": "chunk-hash",
                    }
                ],
                direct_extractor=slow_direct_extractor,
                chunk_timeout=0.01,
            )

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["extraction_status"], "error")
        self.assertIn("timed out", rows[0]["error"])

    def test_extract_documents_parallel_direct_mode_processes_chunks_concurrently(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "regulation.docx"
            source.write_text("not a real docx", encoding="utf-8")

            def slow_direct_extractor(chunk, source_file, **kwargs):
                time.sleep(0.2)
                return [
                    {
                        "source_document": "regulation",
                        "rule_type": "OBL_MANDATORY",
                        "relation_type": "DEFAULT",
                        "who": "bank",
                        "what": chunk,
                        "when": "monthly",
                        "where": "system",
                        "how": "submit data",
                        "content_original": chunk,
                    }
                ]

            started_at = time.monotonic()
            rows = extract_atoms.extract_documents(
                documents=[source],
                dry_run=False,
                extraction_mode="direct",
                structured_chunk_loader=lambda _: [
                    {"content": "chunk 1", "chunk_hash": "hash-1"},
                    {"content": "chunk 2", "chunk_hash": "hash-2"},
                    {"content": "chunk 3", "chunk_hash": "hash-3"},
                    {"content": "chunk 4", "chunk_hash": "hash-4"},
                ],
                direct_extractor=slow_direct_extractor,
                max_workers=4,
            )
            elapsed = time.monotonic() - started_at

        self.assertEqual(len(rows), 4)
        self.assertLess(elapsed, 0.5)
        self.assertEqual(sorted(row["chunk_index"] for row in rows), [1, 2, 3, 4])

    def test_extract_documents_parallel_honors_max_new_chunks(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "regulation.docx"
            source.write_text("not a real docx", encoding="utf-8")

            def fake_direct_extractor(chunk, source_file, **kwargs):
                return [
                    {
                        "source_document": "regulation",
                        "rule_type": "OBL_MANDATORY",
                        "relation_type": "DEFAULT",
                        "who": "bank",
                        "what": chunk,
                        "when": "monthly",
                        "where": "system",
                        "how": "submit data",
                        "content_original": chunk,
                    }
                ]

            rows = extract_atoms.extract_documents(
                documents=[source],
                dry_run=False,
                extraction_mode="direct",
                structured_chunk_loader=lambda _: [
                    {"content": "chunk 1", "chunk_hash": "hash-1"},
                    {"content": "chunk 2", "chunk_hash": "hash-2"},
                    {"content": "chunk 3", "chunk_hash": "hash-3"},
                ],
                direct_extractor=fake_direct_extractor,
                max_new_chunks=2,
                max_workers=3,
            )

        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(row["chunk_index"] for row in rows), [1, 2])

    def test_runtime_extraction_raises_final_qwen_error(self):
        seen_timeouts = []
        original_call_qwen = extraction_main.call_qwen
        try:
            def failing_call_qwen(prompt, model=None, timeout=600, api_config=None):
                seen_timeouts.append(timeout)
                raise RuntimeError("qwen unavailable")

            extraction_main.call_qwen = failing_call_qwen
            with self.assertRaisesRegex(RuntimeError, "qwen unavailable"):
                extraction_main.extract_3stage_with_retry(
                    "text",
                    "source.docx",
                    {},
                    model="qwen-test",
                    max_retries=2,
                    request_timeout=7,
                )
        finally:
            extraction_main.call_qwen = original_call_qwen

        self.assertEqual(seen_timeouts, [7, 7])

    def test_packaged_extract_atoms_module_cli_help_runs(self):
        package_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [sys.executable, "-m", "src.extract_atoms", "--help"],
            cwd=package_root,
            text=True,
            capture_output=True,
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Extract wide-schema financial regulation atoms", result.stdout)


if __name__ == "__main__":
    unittest.main()
