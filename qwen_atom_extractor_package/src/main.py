import json
import re
import time
from pathlib import Path

try:
    from .prompt import build_stage1_prompt, build_stage2_prompt, build_stage3_ee_prompt
    from .qwen_client import call_qwen, get_default_model
    from .schema import EventAssemblyResult, generate_atom_id
except ImportError:
    from prompt import build_stage1_prompt, build_stage2_prompt, build_stage3_ee_prompt
    from qwen_client import call_qwen, get_default_model
    from schema import EventAssemblyResult, generate_atom_id


PROJECT_ROOT = Path(__file__).resolve().parent.parent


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
    request_timeout: int = 600,
) -> list[dict[str, object]]:
    selected_model = model or get_default_model()
    for attempt in range(max_retries):
        try:
            stage1_prompt = build_stage1_prompt(text_chunk)
            stage1_response = call_qwen(
                stage1_prompt,
                model=selected_model,
                timeout=request_timeout,
                api_config=api_config,
            )
            if not stage1_response or stage1_response.strip() in {"?", "[]"}:
                return []

            identified_categories = [cat.strip() for cat in stage1_response.split(",") if cat.strip()]
            all_extracted_entities: list[dict[str, object]] = []
            for category in identified_categories:
                reference_words = entity_dict.get(category, [])
                stage2_prompt = build_stage2_prompt(text_chunk, category, reference_words)
                stage2_response = call_qwen(
                    stage2_prompt,
                    model=selected_model,
                    timeout=request_timeout,
                    api_config=api_config,
                )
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
            stage3_response = call_qwen(
                stage3_prompt,
                model=selected_model,
                timeout=request_timeout,
                api_config=api_config,
            )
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


def flatten_atom_rows(
    atom_rows: list[dict[str, object]],
    counter_start: int = 1,
) -> tuple[list[dict[str, object]], int]:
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
