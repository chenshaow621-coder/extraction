from collections import defaultdict
from pathlib import Path

import pandas as pd


def build_entity_dictionary(xlsx_file_path: str) -> dict[str, list[str]]:
    """Load the entity reference dictionary used by the Qwen extraction prompts."""
    path = Path(xlsx_file_path)
    if not path.exists():
        print(f"[ERROR] Entity dictionary file not found: {path}")
        return {}

    try:
        excel = pd.ExcelFile(path)
        sheet_name = "完整实体参考表" if "完整实体参考表" in excel.sheet_names else excel.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet_name)

        category_column = "实体类别"
        variable_column = "变量名"
        entity_column = "词语"
        required_columns = {category_column, variable_column, entity_column}
        missing = sorted(required_columns.difference(df.columns))
        if missing:
            print(f"[ERROR] Missing required columns in entity dictionary: {', '.join(missing)}")
            return {}

        category_mapping = {
            "LEGAL_ACTORS": "法律主体(WHO)",
            "法律主体": "法律主体(WHO)",
            "WHAT_CONCEPTS": "核心事项(WHAT)",
            "核心事项": "核心事项(WHAT)",
            "WHEN_CONTEXTS": "时间情境(WHEN)",
            "时间情境": "时间情境(WHEN)",
            "WHERE_CONTEXTS": "空间情境(WHERE)",
            "空间情境": "空间情境(WHERE)",
            "RULE_TYPES": "规则类型(RULES)",
            "规则类型": "规则类型(RULES)",
            "BUSINESS_CATEGORIES": "业务分类",
            "业务分类": "业务分类",
        }

        entity_dict: dict[str, list[str]] = defaultdict(list)
        rows = df.dropna(subset=[entity_column])
        for _, row in rows.iterrows():
            entity_name = str(row[entity_column]).strip()
            if not entity_name or entity_name == entity_column:
                continue

            raw_variable = str(row.get(variable_column, "") or "").strip()
            raw_category = str(row.get(category_column, "") or "").strip()
            standard_category = category_mapping.get(raw_variable) or category_mapping.get(raw_category) or raw_category
            if not standard_category:
                continue

            if entity_name not in entity_dict[standard_category]:
                entity_dict[standard_category].append(entity_name)

        print(f"[OK] Loaded entity dictionary categories: {len(entity_dict)}")
        return dict(entity_dict)
    except Exception as exc:
        print(f"[ERROR] Failed to parse entity dictionary: {exc}")
        return {}
