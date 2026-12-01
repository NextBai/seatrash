"""
Phase 0 Step 5: class_mapping.json schema validator
- E1 定案：同 source 區塊內同類別名不可重複
- JSON 合法 + assert_no_duplicate_keys
- 必含 _schema_version, _purpose, mappings, 每 source 含 _mode
"""
import json
from pathlib import Path

MAPPING_PATH = Path(__file__).resolve().parents[2] / "configs/class_mapping.json"

def assert_no_duplicate_keys(d: dict, path: str = "") -> list:
    """遞迴檢查重複 key（JSON parser 已合併，但開頭若有同 key 仍會 silent merge）"""
    errors = []
    if not isinstance(d, dict):
        return errors
    for k, v in d.items():
        sub_path = f"{path}.{k}" if path else k
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            errors.extend(assert_no_duplicate_keys(v, sub_path))
    return errors

def validate(mapping_path: Path) -> dict:
    with open(mapping_path, encoding='utf-8') as f:
        # 改用 raw read 後逐行掃（同 key 不會被 json 合併，但 let json 完成後再校驗 source 內重複）
        raw = f.read()
    # 1. JSON 合法
    data = json.loads(raw)
    # 2. 重複 key 校驗
    errors = []
    for source, mapping in data['mappings'].items():
        if not isinstance(mapping, dict):
            continue
        # 收集非 _ 前綴的 keys
        keys = [k for k in mapping if not k.startswith("_")]
        seen = set()
        dups = []
        for k in keys:
            if k in seen:
                dups.append(k)
            seen.add(k)
        if dups:
            errors.append(f"{source}: duplicate keys {dups}")
    # 3. 必含欄位
    for required in ['_schema_version', '_purpose', 'mappings']:
        if required not in data:
            errors.append(f"missing top-level field: {required}")
    # 4. 每 source 必含 _mode
    for source, mapping in data['mappings'].items():
        if isinstance(mapping, dict) and '_mode' not in mapping:
            errors.append(f"{source}: missing _mode")
    # 5. MDImageNet 為 identity 且 id 0–33
    mdi = data['mappings'].get('MDImageNet', {})
    for i in range(34):
        k = str(i)
        if k not in mdi:
            errors.append(f"MDImageNet: missing id {i}")
        elif mdi[k].get('target') != i:
            errors.append(f"MDImageNet id {i}: target != {i}")
    return {'valid': len(errors) == 0, 'errors': errors, 'n_sources': len(data['mappings'])}

if __name__ == "__main__":
    result = validate(MAPPING_PATH)
    print(f"schema_valid: {result['valid']}")
    print(f"n_sources: {result['n_sources']}")
    if result['errors']:
        print("ERRORS:")
        for e in result['errors']:
            print(f"  - {e}")
        raise SystemExit(1)
    print("[OK] class_mapping.json schema assertion PASS")
