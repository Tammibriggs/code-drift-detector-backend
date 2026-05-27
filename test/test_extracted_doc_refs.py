import json
import sys
from pathlib import Path

def freeze_context(context):
    return tuple(
        sorted(
            (k, tuple(sorted(v)))
            for k, v in context.items()
        )
    )

def get_key(ref):
    """Create a comparable key from a reference, ignoring IDs and other variable fields."""
    context_key = freeze_context(ref.get("context", {}))
    return (
        ref.get("filePath"),
        ref.get("lineStart"),
        ref.get("rawText"),
        ref.get("probableKind"),
        tuple(sorted(ref.get("codeBlockTags") or [])),
        tuple(sorted(ref.get("packageURIs") or [])),
        tuple(sorted(ref.get("pageLanguages") or [])),
        context_key
    )

def run_tests(extracted_file="extracted_doc_refs.json", test_file="test/extracted_doc_refs_test.json"):
    extracted_path = Path(extracted_file)
    test_path = Path(test_file)
    
    if not test_path.exists():
        print(f"Test file {test_path} does not exist. Skipping doc ref tests.")
        return 0
        
    if not extracted_path.exists():
        print(f"Extracted file {extracted_path} does not exist.")
        return 1
        
    with open(extracted_path) as f:
        extracted_refs = json.load(f)
        
    with open(test_path) as f:
        test_refs = json.load(f)
        
    print(f"\n--- Running Doc Ref Extraction Tests ---")
    
    extracted_files = {r.get("filePath") for r in extracted_refs if r.get("filePath")}
    
    # Filter test_refs to only include files that were extracted
    if extracted_files:
        test_refs = [r for r in test_refs if r.get("filePath") in extracted_files]
    
    extracted_keys = {get_key(r) for r in extracted_refs}
    missing_refs = []
    
    for test_ref in test_refs:
        key = get_key(test_ref)
        if key not in extracted_keys:
            missing_refs.append(test_ref)
            
    failed = False
    
    if len(extracted_refs) < len(test_refs):
        print(f"❌ Error: Extracted refs count ({len(extracted_refs)}) is less than test refs count ({len(test_refs)}).")
        failed = True
    else:
        print(f"✅ Length check passed: Extracted ({len(extracted_refs)}) >= Test ({len(test_refs)})")
        
    if missing_refs:
        print(f"❌ Error: Found {len(missing_refs)} missing references that are in the test file but not in the extracted file.")
        print("\nMissing References:")
        for r in missing_refs:
            r['filePath'] = f"{r.get('filePath', "")}:{r.get('lineStart', 0)}"
            print(json.dumps(r, indent=2))
        failed = True
    else:
        print("✅ All test references were successfully found in the extracted references.")
        
    if failed:
        return 1
        
    print("--- All Doc Ref Extraction Tests Passed ---\n")
    return 0

if __name__ == "__main__":
    sys.exit(run_tests())
