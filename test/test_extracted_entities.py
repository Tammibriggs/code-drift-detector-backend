import json
import sys
from pathlib import Path
from difflib import SequenceMatcher

# Add project root to sys.path to allow running from scripts/ or test/ directory
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Import extract_code_entities from scripts.run_pipeline to avoid duplicating extraction logic
from scripts.run_pipeline import extract_code_entities
from rich import print

def freeze_parameters(parameters):
    """
    Convert parameter dicts to a hashable tuple representation to facilitate
    normalization and comparison of function/method parameter schemas.
    """
    if not parameters:
        return ()
    res = []
    for p in parameters:
        res.append((
            p.get("name"),
            p.get("type"),
            p.get("defaultValue"),
            p.get("isOptional"),
        ))
    return tuple(res)


def freeze_inheritance(chain):
    """
    Convert inheritance list to a hashable tuple.
    """
    if not chain:
        return ()
    return tuple(chain)

def freeze_list(list):
    """
    Sort and convert list to a hashable tuple.
    """
    if not list:
        return ()
    return tuple(sorted(list))


def normalize_entity(ent):
    """
    Normalize entity dictionary fields to a standard structure for comparison.
    Converts list fields to tuple representations.
    """
    associated_type = ent.get("associatedType")
    return {
        "name": ent.get("name"),
        "type": ent.get("type"),
        "filePath": ent.get("filePath"),
        "lineStart": ent.get("lineStart"),
        "lineEnd": ent.get("lineEnd"),
        "signature": ent.get("signature"),
        "parentName": ent.get("parentName"),
        "isExported": ent.get("isExported"),
        "isSupportingType": ent.get("isSupportingType"),
        "isOverloaded": ent.get("isOverloaded"),
        "parameters": freeze_parameters(ent.get("parameters")),
        "inheritanceChain": freeze_inheritance(ent.get("inheritanceChain")),
        "aliases": freeze_list(ent.get("aliases")),
        "reExportedFrom": freeze_list(ent.get("reExportedFrom")),
        "associatedType": freeze_list(associated_type) if isinstance(associated_type, list) else associated_type,
        "language": ent.get("language"),
        "packageURI": ent.get("packageURI"),
    }


def get_key(ent):
    """
    Generate a composite key uniquely identifying an entity based on its location,
    structure, and name. This key is used for exact match lookups.
    """
    normalized = normalize_entity(ent)
    return (
        normalized["filePath"],
        normalized["lineStart"],
        normalized["parentName"],
        normalized["name"],
        normalized["type"],
        normalized["inheritanceChain"],
        normalized["aliases"],
        normalized["associatedType"],
        normalized["reExportedFrom"],
        normalized["packageURI"],
    )


def similarity(a, b):
    """
    Calculate textual similarity between two signatures.
    """
    return SequenceMatcher(None, str(a), str(b)).ratio()


def score_candidate(test_ent, extracted_ent):
    """
    Score a candidate extracted entity against a test entity based on field similarity.
    This helps identify the closest match when an exact key match is not found.
    """
    score = 0

    if test_ent.get("filePath") == extracted_ent.get("filePath"):
        score += 50

    if test_ent.get("name") == extracted_ent.get("name"):
        score += 30

    if test_ent.get("parentName") == extracted_ent.get("parentName"):
        score += 10

    if test_ent.get("type") == extracted_ent.get("type"):
        score += 10

    test_line = test_ent.get("lineStart") or 0
    extracted_line = extracted_ent.get("lineStart") or 0
    line_delta = abs(test_line - extracted_line)
    score += max(0, 20 - line_delta)

    score += similarity(test_ent.get("signature") or "", extracted_ent.get("signature") or "") * 20

    return score


def find_best_match(test_ent, extracted_entities):
    """
    Find the closest matching extracted entity for a given expected test entity,
    restricting candidates to the same file path.
    """
    candidates = [
        e
        for e in extracted_entities
        if e.get("filePath") == test_ent.get("filePath")
    ]

    if not candidates:
        return None

    best = max(candidates, key=lambda e: score_candidate(test_ent, e))
    return best


def print_diff(expected, actual):
    """
    Print field-level differences between the expected entity and its closest actual match.
    """
    expected_norm = normalize_entity(expected)
    actual_norm = normalize_entity(actual)

    print("\n--- Closest Match Diff ---")

    for key in expected_norm.keys():
        expected_value = expected_norm[key]
        actual_value = actual_norm[key]

        if expected_value != actual_value:
            print(f"\nField: {key}")
            print(f"  Expected: {expected_value}")
            print(f"  Actual:   {actual_value}")


def run_tests():
    """
    Perform code entity extraction on the langchain test directory, save the results
    to test/extracted_entities.json, and validate them against the golden reference
    test/extracted_entities_test.json.
    """
    test_dir = Path(__file__).resolve().parent
    langchain_dir = test_dir / "codes" / "langchain"
    test_file = test_dir / "extracted_entities_test.json"
    extracted_file = test_dir / "extracted_entities.json"

    # Step 1: Run entity extraction on the langchain directory
    print(f"Extracting code entities from {langchain_dir}...")
    if not langchain_dir.exists():
        print(f"Error: Langchain directory {langchain_dir} does not exist.")
        return 1

    extracted_entities = extract_code_entities(langchain_dir)

    # Step 2: Save the result to test/extracted_entities.json
    print(f"Saving extracted entities to {extracted_file}...")
    try:
        with open(extracted_file, "w") as f:
            json.dump(extracted_entities, f, indent=2)
    except OSError:
        extracted_file = Path("/tmp/extracted_entities.json")
        with open(extracted_file, "w") as f:
            json.dump(extracted_entities, f, indent=2)

    # Step 3: Compare with test/extracted_entities_test.json
    if not test_file.exists():
        print(f"Golden reference file {test_file} does not exist. Skipping comparison.")
        return 0

    with open(test_file) as f:
        test_entities = json.load(f)
            
    print(f"\n--- Running Code Entity Extraction Tests ---")

    # Only compare entities in files that were actually scanned/extracted in this run
    extracted_files = {
        e.get("filePath")
        for e in extracted_entities
        if e.get("filePath")
    }

    if extracted_files:
        test_entities = [
            e
            for e in test_entities
            if e.get("filePath") in extracted_files
        ]

    # Pre-build set of keys for fast lookup
    extracted_keys = {get_key(e) for e in extracted_entities}

    missing_entities = []

    for test_ent in test_entities:
        key = get_key(test_ent)

        if key not in extracted_keys:
            closest = find_best_match(test_ent, extracted_entities)
            missing_entities.append({
                "expected": test_ent,
                "closest": closest,
            })

    failed = False

    # Check that we extracted at least the expected number of entities
    if len(extracted_entities) < len(test_entities):
        print(
            f"❌ Error: Extracted entities count ({len(extracted_entities)}) "
            f"is less than test entities count ({len(test_entities)})."
        )
        failed = True
    else:
        print(
            f"✅ Length check passed: "
            f"Extracted ({len(extracted_entities)}) >= Test ({len(test_entities)})"
        )

    # Report missing entities and detailed diffs
    if missing_entities:
        print(
            f"❌ Error: Found {len(missing_entities)} missing or mismatched entities."
        )

        for idx, item in enumerate(missing_entities, start=1):
            expected = item["expected"]
            closest = item["closest"]

            # Format file path representation to show line number
            expected['filePath'] = f"{expected.get('filePath', '')}:{expected.get('lineStart', 0)}"
            if closest:
                closest['filePath'] = f"{closest.get('filePath', '')}:{closest.get('lineStart', 0)}"

            print("\n" + "=" * 80)
            print(f"Missing Entity #{idx}")

            print("\nExpected Entity:")
            print(json.dumps(expected, indent=2))

            if closest:
                print("\nClosest Extracted Entity:")
                print(json.dumps(closest, indent=2))

                print_diff(expected, closest)
            else:
                print("\nNo similar extracted entity found.")

        failed = True
    else:
        print(
            "✅ All test entities were successfully found "
            "in the extracted entities."
        )

    if failed:
        return 1

    print("--- All Code Entity Extraction Tests Passed ---\n")
    return 0


if __name__ == "__main__":
    sys.exit(run_tests())
