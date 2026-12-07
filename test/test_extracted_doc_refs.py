import argparse
import json
import sys
from pathlib import Path
from difflib import SequenceMatcher

# Add project root to sys.path to allow running from scripts/ or test/ directory
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from scripts.evaluate import same_page

REFERENCE_FILE = Path(__file__).resolve().parent / "extracted_doc_refs_test.json"


def freeze_context(context):
    return tuple(
        sorted(
            (k, tuple(sorted(v)))
            for k, v in context.items()
        )
    )


def normalize_ref(ref):
    return {
        "filePath": ref.get("filePath"),
        "lineStart": ref.get("lineStart"),
        "rawText": ref.get("rawText").split("(")[0].strip(),
        "firstSegment": ref.get("firstSegment"),
        "probableKind": ref.get("probableKind"),
        "codeBlockLanguage": ref.get("codeBlockLanguage"),
        "codeBlockTags": tuple(sorted(ref.get("codeBlockTags") or [])),
        "packageURIs": tuple(sorted(ref.get("packageURIs") or [])),
        "pageLanguages": tuple(sorted(ref.get("pageLanguages") or [])),
        "context": freeze_context(ref.get("context", {})),
    }


def get_key(ref):
    normalized = normalize_ref(ref)

    return (
        normalized["filePath"],
        normalized["lineStart"],
        normalized["rawText"],
        normalized["probableKind"],
        normalized["codeBlockTags"],
        normalized["packageURIs"],
        normalized["pageLanguages"],
        normalized['firstSegment'],
        # normalized["context"],
        normalized["codeBlockLanguage"],
    )


def similarity(a, b):
    return SequenceMatcher(None, str(a), str(b)).ratio()


def score_candidate(test_ref, extracted_ref):
    """
    Higher score = more similar.
    """

    test_raw_text = test_ref.get("rawText")
    test_raw_text = test_raw_text.split("(")[0].strip()
    
    ext_raw_text = extracted_ref.get("rawText")
    ext_raw_text = ext_raw_text.split("(")[0].strip()

    test_firstSegment = test_ref.get("rawText")
    if test_firstSegment:
        test_firstSegment = test_raw_text.split("(")[0].strip()
    
    ext_firstSegment = extracted_ref.get("rawText")
    if ext_firstSegment:
        ext_firstSegment = ext_raw_text.split("(")[0].strip()


    score = 0

    if test_ref.get("filePath") == extracted_ref.get("filePath"):
        score += 50

    test_line = test_ref.get("lineStart") or 0
    extracted_line = extracted_ref.get("lineStart") or 0

    line_delta = abs(test_line - extracted_line)

    score += max(0, 20 - line_delta)

    score += similarity(
        test_raw_text,
        ext_raw_text
    ) * 40

    if test_firstSegment == ext_firstSegment:
        score += 20

    return score


def find_best_match(test_ref, extracted_refs):
    candidates = [
        r
        for r in extracted_refs
        if r.get("filePath") == test_ref.get("filePath")
    ]

    if not candidates:
        return None

    best = max(candidates, key=lambda r: score_candidate(test_ref, r))

    return best


def print_diff(expected, actual):
    expected_norm = normalize_ref(expected)
    actual_norm = normalize_ref(actual)

    print("\n--- Closest Match Diff ---")

    for key in expected_norm.keys():
        expected_value = expected_norm[key]
        actual_value = actual_norm[key]

        if expected_value != actual_value:
            print(f"\nField: {key}")
            print(f"  Expected: {expected_value}")
            print(f"  Actual:   {actual_value}")


def run_tests(
    extracted_file="extracted_doc_refs.json",
    test_file=REFERENCE_FILE,
):
    extracted_path = Path(extracted_file)
    # Fall back to /tmp, where the pipeline writes the file on a read-only filesystem
    tmp_path = Path("/tmp") / extracted_path.name
    if not extracted_path.exists() and tmp_path.exists():
        extracted_path = tmp_path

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

    # The reference file stores page paths relative to the project root
    # (test/docs/langchain/...), while the pipeline keeps the path it was
    # given, which can be absolute. Label each extracted page with its path
    # in the reference file so the comparisons below line up.
    test_pages = {r.get("filePath") for r in test_refs if r.get("filePath")}
    page_labels = {}
    for r in extracted_refs:
        page = r.get("filePath")
        if not page:
            continue
        if page not in page_labels:
            page_labels[page] = next((tp for tp in test_pages if same_page(page, tp)), page)
        r["filePath"] = page_labels[page]

    extracted_files = {
        r.get("filePath")
        for r in extracted_refs
        if r.get("filePath")
    }

    if extracted_files:
        test_refs = [
            r
            for r in test_refs
            if r.get("filePath") in extracted_files
        ]

    extracted_keys = {get_key(r) for r in extracted_refs}

    missing_refs = []

    for test_ref in test_refs:
        key = get_key(test_ref)

        if key not in extracted_keys:
            closest = find_best_match(test_ref, extracted_refs)

            missing_refs.append({
                "expected": test_ref,
                "closest": closest,
            })

    failed = False

    if len(extracted_refs) < len(test_refs):
        print(
            f"❌ Error: Extracted refs count ({len(extracted_refs)}) "
            f"is less than test refs count ({len(test_refs)})."
        )
        failed = True
    else:
        print(
            f"✅ Length check passed: "
            f"Extracted ({len(extracted_refs)}) >= Test ({len(test_refs)})"
        )

    if missing_refs:
        print(
            f"❌ Error: Found {len(missing_refs)} missing references."
        )

        for idx, item in enumerate(missing_refs, start=1):
            expected = item["expected"]
            closest = item["closest"]
            expected['filePath'] = f"{expected.get('filePath', '')}:{expected.get('lineStart', 0)}"
            if closest:
                closest['filePath'] = f"{closest.get('filePath', '')}:{closest.get('lineStart', 0)}"

            print("\n" + "=" * 80)
            print(f"Missing Reference #{idx}")

            print("\nExpected Reference:")
            print(json.dumps(expected, indent=2))

            if closest:
                print("\nClosest Extracted Reference:")
                print(json.dumps(closest, indent=2))

                print_diff(expected, closest)
            else:
                print("\nNo similar extracted reference found.")

        failed = True
    else:
        print(
            "✅ All test references were successfully found "
            "in the extracted references."
        )

    if failed:
        return 1

    print("--- All Doc Ref Extraction Tests Passed ---\n")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check extracted doc refs against the reference file")
    parser.add_argument("--extracted", default="extracted_doc_refs.json", help="Doc refs written by a pipeline run")
    parser.add_argument("--reference", default=str(REFERENCE_FILE), help="Reference doc refs to compare against")
    args = parser.parse_args()
    sys.exit(run_tests(args.extracted, args.reference))