import json
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from collections import defaultdict

# Add project root to sys.path to allow running from scripts/ directory
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def normalize_path(path: str) -> str:
    """Normalize file path for comparison."""
    if not path:
        return ""
    return Path(path).as_posix().lower()


def same_page(path1: str, path2: str) -> bool:
    """
    Check if two doc page paths point to the same page.

    The ground truth stores page paths relative to the project root
    (test/docs/langchain/...), while results keep the path the pipeline was
    given, which can be relative or absolute. The paths match when the shorter
    one equals the end of the longer one, compared folder by folder.
    """
    parts1 = Path(normalize_path(path1)).parts
    parts2 = Path(normalize_path(path2)).parts
    n = min(len(parts1), len(parts2))
    return n > 0 and parts1[-n:] == parts2[-n:]


def normalize_term(text: Optional[str]) -> str:
    """
    Extracts the base term by removing any text after the first curly brace '{'.
    Also strips trailing parentheses and whitespace to get a clean identifier.
    Returns an empty string for None input to avoid false None == None matches.
    """
    # FIX #6: Return "" instead of None so that two refs with missing text
    # don't spuriously match each other via None == None.
    if text is None:
        return ""
    return text.split("(")[0].strip()


def compare_refs(ref1: Dict[str, Any], ref2: Dict[str, Any]) -> bool:
    """Check if two doc references match (filePath, line, text)."""
    # FIX #5: Normalise to a single line-number value so that refs using
    # "lineStart" and refs using "line" can still be compared correctly.
    line1 = ref1.get("lineStart") if ref1.get("lineStart") is not None else ref1.get("line")
    line2 = ref2.get("lineStart") if ref2.get("lineStart") is not None else ref2.get("line")

    t1 = normalize_term(ref1.get("rawText", ref1.get("text", "")))
    t2 = normalize_term(ref2.get("rawText", ref2.get("text", "")))

    return (
        line1 == line2
        and t1 == t2
        and same_page(ref1.get("filePath", ""), ref2.get("filePath", ""))
    )


def get_resolutions(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract a normalised list of resolutions from either a result or a GT entry.
    Checks 'resolutions', then 'resolution', then 'code_entity' so that all
    key variants used across both datasets are handled consistently.

    FIX #7: GT entries that store their resolution under "resolution" (singular)
    were previously never found, causing every such match to fail.
    """
    if entry.get("resolutions"):
        return entry["resolutions"]
    if entry.get("resolution"):
        return [entry["resolution"]]
    if entry.get("code_entity"):
        return [entry["code_entity"]]
    return []


def resolutions_match(
    resolutions: List[Dict[str, Any]],
    gt_resolutions: List[Dict[str, Any]],
) -> bool:
    """
    Return True only when every GT resolution is matched by exactly one result
    resolution (and vice-versa).

    FIX #3: Previously, a length mismatch caused is_correct to stay False with
    no diagnostic.  Now we return False explicitly so the caller can log the
    reason clearly.
    """
    if len(resolutions) != len(gt_resolutions):
        return False

    unmatched = list(resolutions)
    for gt_entity in gt_resolutions:
        gt_name   = gt_entity.get("name")
        gt_parent = gt_entity.get("parent") or gt_entity.get("parentName")
        gt_path   = normalize_path(gt_entity.get("filePath", ""))

        entity_match = False
        for i, resolution in enumerate(unmatched):
            res_name   = resolution.get("entity_name", resolution.get("name"))
            res_parent = resolution.get("entity_parent", resolution.get("parentName"))
            res_path   = normalize_path(resolution.get("entity_file_path", resolution.get("filePath", "")))

            ok = res_name == gt_name
            if ok and gt_parent is not None:
                ok = res_parent == gt_parent
            if ok and gt_path:
                ok = res_path.endswith(gt_path) or gt_path.endswith(res_path)

            if ok:
                entity_match = True
                unmatched.pop(i)
                break

        if not entity_match:
            return False

    return len(unmatched) == 0

def is_intentionally_excluded(doc_ref: Dict[str, Any]) -> bool:
    """
    Returns True for references that are deliberately absent from the ground
    truth and must therefore be treated as true negatives rather than extras.

    Specifically: type-like refs that originate from a code block AND sit
    inside a function-parameter scope AND have a firstSegment value are
    intentional non-entries — the extractor produces them but they are not
    linked in the GT by design.
    """
    return bool(
        doc_ref.get("firstSegment")
        and doc_ref.get("probableKind") == "type_like"
        and doc_ref.get("functionParamScope")
        and doc_ref.get("extractionSource") == "code_block"
    )

def evaluate(
    results_path: str,
    gt_path: str,
    report_path: str,
    execution_time: Optional[Union[float, str]] = None,
) -> None:
    with open(results_path) as f:
        results = json.load(f)
        results = [
            result for result in results 
            if not result["doc_ref"].get('isVariableResolved', False)
            and not is_intentionally_excluded(result["doc_ref"])
        ]

    with open(gt_path) as f:
        ground_truth = json.load(f)

    # Match each page in the results to its page in the ground truth. The
    # report lists every page under its ground truth path, so a page's results
    # and misses stay together whatever form of path the pipeline was given.
    gt_pages = {
        (gt if "rawText" in gt else gt.get("doc_ref", {})).get("filePath", "")
        for gt in ground_truth
    }
    page_labels: Dict[str, str] = {}
    for res in results:
        res_page = res.get("doc_ref", {}).get("filePath")
        if res_page and res_page not in page_labels:
            page_labels[res_page] = next(
                (gt_page for gt_page in gt_pages if same_page(res_page, gt_page)),
                res_page,
            )

    # Filter ground truth to only include references from files that appear in
    # the results (i.e. files that were actually processed).
    processed_pages = set(page_labels.values())
    ground_truth = [
        gt for gt in ground_truth
        if (gt if "rawText" in gt else gt.get("doc_ref", {})).get("filePath", "") in processed_pages
    ]

    tp = 0
    fp = 0
    fn = 0

    matched_gt_indices: set = set()
    evaluation_details: Dict[str, List[str]] = defaultdict(list)

    print(f"Evaluating {len(results)} results against {len(ground_truth)} ground truth entries...")

    for res in results:
        doc_ref      = res["doc_ref"]
        res_file_path = page_labels.get(doc_ref.get("filePath"), doc_ref.get("filePath", "Unknown File"))
        res_line      = doc_ref.get("lineStart", doc_ref.get("line", "?"))
        resolutions   = get_resolutions(res)

        # if doc_ref.get('isVariableResolved', False):
        #     continue
            
        # if is_intentionally_excluded(doc_ref):
        #     # Deliberately absent from GT — treat as true negative, skip.
        #     continue

        found_in_gt = False

        for gt_idx, gt in enumerate(ground_truth):
            if gt_idx in matched_gt_indices:
                continue

            gt_ref = gt if "rawText" in gt else gt.get("doc_ref", {})
            if not compare_refs(doc_ref, gt_ref):
                continue

            # Matched a GT entry — consume it.
            found_in_gt = True
            matched_gt_indices.add(gt_idx)

            gt_resolutions = get_resolutions(gt)
            gt_names = ", ".join(g.get("name", "Unknown") for g in gt_resolutions)

            # FIX #10: Show all resolution names in log messages, not just the first.
            res_names = ", ".join(
                r.get("entity_name", r.get("name", "Unknown")) for r in resolutions
            ) if resolutions else "None"

            if resolutions_match(resolutions, gt_resolutions):
                tp += 1
                evaluation_details[res_file_path].append(
                    f"  [Line {res_line}] ✓ Match: '{doc_ref.get('rawText')}' "
                    f"correctly linked to {gt_names}"
                )
            elif not resolutions:
                # System produced no link at all for this ref — pure miss, not a wrong assertion.
                fn += 1
                evaluation_details[res_file_path].append(
                    f"  [Line {res_line}] ✗ Missed (no resolution produced): "
                    f"'{doc_ref.get('rawText')}' expected [{gt_names}]"
                )
            else:
                # FIX #2: A mislink is both a FP (wrong link produced) AND a FN
                # (correct link not produced).  Previously only FP was counted,
                # which overstated recall.
                fp += 1
                fn += 1

                # FIX #3: Surface the reason (count mismatch vs. wrong entity).
                if len(resolutions) != len(gt_resolutions):
                    reason = (
                        f"resolution count mismatch "
                        f"(got {len(resolutions)}, expected {len(gt_resolutions)})"
                    )
                else:
                    reason = "wrong entity"

                evaluation_details[res_file_path].append(
                    f"  [Line {res_line}] ✗ Mislink ({reason}): "
                    f"'{doc_ref.get('rawText')}' linked to [{res_names}], "
                    f"expected [{gt_names}]"
                )
            break

        if not found_in_gt:
            if resolutions:
                # Result produced a link that isn't in GT at all → FP.
                fp += 1
                evaluation_details[res_file_path].append(
                    f"  [Line {res_line}] ⚠ Extra: "
                    f"'{doc_ref.get('rawText')}' linked to "
                    f"[{', '.join(r.get('entity_name', r.get('name', 'Unknown')) for r in resolutions)}], "
                    f"but not in Ground Truth"
                )
            # else: no link produced, not in GT → true negative; not counted.

    # Any GT entry that was never matched is a missed link → FN.
    for gt_idx, gt in enumerate(ground_truth):
        if gt_idx in matched_gt_indices:
            continue

        fn += 1
        gt_ref         = gt if "rawText" in gt else gt.get("doc_ref", {})
        gt_resolutions = get_resolutions(gt)
        expected_text  = gt_ref.get("text", gt_ref.get("rawText", ""))
        gt_names       = ", ".join(g.get("name", "Unknown") for g in gt_resolutions)
        gt_file_path   = gt_ref.get("filePath", "Unknown File")
        gt_line        = gt_ref.get("lineStart", gt_ref.get("line", "?"))

        evaluation_details[gt_file_path].append(
            f"  [Line {gt_line}] ✗ Missing: "
            f"Expected link for '{expected_text}' to [{gt_names}] was not found"
        )

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # ------------------------------------------------------------------ #
    # Report                                                               #
    # ------------------------------------------------------------------ #
    def format_time(t: Optional[Union[float, str]]) -> str:
        if t is None:
            return ""
        if isinstance(t, (int, float)):
            return f"{t / 60:.2f} minutes"
        s = str(t)
        if s.replace(".", "", 1).isdigit():
            return f"{float(s):.2f} seconds"
        return s

    time_str = format_time(execution_time)

    with open(report_path, "w") as f:
        f.write("=== DocAnchor Evaluation Report ===\n\n")
        if time_str:
            f.write(f"Link Recovery Time: {time_str}\n\n")
        f.write(f"Precision: {precision:.2%}\n")
        f.write(f"Recall:    {recall:.2%}\n")
        f.write(f"F1 Score:  {f1:.2%}\n\n")
        f.write(f"True Positives (Correct Links):  {tp}\n")
        f.write(f"False Positives (Wrong/Extra):   {fp}\n")
        f.write(f"False Negatives (Missed Links):  {fn}\n\n")
        f.write("--- Detailed Results ---\n")
        for file_path in sorted(evaluation_details.keys()):
            f.write(f"\nFile: {file_path}\n")
            for detail in evaluation_details[file_path]:
                f.write(detail + "\n")

    print("\nEvaluation Complete:")
    if time_str:
        print(f"Link Recovery Time: {time_str}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1 Score:  {f1:.2%}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate resolution accuracy")
    parser.add_argument("--results", default="resolution_results.json",  help="Path to resolution_results.json")
    parser.add_argument("--gt",      default="langchain_ground_truth.json", help="Path to ground_truth.json")
    parser.add_argument("--output",  default="evaluation_report.log",    help="Output report file")
    parser.add_argument("--time",    help="Link recovery execution time to display in the report")

    args = parser.parse_args()
    evaluate(args.results, args.gt, args.output, execution_time=args.time)