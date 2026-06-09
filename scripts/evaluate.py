import json
import argparse
from pathlib import Path
from typing import List, Dict, Any
from collections import defaultdict
import sys
from pathlib import Path

# Add project root to sys.path to allow running from scripts/ directory
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

def normalize_path(path: str) -> str:
    """Normalize file path for comparison."""
    if not path:
        return ""
    return Path(path).as_posix().lower()

def normalize_term(text):
    """
    Extracts the base term by removing any text after the first curly brace '{'.
    Also strips trailing parentheses and whitespace to get a clean identifier.
    """
    if text is None:
        return None
    if '{' in text:
        text = text.split('{')[0]
    return text.strip().rstrip('(').strip()

def compare_refs(ref1: Dict[str, Any], ref2: Dict[str, Any]) -> bool:
    """Check if two doc references match (filePath, line, text)."""
    path1 = normalize_path(ref1.get("filePath", ""))
    path2 = normalize_path(ref2.get("filePath", ""))
    
    line1 = ref1.get("lineStart", ref1.get("line"))
    line2 = ref2.get("lineStart", ref2.get("line"))
    
    t1 = normalize_term(ref1.get("rawText", ref1.get("text", "")))
    t2 = normalize_term(ref2.get("rawText", ref2.get("text", "")))
    
    return (path1.endswith(path2) or path2.endswith(path1)) and line1 == line2 and t1 == t2

def evaluate(results_path: str, gt_path: str, report_path: str, execution_time: float | str | None = None):
    with open(results_path) as f:
        results = json.load(f)
    
    with open(gt_path) as f:
        ground_truth = json.load(f)

    # Filter ground truth to only include references from files that exist in the results.
    # Just like the doc ref extraction tests, evaluation should only be run on actual resolved
    # references (i.e. references from documentation file paths that were actually processed).
    results_files = {
        normalize_path(res["doc_ref"].get("filePath", ""))
        for res in results
        if res.get("doc_ref", {}).get("filePath")
    }
    
    filtered_ground_truth = []
    for gt in ground_truth:
        gt_ref = gt if "rawText" in gt else gt.get("doc_ref", {})
        gt_file = normalize_path(gt_ref.get("filePath", ""))
        if gt_file in results_files:
            filtered_ground_truth.append(gt)
    ground_truth = filtered_ground_truth

    # TP: Result matches GT
    # FP: Result links to something, but it's wrong (or not in GT if we assume GT is exhaustive)
    # FN: GT entry not found in results or linked incorrectly
    
    tp = 0
    fp = 0
    fn = 0
    
    matched_gt_indices = set()
    
    print(f"Evaluating {len(results)} results against {len(ground_truth)} ground truth entries...")
    
    evaluation_details = defaultdict(list)

    for res_idx, res in enumerate(results):
        doc_ref = res["doc_ref"]
        res_file_path = doc_ref.get("filePath", "Unknown File")
        res_line = doc_ref.get("lineStart", doc_ref.get("line", "?"))
        
        resolutions = []
        if "resolutions" in res:
            resolutions = res["resolutions"]
        elif "resolution" in res:
            resolutions = [res["resolution"]] if res["resolution"] else []
        
        # Find matching GT entry
        found_in_gt = False
        for gt_idx, gt in enumerate(ground_truth):
            if gt_idx in matched_gt_indices:
                continue
                
            gt_ref = gt if "rawText" in gt else gt.get("doc_ref", {})
            # Match doc reference
            if compare_refs(doc_ref, gt_ref):
                found_in_gt = True
                matched_gt_indices.add(gt_idx)
                
                gt_resolutions = gt.get("resolutions", [])
                if not gt_resolutions and "code_entity" in gt and gt["code_entity"]:
                    gt_resolutions = [gt["code_entity"]]
                
                is_correct = False
                matched_res_name = None
                
                if len(resolutions) == len(gt_resolutions):
                    unmatched_resolutions = list(resolutions)
                    all_match = True
                    for gt_entity in gt_resolutions:
                        gt_name = gt_entity.get("name")
                        gt_parent = gt_entity.get("parent") or gt_entity.get("parentName")
                        gt_path = normalize_path(gt_entity.get("filePath", ""))
                        
                        entity_match = False
                        for i, resolution in enumerate(unmatched_resolutions):
                            res_name = resolution.get("entity_name", resolution.get("name"))
                            res_parent = resolution.get("entity_parent", resolution.get("parentName"))
                            res_path = normalize_path(resolution.get("entity_file_path", resolution.get("filePath", "")))
                            
                            res_correct = (res_name == gt_name)
                            if res_correct and gt_parent is not None:
                                res_correct = (res_parent == gt_parent)
                            if res_correct and gt_path:
                                res_correct = res_path.endswith(gt_path) or gt_path.endswith(res_path)
                            
                            if res_correct:
                                entity_match = True
                                unmatched_resolutions.pop(i)
                                break
                        
                        if not entity_match:
                            all_match = False
                            break
                    
                    if all_match and len(unmatched_resolutions) == 0:
                        is_correct = True
                        matched_res_name = gt_resolutions[0].get("name") if gt_resolutions else "None"
                
                if is_correct:
                    tp += 1
                    evaluation_details[res_file_path].append(f"  [Line {res_line}] ✓ Match: '{doc_ref.get('rawText')}' correctly linked to {matched_res_name}")
                else:
                    fp += 1
                    first_res_name = resolutions[0].get("entity_name", resolutions[0].get("name")) if resolutions else "None"
                    gt_names = ", ".join([g.get("name", "Unknown") for g in gt_resolutions])
                    evaluation_details[res_file_path].append(f"  [Line {res_line}] ✗ Mislink: '{doc_ref.get('rawText')}' linked to {first_res_name}, expected {gt_names}")
                break
        
        if not found_in_gt:
            if resolutions:
                # Platform found a link not in our GT (might be FP if GT is exhaustive)
                fp += 1
                first_res_name = resolutions[0].get("entity_name", resolutions[0].get("name"))
                evaluation_details[res_file_path].append(f"  [Line {res_line}] ⚠ Extra: Platform linked '{doc_ref.get('rawText')}' to {first_res_name}, but not in Ground Truth")
            else:
                # Correctly didn't link? (TN) - We usually don't count TN for this
                pass

    # Any GT entries left over are FNs
    for gt_idx, gt in enumerate(ground_truth):
        if gt_idx not in matched_gt_indices:
            fn += 1
            gt_ref = gt if "rawText" in gt else gt.get("doc_ref", {})
            
            gt_resolutions = gt.get("resolutions", [])
            if not gt_resolutions and "code_entity" in gt and gt["code_entity"]:
                gt_resolutions = [gt["code_entity"]]
            
            expected_text = gt_ref.get('text', gt_ref.get('rawText', ''))
            gt_names = ", ".join([g.get("name", "Unknown") for g in gt_resolutions])
            gt_file_path = gt_ref.get("filePath", "Unknown File")
            gt_line = gt_ref.get("lineStart", gt_ref.get("line", "?"))
            evaluation_details[gt_file_path].append(f"  [Line {gt_line}] ✗ Missing: Expected link for '{expected_text}' to {gt_names} was not found")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    with open(report_path, "w") as f:
        f.write("=== FluentDocs Evaluation Report ===\n\n")
        time_str = ""
        if execution_time is not None:
            if isinstance(execution_time, (int, float)):
                time_str = f"{execution_time / 60:.2f} minutes\n"
            else:
                time_str = str(execution_time)
                if time_str and not time_str.endswith("seconds") and not time_str.endswith("minutes") and time_str.replace(".", "", 1).isdigit():
                    time_str = f"{float(time_str):.2f} seconds"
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

    print(f"\nEvaluation Complete:")
    if execution_time is not None:
        if isinstance(execution_time, (int, float)):
            print(f"Link Recovery Time: {execution_time / 60:.2f} minutes")
        else:
            print(f"Link Recovery Time: {execution_time}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1 Score:  {f1:.2%}")
    print(f"Report saved to {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate resolution accuracy")
    parser.add_argument("--results", default='resolution_results.json', help="Path to resolution_results.json")
    parser.add_argument("--gt", default="langchain_ground_truth.json", help="Path to ground_truth.json")
    parser.add_argument("--output", default="evaluation_report.txt", help="Output report file")
    parser.add_argument("--time", help="Link recovery execution time to display in the report")
    
    args = parser.parse_args()
    evaluate(args.results, args.gt, args.output, execution_time=args.time)
