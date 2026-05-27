from pathlib import Path
import json
import argparse
import shutil

def extract_code_files_from_truth():
    script_dir = Path(__file__).parent

    parser = argparse.ArgumentParser(description="Consolidated Extraction and Resolution Pipeline")
    parser.add_argument("--ground_truth", default="langchain_ground_truth.json", help="Path to ground truth JSON file for evaluation")
    parser.add_argument("--source_root", default="/home/tammibriggs/Downloads/langchain-sdks", help="Root directory where source files are located")
    parser.add_argument("--output_dir", default=str(script_dir / "copied-source"), help="Output directory for copied files")

    args = parser.parse_args()

    with open(args.ground_truth, "r") as f:
        gt_refs = json.load(f)

    print(f"Loaded {len(gt_refs)} document references.")

    # Collect all unique file paths from resolutions
    unique_paths = set()
    for obj in gt_refs:
        for resolution in obj.get("resolutions", []):
            file_path = resolution.get("filePath")
            if file_path:
                unique_paths.add(file_path)

    print(f"Found {len(unique_paths)} unique file paths.")

    source_root = Path(args.source_root)
    output_dir = Path(args.output_dir)

    copied, skipped = 0, 0

    for rel_path in sorted(unique_paths):
        src = source_root / rel_path
        dst = output_dir / rel_path

        if not src.exists():
            print(f"  [SKIP] Not found: {src}")
            skipped += 1
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"  [COPY] {src} -> {dst}")
        copied += 1

    print(f"\nDone. Copied: {copied}, Skipped: {skipped}")


if __name__ == "__main__":
    extract_code_files_from_truth()