from pathlib import Path
import json
import argparse
import shutil
import sys

# Add project root to sys.path to allow running from scripts/ directory
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.constants import PACKAGE_FILES

def extract_code_files_from_truth():
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="Copy the SDK files that the ground truth links to into test/codes, for the code entity extraction test")
    parser.add_argument("--ground_truth", default=str(Path(project_root) / "langchain_ground_truth.json"), help="Path to ground truth JSON file for evaluation")
    parser.add_argument("--source_root", default=str(Path(project_root) / "langchain-sdks"), help="Root directory where source files are located (the SDK snapshot from the README)")
    parser.add_argument("--output_dir", default=str(script_dir / "codes"), help="Output directory for copied files")

    args = parser.parse_args()

    if not Path(args.source_root).exists():
        print(f"Source folder not found: {args.source_root}")
        print("Download the SDK snapshot as described in the README, or pass --source_root.")
        sys.exit(1)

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

    # --- New: copy package/init files from every relevant directory ---
    # Collect all unique ancestor dirs of copied files (relative to source_root)
    relevant_dirs = set()
    for rel_path in unique_paths:
        path = Path(rel_path)
        # Include the file's own directory and every parent up to source_root
        for parent in [path.parent, *path.parents]:
            if str(parent) in (".", ""):
                break
            relevant_dirs.add(parent)

    print(f"\nScanning {len(relevant_dirs)} directories for package/init files...")

    for rel_dir in sorted(relevant_dirs):
        for filename in PACKAGE_FILES:
            src = source_root / rel_dir / filename
            dst = output_dir / rel_dir / filename

            if not src.exists():
                continue

            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"  [COPY] {src} -> {dst}")
            copied += 1

    print(f"\nDone. Copied: {copied}, Skipped: {skipped}")


if __name__ == "__main__":
    extract_code_files_from_truth()