import json
import os
from collections import defaultdict
from pathlib import Path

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


def analyze_groupings():
    # Path to the test extracted doc references
    json_path = Path("/home/tammibriggs/Desktop/Code/Python/fluentdocs-agent/test/extracted_doc_refs_test.json")
    if not json_path.exists():
        print(f"Error: JSON file not found at {json_path}")
        return

    with open(json_path, "r") as f:
        doc_refs = json.load(f)

    print(f"Loaded {len(doc_refs)} document references.")

    # 1. Build ID to rawText map to resolve parent references
    id_to_text = {ref["_id"]: ref["rawText"] for ref in doc_refs if "_id" in ref}

    # 2. Group globally
    # Group key: (rawText, probableKind, parent_text, codeBlockTags, packageURIs, pageLanguages, firstSegment)
    global_groups = defaultdict(list)

    for ref in doc_refs:
        # Resolve parent ID to parent rawText if it exists in our map
        parent_val = ref.get("parent")
        parent_text = id_to_text.get(parent_val, parent_val) if parent_val else None
        parent_text = normalize_term(parent_text)

        # Convert list fields to sorted tuples to make them hashable
        tags = tuple(sorted(ref.get("codeBlockTags") or []))
        pkg_uris = tuple(sorted(ref.get("packageURIs") or []))
        langs = tuple(sorted(ref.get("pageLanguages") or []))

        ref["rawText"] = normalize_term(ref.get("rawText"))
        ref["firstSegment"] = normalize_term(ref.get("firstSegment"))

        key = (
            ref.get("rawText"),
            ref.get("probableKind"),
            parent_text,
            tags,
            pkg_uris,
            langs,
            ref.get("firstSegment")
        )
        global_groups[key].append(ref)

    # 3. Analyze groupings and build report
    total_refs = len(doc_refs)
    total_groups = len(global_groups)
    
    # Calculate group size distributions
    size_dist = defaultdict(int)
    multi_page_groups_count = 0
    
    detailed_lines = []
    detailed_lines.append("=== DETAILED GROUPINGS (Global Group -> Page Group) ===\n")

    # Sort groups by size descending to see the largest/most common references
    sorted_groups = sorted(global_groups.items(), key=lambda x: len(x[1]), reverse=True)

    for key, refs in sorted_groups:
        group_size = len(refs)
        size_dist[group_size] += 1

        # Group by filePath (page grouping)
        page_groups = defaultdict(list)
        for ref in refs:
            page_groups[ref.get("filePath")].append(ref)
        
        num_pages = len(page_groups)
        if num_pages > 1:
            multi_page_groups_count += 1

        # Format key information
        raw_text, probable_kind, parent_text, tags, pkg_uris, langs, first_seg = key
        
        detailed_lines.append(f"Global Group: \"{raw_text}\" (size: {group_size}, pages: {num_pages})")
        detailed_lines.append(f"  probableKind:      {probable_kind}")
        detailed_lines.append(f"  parent:            {parent_text}")
        detailed_lines.append(f"  codeBlockTags:     {list(tags)}")
        detailed_lines.append(f"  packageURIs:       {list(pkg_uris)}")
        detailed_lines.append(f"  pageLanguages:     {list(langs)}")
        detailed_lines.append(f"  firstSegment:      {first_seg}")
        detailed_lines.append("  Page Breakdowns:")
        
        # Sort pages by count descending
        sorted_pages = sorted(page_groups.items(), key=lambda x: len(x[1]), reverse=True)
        for file_path, page_refs in sorted_pages:
            # Display relative path for brevity
            display_path = file_path.split("/")[-1].upper()
            # if "/oss/" in file_path:
            #     display_path = "src/oss/" + file_path.split("/oss/")[-1]
            detailed_lines.append(f"    - {display_path}: {len(page_refs)} occurrence(s)")
            for ref in page_refs:
                detailed_lines.append(f"        {file_path}:{ref.get('lineStart')}")

        detailed_lines.append("-" * 60)

    # Compile the summary report
    summary = []
    summary.append("=== FLUENTDOCS REFERENCE GROUPING ANALYSIS ===")
    summary.append(f"Total References Processed: {total_refs}")
    summary.append(f"Total Unique Global Groups: {total_groups}")
    summary.append(f"Average References per Group: {total_refs / total_groups:.2f}")
    summary.append(f"Global Groups spanning >1 Page: {multi_page_groups_count} ({multi_page_groups_count / total_groups * 100:.2f}% of groups)")
    summary.append("")
    summary.append("--- Group Size Distribution ---")
    
    # Bucket distribution for readability
    buckets = {
        "Size 1": 0,
        "Size 2": 0,
        "Size 3-5": 0,
        "Size 6-10": 0,
        "Size 11-20": 0,
        "Size >20": 0
    }
    for size, count in size_dist.items():
        if size == 1:
            buckets["Size 1"] += count
        elif size == 2:
            buckets["Size 2"] += count
        elif 3 <= size <= 5:
            buckets["Size 3-5"] += count
        elif 6 <= size <= 10:
            buckets["Size 6-10"] += count
        elif 11 <= size <= 20:
            buckets["Size 11-20"] += count
        else:
            buckets["Size >20"] += count

    for bucket, count in buckets.items():
        pct = count / total_groups * 100
        summary.append(f"  {bucket}: {count} groups ({pct:.2f}%)")
    
    summary.append("\n" + "="*60 + "\n")
    
    full_report = "\n".join(summary) + "\n" + "\n".join(detailed_lines)
    
    # Print summary to stdout
    print("\n".join(summary))
    
    # Try writing to file, return output data
    output_file = "/home/tammibriggs/Desktop/Code/Python/fluentdocs-agent/scripts/grouping_analysis.log"
    try:
        with open(output_file, "w") as f:
            f.write(full_report)
        print(f"\nFull report written to {output_file}")
    except OSError as e:
        print(f"\nWarning: Could not write file directly due to OS environment: {e}")
        
    return full_report

if __name__ == "__main__":
    analyze_groupings()
