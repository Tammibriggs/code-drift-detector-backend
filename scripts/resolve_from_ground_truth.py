import json
import os
import argparse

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

def resolve_refs(extracted_path, ground_truth_path, output_path):
    """
    Resolves doc references in the extracted_doc_refs file by looking for similar 
    references in the ground_truth and copying their 'resolutions' field.
    """
    if not os.path.exists(extracted_path):
        print(f"Error: Extracted references file not found at {extracted_path}")
        return
    if not os.path.exists(ground_truth_path):
        print(f"Error: Ground truth file not found at {ground_truth_path}")
        return

    print(f"Loading extracted references from {extracted_path}...")
    with open(extracted_path, 'r') as f:
        extracted_refs = json.load(f)
    
    print(f"Loading ground truth from {ground_truth_path}...")
    with open(ground_truth_path, 'r') as f:
        ground_truth = json.load(f)
    
    # Create a lookup map from ground truth
    # Match criteria: rawText, probableKind, parent, firstSegment, codeBlockLanguage, packageURI, codeBlockTags
    lookup = {}
    for entry in ground_truth:
        # Extract base terms for rawText and parent
        entry['rawText'] = normalize_term(entry.get('rawText'))
        entry['parent'] = normalize_term(entry.get('parent'))
        entry['firstSegment'] = normalize_term(entry.get('firstSegment'))

        tags = entry.get('codeBlockTags') or []
        if isinstance(tags, list):
            tags = tuple(sorted(tags))

        key = (
            entry.get('rawText'),
            entry.get('probableKind'),
            entry.get('parent'),
            entry.get('firstSegment'),
            entry.get('codeBlockLanguage'),
            entry.get('packageURI'),
            tags
        )
        # Store resolutions if they exist and are not empty
        if 'resolutions' in entry and entry['resolutions']:
            lookup[key] = entry['resolutions']
        elif key not in lookup:
            lookup[key] = entry.get('resolutions', [])
    
    print(f"Indexing complete. {len(lookup)} unique reference patterns found in ground truth.")
    
    resolved_count = 0
    updated_count = 0
    for ref in extracted_refs:
        ref['rawText'] = normalize_term(ref.get('rawText'))
        ref['parent'] = normalize_term(ref.get('parent'))
        ref['firstSegment'] = normalize_term(ref.get('firstSegment'))

        # Ensure resolutions field exists
        if 'resolutions' not in ref:
            ref['resolutions'] = []

        tags = ref.get('codeBlockTags') or []
        if isinstance(tags, list):
            tags = tuple(sorted(tags))

        key = (
            ref.get('rawText'),
            ref.get('probableKind'),
            ref.get('parent'),
            ref.get('firstSegment'),
            ref.get('codeBlockLanguage'),
            ref.get('packageURI'),
            tags
        )
        
        if key in lookup:
            # Only update if the resolutions are different or if it was empty
            old_resolutions = ref.get('resolutions', [])
            new_resolutions = lookup[key]
            
            # Use the resolutions from ground truth (could be empty list)
            ref['resolutions'] = new_resolutions
            if new_resolutions:
                resolved_count += 1
            
            if old_resolutions != new_resolutions:
                updated_count += 1
            
    print(f"Finished processing.")
    print(f"- Total extracted references: {len(extracted_refs)}")
    print(f"- References with matching patterns in GT: {resolved_count}")
    print(f"- References where resolutions were actually updated/added: {updated_count}")
    
    print(f"Saving results to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(extracted_refs, f, indent=2)
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resolve doc references using ground truth mapping.")
    parser.add_argument("--extracted", default="extracted_doc_refs.json", help="Path to extracted_doc_refs.json")
    parser.add_argument("--ground-truth", default="ground_truth.json", help="Path to ground_truth.json")
    parser.add_argument("--output", default="extracted_doc_refs.json", help="Path to output file (defaults to overwriting extracted)")
    
    args = parser.parse_args()
    
    # Resolve relative paths relative to current working directory
    extracted_path = os.path.abspath(args.extracted)
    gt_path = os.path.abspath(args.ground_truth)
    out_path = os.path.abspath(args.output)
    
    resolve_refs(extracted_path, gt_path, out_path)
