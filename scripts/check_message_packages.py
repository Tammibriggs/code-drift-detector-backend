import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Set
from collections import defaultdict

# Add project root to sys.path to allow imports from app/
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.doc_extraction.extractor import extract_doc_references
from app.doc_extraction.post_processing import resolve_cross_page_variables, resolve_inline_package_uris

# Extensible list of target message types
TARGET_MESSAGES = [
    "ToolMessage",
    "AIMessage",
    "HumanMessage",
    "SystemMessage",
    "ToolCallWithResult"
]

def scan_docs(docs_path: Path, target_names: List[str]):
    """
    Scans documentation files, extracts references, and finds unique packageURIs
    for the specified target names.
    """
    print(f"Scanning documentation in: {docs_path}")
    
    all_refs = []
    files_to_scan = []
    
    if docs_path.is_file():
        if docs_path.suffix.lower() in ('.md', '.mdx'):
            files_to_scan.append(docs_path)
    else:
        for dirpath, dirnames, filenames in os.walk(docs_path):
            # Skip hidden directories like .antigravity
            dirnames[:] = [d for d in dirnames if not d.startswith('.')]
            for filename in filenames:
                if filename.lower().endswith(('.md', '.mdx')):
                    files_to_scan.append(Path(dirpath) / filename)
    
    print(f"Found {len(files_to_scan)} files.")
    
    # Track packageURIs for each target name
    # name -> set of packageURIs
    results = defaultdict(set)
    
    for file_path in files_to_scan:
        try:
            content = file_path.read_text(encoding='utf-8')
            # Extract doc references (includes intra-page variable resolution)
            refs = list(extract_doc_references(content))
            
            for ref in refs:
                # Add file path for cross-page resolution if needed
                ref['filePath'] = file_path.as_posix()
                all_refs.append(ref)
        except Exception as e:
            # Skip errors silently for the final report
            pass

    print(f"Extracted {len(all_refs)} total references.")
    
    # Run cross-page variable resolution to propagate packageURIs
    print("Running cross-page variable resolution...")
    resolve_cross_page_variables(all_refs)

    # Resolve inline package URIs
    print("Resolving inline package URIs...")
    resolve_inline_package_uris(all_refs)
    
    # Collect results
    for ref in all_refs:
        name = ref.get("rawText")
        package_uris = ref.get("packageURIs") or []
        
        for package_uri in package_uris:
            # Also check if it's in a chain (e.g. AIMessage.isInstance)
            if "." in name:
                base_name = name.split(".")[0]
                if base_name in target_names and package_uri:
                    results[base_name].add(package_uri)
            
            if name in target_names and package_uri:
                results[name].add(package_uri)
            
    # Print findings
    print("\n" + "="*50)
    print("UNIQUE PACKAGE URIs FOR TARGET MESSAGES")
    print("="*50)
    
    for name in target_names:
        uris = sorted(list(results[name]))
        print(f"\n{name}:")
        if uris:
            for uri in uris:
                print(f"  - {uri}")
        else:
            print("  - (No packageURI found)")
    print("="*50)

if __name__ == "__main__":
    # Default docs path from run_pipeline.py pattern
    default_docs = "/home/tammibriggs/Downloads/langchain-docs-main"
    
    docs_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(default_docs)
    
    if not docs_path.exists():
        print(f"Error: Path {docs_path} does not exist.")
        sys.exit(1)
        
    scan_docs(docs_path, TARGET_MESSAGES)
