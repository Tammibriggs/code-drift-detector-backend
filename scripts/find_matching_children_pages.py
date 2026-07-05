#!/usr/bin/env python3
import asyncio
import os
import sys
import json
import argparse
from collections import defaultdict
from pathlib import Path

# Add project root to sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Mock resolv.conf for sandboxed environments where network is isolated
try:
    import dns.resolver
    original_read = dns.resolver.Resolver.read_resolv_conf
    def mock_read(self, filename=None):
        try:
            original_read(self, filename)
        except Exception:
            self.nameservers = ['8.8.8.8']
    dns.resolver.Resolver.read_resolv_conf = mock_read
except ImportError:
    pass

from app.db.motor_client import connect_db, get_db
from app.config import settings

def is_target_child(ref, refs_by_id):
    parent_id = ref.get("parent")
    if not parent_id:
        return False

    p_ref = refs_by_id.get(str(parent_id))
    root_parent_id = ref.get("rootParentId")
    root_parent = refs_by_id.get(str(root_parent_id)) if root_parent_id else None
    
    # Check if this child or its root parent has callbackParamScope
    has_callback_param_scope = (
        ref.get("callbackParamScope")
        or (
            root_parent
            and root_parent.get("callbackParamScope")
        )
    )
    
    # Condition: parent is an unknown local parameter/variable, and not callback parameter scope
    return (
        p_ref is not None
        and p_ref.get("rawText") == p_ref.get("firstSegment")
        and p_ref.get("probableKind") == "unknown"
        and p_ref.get("extractionSource") == "code_block"
    ) and not has_callback_param_scope

async def fetch_from_db():
    print("[DB] Connecting to MongoDB...")
    await connect_db()
    db = get_db()
    
    print("[DB] Fetching doc references...")
    refs_cursor = db.docreferences.find({})
    doc_refs = await refs_cursor.to_list(length=None)
    
    print(f"[DB] Fetched {len(doc_refs)} doc references.")
    
    print("[DB] Fetching doc pages metadata...")
    pages_cursor = db.docpages.find({}, {"_id": 1, "path": 1, "title": 1})
    pages = await pages_cursor.to_list(length=None)
    
    # Map page ID to page info
    pages_map = {str(p["_id"]): p for p in pages}
    
    # Normalize ID keys to strings for python compatibility
    for ref in doc_refs:
        ref["_id"] = str(ref["_id"])
        if ref.get("parent"):
            ref["parent"] = str(ref["parent"])
        if ref.get("rootParentId"):
            ref["rootParentId"] = str(ref["rootParentId"])
        if ref.get("docPageId"):
            ref["docPageId"] = str(ref["docPageId"])
            
    return doc_refs, pages_map

def load_from_json(json_path):
    print(f"[JSON] Loading doc references from {json_path}...")
    with open(json_path, "r", encoding="utf-8") as f:
        doc_refs = json.load(f)
    print(f"[JSON] Loaded {len(doc_refs)} doc references.")
    
    # Create a mock pages map based on file paths
    pages_map = {}
    for ref in doc_refs:
        file_path = ref.get("filePath") or "unknown_page"
        doc_page_id = ref.get("docPageId") or file_path
        ref["docPageId"] = doc_page_id
        if doc_page_id not in pages_map:
            pages_map[doc_page_id] = {
                "_id": doc_page_id,
                "path": file_path,
                "title": Path(file_path).stem.replace("-", " ").title()
            }
            
    return doc_refs, pages_map

async def main():
    parser = argparse.ArgumentParser(description="Find pages matching the matching children condition.")
    parser.add_argument("--threshold", type=int, default=7, help="Threshold count of matching children (default: 7)")
    parser.add_argument("--cached", action="store_true", help="Force load from extracted_doc_refs.json instead of DB")
    parser.add_argument("--json-path", default="extracted_doc_refs.json", help="Path to local JSON cache")
    args = parser.parse_args()

    doc_refs = []
    pages_map = {}
    
    if args.cached:
        doc_refs, pages_map = load_from_json(args.json_path)
    else:
        try:
            doc_refs, pages_map = await fetch_from_db()
        except Exception as e:
            print(f"[Warning] Failed to fetch from database: {e}")
            print("[Warning] Falling back to local JSON cache...")
            if os.path.exists(args.json_path):
                doc_refs, pages_map = load_from_json(args.json_path)
            else:
                print(f"[Error] Local cache file {args.json_path} not found either.")
                sys.exit(1)

    # 1. Map references by ID
    refs_by_id = {str(ref["_id"]): ref for ref in doc_refs if "_id" in ref}
    
    # 2. Populate rootParentId if missing (traverse parent links)
    # for ref in doc_refs:
    #     if not ref.get("rootParentId") and ref.get("parent"):
    #         visited = set()
    #         curr = ref
    #         while curr.get("parent"):
    #             parent_id = str(curr["parent"])
    #             if parent_id in visited:
    #                 break
    #             visited.add(parent_id)
    #             parent_ref = refs_by_id.get(parent_id)
    #             if not parent_ref:
    #                 break
    #             curr = parent_ref
    #         ref["rootParentId"] = curr.get("_id")

    # 3. Group by page and filter matching children
    page_matching_children = defaultdict(list)
    for ref in doc_refs:
        if is_target_child(ref, refs_by_id):
            page_id = ref.get("docPageId")
            page_matching_children[page_id].append(ref)
            
    # 4. Filter and report pages matching threshold
    matching_pages = []
    non_matching_pages = []
    
    for page_id, children in page_matching_children.items():
        page_info = pages_map.get(str(page_id), {"path": str(page_id), "title": "Unknown"})
        page_report = {
            "id": page_id,
            "path": page_info.get("path"),
            "title": page_info.get("title"),
            "count": len(children),
            "children": children
        }
        if len(children) >= args.threshold:
            matching_pages.append(page_report)
        else:
            non_matching_pages.append(page_report)
            
    # Sort pages by count descending
    matching_pages.sort(key=lambda x: x["count"], reverse=True)
    non_matching_pages.sort(key=lambda x: x["count"], reverse=True)
    
    print("\n" + "="*80)
    print(f"REPORT: Pages matching condition (threshold: >= {args.threshold} target children)")
    print("="*80)
    
    if not matching_pages:
        print("No pages matched the threshold.")
    else:
        for idx, page in enumerate(matching_pages):
            print(f"\n{idx+1}. {page['title']} (Count: {page['count']})")
            print(f"   Path: {page['path']}")
            print("   Matching Children:")
            for child in page["children"]:
                parent_text = refs_by_id.get(str(child.get("parent")), {}).get("rawText", "unknown")
                print(f"     - Line {child.get('lineStart')}: {child.get('rawText')} (Parent: {parent_text})")
                
    print("\n" + "="*80)
    print(f"Other pages with matching children below threshold (< {args.threshold})")
    print("="*80)
    
    if not non_matching_pages:
        print("No other pages found.")
    else:
        for idx, page in enumerate(non_matching_pages):
            print(f"  - {page['title']}: {page['count']} matching child/children ({page['path']})")
            
    print("\n" + "="*80)
    print(f"Summary: {len(matching_pages)} matching page(s) out of {len(page_matching_children)} page(s) with matching children.")
    print("="*80)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting...")
        sys.exit(0)
