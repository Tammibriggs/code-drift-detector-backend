from pathlib import Path
import json

def has_callback_param_scope(ref, doc_refs_by_id):
    root_parent = doc_refs_by_id.get(ref.get("rootParentId"))

    return (
            (
                ref.get("callbackParamScope")
                and ref.get('probableKind') != "type_like"
            )
            or (
                root_parent
                and root_parent.get("callbackParamScope")
                and root_parent.get('probableKind') != "type_like"
            )
        )

def get(extracted_file="extracted_doc_refs.json"):
    with Path(extracted_file).open() as f:
        extracted_refs = json.load(f)

    doc_refs_by_id = {ref.get("_id"): ref for ref in extracted_refs if ref.get("_id")}

    extracted_refs = [
        ref
        for ref in extracted_refs
        if (
                ref.get("firstSegment")
                and ref.get('probableKind') == "type_like"
                and ref.get('functionParamScope')
                and ref.get('extractionSource') == "code_block"
            )
    ]

    for ref in extracted_refs:
        
        if "filePath" in ref and "lineStart" in ref:
            ref["filePath"] = f"{ref['filePath']}:{ref['lineStart']}"

    with open("review.log", "w") as f:
        json.dump(extracted_refs, f, indent=2)

if __name__ == "__main__":
    get()