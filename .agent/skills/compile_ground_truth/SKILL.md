---
name: Compile Ground Truth
description: Compiles ground truth traceability links for a specific documentation file by analyzing extracted doc references and code entities.
---

# Compile Ground Truth Skill

This skill allows the Agent to recover and verify traceability links between documentation and code, and append the verified links to the ground truth dataset.

## Target Repositories and Directories
- **Agent Directory:** `/home/tammibriggs/Desktop/Code/Python/fluentdocs-agent`
- **Documentation:** `/home/tammibriggs/Downloads/langchain-docs/src/oss/langchain`
- **Source Code (SDKs):** `/home/tammibriggs/Downloads/langchain-sdks`
- **Ground Truth File:** `/home/tammibriggs/Desktop/Code/Python/fluentdocs-agent/ground_truth.json`
- **Doc Refs Data:** `/home/tammibriggs/Desktop/Code/Python/fluentdocs-agent/extracted_doc_refs.json`
- **Entities Data:** `/home/tammibriggs/Desktop/Code/Python/fluentdocs-agent/extracted_entities.json`

## Workflow Steps

### 1. Execute Pipeline Extraction
Given a `<specified-docs-file>`, run the following pipeline command from the Agent Directory using the virtual environment:
```bash
.venv/bin/python3 run_pipeline.py --docs <specified-docs-file>
```
Wait for the command to finish. This will populate `extracted_doc_refs.json` and `extracted_entities.json`.

> [!WARNING]
> DO NOT refer to or use `resolution_results.json` or `pipeline_report.txt` as a reference when compiling the ground truth. These files represent the pipeline's current (and potentially incorrect) automated predictions, which your manual ground truth will eventually be used to evaluate against.


### 2. Read Extracted Documentation References
Read the contents of `extracted_doc_refs.json`. This file contains all the code-like terms extracted from the `<specified-docs-file>`.

### 3. Filter Valid References
Iterate through the extracted doc references. **Skip** the reference if:
- It is not actually a code term (e.g., generic text mistaken for code).
- It is a parameter reference.

**Only link** the following types of references:
- Functions
- Methods
- Classes
- Interfaces
- Enums
- Accessors

### 4. Resolve Entities
For each valid doc reference:
- Read `extracted_entities.json` (or use search tools) to find code entities that represent the exact term.
- Evaluate the term details (e.g., `probableKind`, `codeBlockLanguage`, `surroundingText` [if available], `parent`, `extractionSource`) to select the correct candidate.

### 5. Verify via Source Code
If the details in `extracted_entities.json` are not sufficient to confidently confirm the link, use the `view_file` tool to inspect the source code within `/home/tammibriggs/Downloads/langchain-sdks` (using the candidate's `filePath`) to guarantee it is the exact entity being described in the docs.

### 6. Append to Ground Truth
Once a reference is confidently resolved, append its results to the ground truth array in `ground_truth.json`.
The format to append should match the existing structure:
```json
{
    "rawText": "<From DocRef>",
    "extractionSource": "<From DocRef>",
    "sectionHeading": "<From DocRef>",
    "lineStart": <From DocRef>,
    "lineEnd": <From DocRef>,
    "probableKind": "<From DocRef>",
    "parent": "<From DocRef>",
    "variableName": "<From DocRef>",
    "firstSegment": "<From DocRef>",
    "codeBlockLanguage": "<From DocRef>",
    "filePath": "<From DocRef>",
    "resolutions": [
        {
            "name": "<From Entity>",
            "type": "<From Entity>",
            "filePath": "<From Entity>",
            "lineStart": <From Entity>,
            "lineEnd": <From Entity>,
            "signature": "<From Entity>",
            "parentName": "<From Entity>",
            "isExported": <From Entity>,
            "isSupportingType": <From Entity>,
            "inheritanceChain": <From Entity>,
            "aliases": <From Entity>,
            "language": "<From Entity>",
            "packageURI": "<From Entity>",
            "_id": "<From Entity>"
        }
    ]
}
```
**Note:** Some references might correctly resolve to multiple entities (e.g., cross-language and cross-package implementations). Include all valid matches in the `resolutions` array, similar to the existing elements in `ground_truth.json`.

### 7. Iterate and Complete
Continue this process until all valid doc references for `<specified-docs-file>` have been mapped and added to `ground_truth.json`.
