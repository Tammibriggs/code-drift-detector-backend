---
trigger: always_on
---

# Project coding guidelines

## Comments
- Always add comments to make the code easier to understand.
- Comments should explain what the code does, why it exist, any tricky logic.


##  Code Entity Extractors (/home/tammibriggs/Desktop/Code/Python/fluentdocs-agent/app/extraction)
- When updating any of the language extractors to add a behavior/feature/functionality, always check if other extractors need that specific update based on their own coding conventions/patterns. E.g If you are adding a feature to extracting export aliases from the typescript extractor, check if other language extractors also have a concept of export aliases. If they do also update them to include that feature.

## Running the pipeline
- When running the pipeline using  scripts/run_pipeline.py, make sure to specify a doc file using the --docs flag. As it takes long to processing the default docs.
- Do not update the extracted_doc_refs_test.json file even if the test in scripts/run_pipeline.py as I want to manually inspect how the code changes has affected the extraction.