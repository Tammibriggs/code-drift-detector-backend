# DocAnchor Engine

Backend for DocAnchor. It finds code mentioned in documentation and links each mention to the code element it refers to. Detecting when those mentions drift from the code is still in progress.

The linking is a reimplementation of **RecoDoc**, from the paper *Recovering Traceability Links between an API and Its Learning Resources* (Dagenais & Robillard, ICSE 2012), extended to more languages.

## Key terms

- **Code element** (or **entity**): a named part of the source code, such as a class, function, method or property. A **member** is a method or property that belongs to a class.
- **Alias:** another name for a code element, for example when it's exported under a different name. A **re-export** makes a code element available from a module other than the one that defines it.
- **Package:** the library a code element belongs to, such as an npm or PyPI package.
- **Code-like term** (or **term**): text in the docs that looks like code, such as a class or function name in inline code or a code block.
- **Reference:** one occurrence of a code-like term on a doc page. Its package, when known, comes from the imports in the page's code examples.
- **External reference:** a term that names something outside the code being linked, such as a language built-in or a standard-library function.
- **Candidate:** a code element whose name or alias matches a term, so the term might refer to it. The filters in step 4 narrow the candidates down to what the term actually refers to.
- **Link:** a connection from a reference to the code element it refers to. The paper calls these traceability links.
- **Drift:** when a reference no longer matches the code, for example because a method was renamed or its parameters changed after the docs were written.
- **Ground truth:** the correct links for a set of doc pages, used to score the engine's links.
- **Precision, recall and F1:** precision is the share of the engine's links that are correct, so wrong or extra links (false positives) lower it. Recall is the share of the ground truth's links that the engine found, so missed links (false negatives) lower it. F1 combines the two into one score.

## How it works

1. **Index the code.** Tree-sitter extractors collect classes, functions, methods, properties and other entities from Python, TypeScript/JavaScript, Go, Java and Ruby, plus CLI commands. Inheritance, aliases and re-exports are recorded too.
2. **Extract references from the docs.** Code-like terms are taken from inline code and code blocks in Markdown/MDX pages. Built-in and standard-library terms are dropped (RecoDoc's external reference filter).
3. **Find candidates.** Each term is looked up by its exact name or alias, keeping only entities whose language and package match the reference.
4. **Narrow the candidates** with RecoDoc's filters:
   - **Context:** many classes declare members (methods or properties) with the same name. A member is usually mentioned near its class, so this filter keeps only the candidates that belong to a class found near the term, or to a parent class or subclass of that class. It looks in three places, nearest first, and stops at the first with a match: the object or class the term is used on, the rest of its section, and the rest of the page.
   - **Abstract type:** when the candidates are overrides within one class hierarchy, keeps the base declaration.
   - **Strict:** makes the final decision and rejects all candidates when the evidence is weak. For example, if a member is used on an object but the context filter couldn't tell which class it belongs to, the member stays unlinked instead of being linked by name alone.
5. **Detect drift (in progress).** Each link is checked against the code for parameter count, parameter type, signature, typo, case and hierarchy mismatches, and references that match no code element are flagged as stale. This part is incomplete and hasn't been reviewed or verified yet.

### Differences from the paper

- RecoDoc parses Java. This version supports five languages through Tree-sitter.
- RecoDoc also links mailing lists and forums. This version covers Markdown/MDX docs only.
- Drift detection is being added on top of the recovered links (step 5).
- RecoDoc inferred the types of variables in Java code examples. This version only works out a variable's type from assignments and declared types, so some variables, such as loop variables and untyped function parameters, have no known type. To link the members used on them, the engine looks for the term each variable gets its value from. If only one term nearby has a type that declares those members, it picks that term. Otherwise, an optional LLM step (off by default) has Gemini read the page's code examples and choose the term, or decide that none fits. It only runs on pages with at least seven such cases, and scans started from the DocAnchor web app don't use it.

## Results

Measured on 16 pages of the LangChain docs (Python and TypeScript examples), linked against the LangChain and LangGraph SDK source code. The ground truth (`langchain_ground_truth.json`) has 1,371 references and was built by hand, with help from the scripts in `scripts/`.

| Precision | Recall | F1 |
|:-:|:-:|:-:|
| 96.2% | 86.8% | 91.3% |

- 1,190 correct links, 47 wrong or extra links, 181 missed.
- A link counts as correct only when it points to exactly the expected code element(s). A wrong link counts as both a false positive and a false negative.
- Indexing the code, extracting the references and linking them took about 30 seconds.
- SDK versions: Python `langchain` 1.2.15, `langchain-core` 1.3.0a1, `langgraph` 1.1.8; JavaScript `langchain` 1.3.1, `@langchain/core` 1.1.39, `@langchain/langgraph` 1.2.9, `@langchain/langgraph-sdk` 1.8.9.
- These results cover link recovery only. Drift detection hasn't been evaluated.

The paper reports 96% average precision and recall on four Java projects. The datasets and the way the metrics are counted differ, so the two sets of numbers are not directly comparable.

## Getting started

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Tammibriggs/docanchor-engine.git
cd docanchor-engine
uv sync
cp .env.example .env
```

### Run the pipeline locally

This links the LangChain doc pages in `test/docs/langchain` to the LangChain and LangGraph source code and scores the links against the ground truth. It doesn't connect to MongoDB or GitHub, so the placeholder values in `.env` are enough.

First, download the SDK source code used for the results above (35 MB). It unpacks into `langchain-sdks/`:

```bash
curl -fL https://github.com/Tammibriggs/docanchor-engine/releases/download/eval-sdks/langchain-sdks.tar.gz | tar -xz
```

Then run the pipeline:

```bash
uv run python scripts/run_pipeline.py --src langchain-sdks --docs test/docs/langchain --gt langchain_ground_truth.json
```

- `--src`: the source code to link against. `langchain-sdks` holds the Python and JavaScript LangChain and LangGraph repositories at the versions listed above. For your own project, pass its source folder.
- `--docs`: the Markdown/MDX pages to take references from, as a folder or a single file.
- `--gt`: the ground truth to score the links against. For your own docs, you'd need a ground truth in the same format. Without one, ignore the scores; the links are still written.

The links go to `resolution_results.json`, a readable list of linked and unlinked terms to `pipeline_report.txt`, and the scores to `evaluation_report.log`, all in the current folder. Other options:

- `--allow-llm`: turns on the LLM step (needs `GEMINI_API_KEY` in `.env`).
- `--cached-refs`: reuses the references saved by the previous run (`extracted_doc_refs.json`) instead of extracting them again, which also skips the LLM step.
- `--run-tests`: after the run, checks the extracted references and code elements against the reference files in `test/`. The code check extracts `test/codes`, a copy of the SDK files the ground truth links to, which `uv run python test/extract_code_files_from_truth.py` rebuilds from `langchain-sdks`.
- `--output`, `--report` and `--eval-report`: change the paths of the three files above.

### Run the API

Needs MongoDB and a GitHub App, with their values set in `.env`.

```bash
uv run python main.py
```

The API listens on port 3001. The DocAnchor web app starts scans by calling `POST /scan/execute`, either directly or through QStash. `GET /health` is a health check.

## Project structure

```
app/extraction/       Tree-sitter code entity extractors
app/doc_extraction/   reference extraction from Markdown/MDX
app/reconciliation/   candidate matching, filters, drift detection (in progress)
app/scanner/          scan orchestration (GitHub → MongoDB)
routers/              API routes
scripts/              pipeline, evaluation and ground-truth helper scripts
test/                 evaluation doc pages and the SDK files they reference
```

## Reference

Barthélémy Dagenais and Martin P. Robillard. 2012. Recovering Traceability Links between an API and Its Learning Resources. In *Proceedings of the 34th International Conference on Software Engineering (ICSE 2012)*, 47–57. [PDF](https://www.cs.mcgill.ca/~martin/papers/icse2012b.pdf)
