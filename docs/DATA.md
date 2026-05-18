# Data Manifest

This clean repository intentionally tracks only lightweight summaries and
paper-ready reports.

## Not Tracked

The following are generated or external artifacts and should not be committed:

- ACL Anthology corpus checkout.
- Downloaded PDFs.
- GROBID TEI XML files.
- Full census JSONL outputs.
- Full full-text extraction JSONL outputs.
- Retrieval and LLM cache directories.
- Provider credentials.

## Expected External Inputs

For a full rerun, place or point scripts to:

- ACL Anthology corpus: `/path/to/ACL-anthology-corpus`
- ACL metadata JSONL: `ACL-anthology-corpus/data/metadata.jsonl`
- Optional GROBID XML: `ACL-anthology-corpus/data/grobid_xml/`

The pipeline can also download PDFs directly from ACL Anthology and arXiv for
paper text extraction.

## Tracked Lightweight Artifacts

- `data/census/*summary*.json|md`
- `data/census/acl_validation_annotation_eval.json`
- `data/benchmark/*summary.json`
- `data/benchmark/retrieval_cache/*report.json|md`
- `artifacts/paper_results/*`

These files are enough to inspect the paper's main results without carrying the
full generated corpus.
