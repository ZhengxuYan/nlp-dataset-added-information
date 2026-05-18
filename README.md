# Dataset Added Information for NLP Dataset Papers

This repository contains the pipeline and paper artifacts for studying dataset
papers as **claim-level added information** rather than subjective novelty
labels.

The core definition is:

> A dataset adds information when its contribution ACUs are not supported, or
> only partially supported, by prior-support ACUs.

The LLM is used as an evidence auditor: it attributes each query dataset ACU to
prior-support ACUs and produces a structured support profile.

## What Is Included

- ACL Anthology 2023-2025 dataset-paper census pipeline.
- Full-text dataset extraction schema and runner.
- Citation-grounded prior-support benchmark construction.
- Prior-paper resolving and ACU extraction utilities.
- Retrieval and added-information attribution evaluation.
- Dataset description alignment validation.
- Paper-ready result tables and case-study artifacts.

Large generated datasets, PDFs, API caches, and raw ACL corpus files are not
tracked. See `docs/DATA.md`.

## Current Paper-Critical Results

The current validation set contains:

- 100 query dataset rows with citation-grounded prior-support ACUs.
- 128 processed prior papers.
- 619 linked prior-support ACUs.

Retrieval on the 100-query ACL benchmark:

| Method | MRR | R@1 | R@3 | R@5 | R@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.438 | 0.330 | 0.500 | 0.610 | 0.700 |
| MiniLM dense | 0.496 | 0.360 | 0.580 | 0.680 | 0.810 |
| Dense + BM25 fusion | 0.560 | 0.430 | 0.660 | 0.750 | 0.820 |
| GPT-5.4 listwise rerank | 0.792 | 0.720 | 0.870 | 0.890 | 0.920 |

Human evidence check over 100 ACU-level decisions:

| Annotator | Label accuracy | Evidence precision | Rationale groundedness |
| --- | ---: | ---: | ---: |
| Jason | 0.89 | 0.97 | 0.99 |
| Jiaxin | 0.91 | 0.95 | 0.95 |

Inter-annotator agreement:

- Support label: 0.90
- Selected evidence relevance: 0.94
- Rationale groundedness: 0.94

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For LLM-backed stages, set provider keys in your environment:

```bash
export OPENAI_API_KEY=...
export GOOGLE_API_KEY=...
```

## Quick Checks

```bash
python3 -m pytest tests -q
```

## Reproduction

The end-to-end pipeline is documented in `docs/PIPELINE.md`.

The final result artifacts are in `artifacts/paper_results/`.

Important scripts:

- `scripts/run_dataset_census_classifier.py`
- `scripts/run_fulltext_dataset_extraction.py`
- `scripts/build_prior_support_benchmark_candidates.py`
- `scripts/judge_prior_support_candidates.py`
- `scripts/match_prior_candidates_to_references.py`
- `scripts/materialize_prior_reference_queue.py`
- `scripts/resolve_prior_reference_queue.py`
- `scripts/build_acl_prior_support_benchmark_rows.py`
- `scripts/evaluate_completed_benchmark_rows.py`
- `scripts/build_paper_results.py`
- `scripts/validate_dataset_description.py`

## Citation / Release Status

This repository is being prepared for paper submission. Some large data files
are intentionally excluded and should be regenerated or distributed through an
external artifact host.
