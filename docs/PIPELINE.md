# Pipeline

This document describes the current ACL-based pipeline.

## 1. Build ACL 2023-2025 Catalog

```bash
python3 scripts/build_acl_anthology_catalog.py \
  --acl-corpus-dir /path/to/ACL-anthology-corpus \
  --years 2023 2024 2025 \
  --scope all \
  --output-jsonl data/census/acl_anthology/acl_anthology_2023_2025_all.jsonl
```

Merge abstracts if available:

```bash
python3 scripts/merge_acl_anthology_abstracts.py \
  --catalog data/census/acl_anthology/acl_anthology_2023_2025_all.jsonl \
  --output-jsonl data/census/acl_anthology/acl_anthology_2023_2025_all_with_abstracts.jsonl
```

## 2. Classify Dataset-Introducing Papers

```bash
python3 scripts/run_dataset_census_classifier.py \
  --catalog data/census/acl_anthology/acl_anthology_2023_2025_all_with_abstracts.jsonl \
  --backend gemini \
  --model gemini-3.1-flash-lite \
  --batch-size 8 \
  --workers 8 \
  --output-jsonl data/census/acl_gemini_flashlite_all.jsonl \
  --error-jsonl data/census/acl_gemini_flashlite_all.errors.jsonl
```

Normalize and summarize:

```bash
python3 scripts/normalize_dataset_census_output.py \
  --input-jsonl data/census/acl_gemini_flashlite_all.jsonl \
  --output-jsonl data/census/acl_gemini_flashlite_all.clean.jsonl

python3 scripts/summarize_dataset_census.py \
  data/census/acl_gemini_flashlite_all.clean.jsonl \
  --output-json data/census/acl_gemini_flashlite_all_clean_summary.json
```

## 3. Extract Full-Text Dataset ACUs

```bash
python3 scripts/run_fulltext_dataset_extraction.py \
  --census-jsonl data/census/acl_gemini_flashlite_all.clean.jsonl \
  --acl-corpus-dir /path/to/ACL-anthology-corpus \
  --source-types downloaded_pdf_text \
  --backend gemini \
  --model gemini-3.1-flash-lite \
  --workers 6 \
  --max-retries 2 \
  --request-timeout-ms 120000 \
  --download-timeout 60 \
  --max-output-tokens 8192 \
  --text-char-limit 30000 \
  --output-jsonl data/census/fulltext_dataset_extractions_pdf_all.jsonl \
  --error-jsonl data/census/fulltext_dataset_extractions_pdf_all.errors.jsonl
```

## 4. Construct Prior-Support Benchmark

Generate LLM prior candidates:

```bash
python3 scripts/build_prior_support_benchmark_candidates.py \
  --extractions-jsonl data/census/fulltext_dataset_extractions_random300.jsonl \
  --sample-mode random \
  --sample-seed 2026 \
  --min-acus 3 \
  --llm-expand \
  --model gpt-5.4-mini \
  --output-jsonl data/benchmark/acl_prior_support_benchmark_candidates_random257.jsonl
```

Second-pass candidate judging:

```bash
python3 scripts/judge_prior_support_candidates.py \
  --input-jsonl data/benchmark/acl_prior_support_benchmark_candidates_random257.jsonl \
  --model gpt-5.4-mini \
  --output-jsonl data/benchmark/acl_prior_support_benchmark_candidates_random257_judged.jsonl
```

Match candidates to query-paper bibliography:

```bash
python3 scripts/match_prior_candidates_to_references.py \
  --input-jsonl data/benchmark/acl_prior_support_benchmark_candidates_random257_judged.jsonl \
  --model gpt-5.4-mini \
  --max-references 80 \
  --output-jsonl data/benchmark/acl_prior_support_reference_matches_random257.jsonl
```

Materialize and resolve prior references:

```bash
python3 scripts/materialize_prior_reference_queue.py \
  --input-jsonl data/benchmark/acl_prior_support_reference_matches_random257.jsonl \
  --output-jsonl data/benchmark/acl_prior_support_reference_queue_random257.jsonl \
  --summary-json data/benchmark/acl_prior_support_reference_queue_random257_summary.json

python3 scripts/resolve_prior_reference_queue.py \
  --input-jsonl data/benchmark/acl_prior_support_reference_queue_random257.jsonl \
  --output-jsonl data/benchmark/acl_prior_support_reference_queue_random257_resolved.jsonl
```

## 5. Extract Prior ACUs

```bash
python3 scripts/materialize_prior_fulltext_inputs.py \
  --input-jsonl data/benchmark/acl_prior_support_reference_queue_random257_resolved.jsonl \
  --output-jsonl data/benchmark/acl_prior_support_prior_fulltext_inputs_pdf130.jsonl

python3 scripts/run_fulltext_dataset_extraction.py \
  --census-jsonl data/benchmark/acl_prior_support_prior_fulltext_inputs_pdf130.jsonl \
  --source-types downloaded_pdf_text \
  --backend gemini \
  --model gemini-3.1-flash-lite \
  --workers 6 \
  --output-jsonl data/benchmark/acl_prior_support_prior_acu_extractions_pdf130.jsonl
```

Build completed benchmark rows:

```bash
python3 scripts/build_acl_prior_support_benchmark_rows.py \
  --query-jsonl data/benchmark/acl_prior_support_benchmark_candidates_random257_judged.jsonl \
  --reference-queue-jsonl data/benchmark/acl_prior_support_reference_queue_random257_resolved.jsonl \
  --prior-input-jsonl data/benchmark/acl_prior_support_prior_fulltext_inputs_pdf130.jsonl \
  --prior-extractions-jsonl data/benchmark/acl_prior_support_prior_acu_extractions_pdf130.jsonl \
  --output-jsonl data/benchmark/acl_prior_support_benchmark_completed_from_pdf130.jsonl \
  --summary-json data/benchmark/acl_prior_support_benchmark_completed_from_pdf130_summary.json
```

## 6. Evaluate Retrieval

```bash
TOKENIZERS_PARALLELISM=false python3 scripts/evaluate_completed_benchmark_rows.py \
  --acl-benchmark-jsonl data/benchmark/acl_prior_support_benchmark_completed_from_pdf130.jsonl \
  --prior-extractions-jsonl data/benchmark/acl_prior_support_prior_acu_extractions_pdf130.jsonl \
  --top-k 10 \
  --methods lexical dense fusion gpt_5_4_listwise_rerank \
  --retrieval-only \
  --model gpt-5.4 \
  --rerank-depth 50 \
  --output-json data/benchmark/retrieval_cache/acl_pdf130_retrieval_with_gpt54_rerank_report.json \
  --output-markdown data/benchmark/retrieval_cache/acl_pdf130_retrieval_with_gpt54_rerank_report.md
```

## 7. Evaluate Added-Information Attribution

```bash
TOKENIZERS_PARALLELISM=false python3 scripts/evaluate_completed_benchmark_rows.py \
  --acl-benchmark-jsonl data/benchmark/acl_prior_support_benchmark_completed_from_pdf130.jsonl \
  --prior-extractions-jsonl data/benchmark/acl_prior_support_prior_acu_extractions_pdf130.jsonl \
  --top-k 10 \
  --methods fusion \
  --retrieval-only \
  --run-attribution \
  --attribution-method llm \
  --attribution-conditions oracle fusion \
  --model gpt-5.4-mini \
  --attribution-output-jsonl data/benchmark/retrieval_cache/acl_pdf130_gpt54mini_oracle_fusion_attribution_rows.jsonl \
  --attribution-annotation-jsonl data/benchmark/retrieval_cache/acl_pdf130_gpt54mini_oracle_fusion_attribution_annotation_template.jsonl \
  --output-json data/benchmark/retrieval_cache/acl_pdf130_gpt54mini_oracle_fusion_attribution_report.json \
  --output-markdown data/benchmark/retrieval_cache/acl_pdf130_gpt54mini_oracle_fusion_attribution_report.md
```

## 8. Validate Dataset Description Alignment

Provide your own input JSONL where each line has at minimum:
`paper_id`, `dataset_name`, `author_acus` (list of strings), and optionally
`author_text`, `availability_url`, `domain`, `role`, `source_dataset`,
`main_tasks`, `languages`.

```bash
python3 scripts/validate_dataset_description.py \
  --input-jsonl data/benchmark/my_datasets.jsonl \
  --only-hf-or-github \
  --synthetic-basis actual \
  --model gemini/gemini-2.5-flash \
  --output-dir output/description_alignment
```

Alternatively, load directly from an ACL prior-support benchmark JSONL:

```bash
python3 scripts/validate_dataset_description.py \
  --source acl \
  --acl-jsonl data/benchmark/processed/acl_prior_support_benchmark_candidates_random257.jsonl \
  --only-hf-or-github \
  --model gemini/gemini-2.5-flash \
  --output-dir output/description_alignment
```

## 9. Human Evidence Check

Sample:

```bash
python3 scripts/sample_attribution_human_eval.py \
  --input-jsonl data/benchmark/retrieval_cache/acl_pdf130_gpt54mini_oracle_fusion_attribution_annotation_template.jsonl \
  --condition oracle \
  --n 100 \
  --seed 2026 \
  --output-jsonl data/benchmark/retrieval_cache/human_eval_sample100.jsonl
```

Annotators fill:

- `gold_support_status`
- `selected_evidence_relevant`
- `rationale_grounded`

Then run:

```bash
python3 scripts/evaluate_completed_benchmark_rows.py \
  --acl-benchmark-jsonl data/benchmark/acl_prior_support_benchmark_completed_from_pdf130.jsonl \
  --prior-extractions-jsonl data/benchmark/acl_prior_support_prior_acu_extractions_pdf130.jsonl \
  --top-k 10 \
  --methods fusion \
  --retrieval-only \
  --run-attribution \
  --attribution-method llm \
  --attribution-conditions oracle \
  --model gpt-5.4-mini \
  --attribution-human-eval-jsonl data/benchmark/retrieval_cache/human_eval_sample100_labeled.jsonl \
  --output-json data/benchmark/retrieval_cache/human_eval_report.json \
  --output-markdown data/benchmark/retrieval_cache/human_eval_report.md
```
