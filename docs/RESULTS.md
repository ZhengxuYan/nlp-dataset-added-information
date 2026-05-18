# Result Summary

## Corpus and Benchmark

- ACL 2023-2025 all-scope catalog: 32,397 papers.
- Abstract-level dataset-introducing classifier positives: 10,085 papers.
- Human census validation accuracy: 0.983-0.993 against two annotators.
- Prior-support validation benchmark: 100 complete query dataset rows.
- Processed prior corpus for validation: 128 prior papers.
- Linked prior-support ACUs: 619.

## Retrieval

| Method | MRR | R@1 | R@3 | R@5 | R@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.438 | 0.330 | 0.500 | 0.610 | 0.700 |
| MiniLM dense | 0.496 | 0.360 | 0.580 | 0.680 | 0.810 |
| Dense + BM25 fusion | 0.560 | 0.430 | 0.660 | 0.750 | 0.820 |
| GPT-5.4 listwise rerank | 0.792 | 0.720 | 0.870 | 0.890 | 0.920 |

## Added-Information Attribution

GPT-5.4-mini claim-level attribution:

| Condition | Score | Supported | Partially supported | Unsupported |
| --- | ---: | ---: | ---: | ---: |
| Oracle prior ACUs | 0.948 | 0.005 | 0.053 | 0.922 |
| Fusion top-k prior ACUs | 0.942 | 0.005 | 0.083 | 0.899 |

The close oracle/fusion scores indicate that the added-information profile is
stable under retrieval rather than relying only on oracle prior-support papers.

## Description Alignment Validation

To check that author-written dataset descriptions are consistent with what can be independently inferred from the hosted dataset, we generated synthetic descriptions and compared them to the author ACUs on 79 ACL datasets.

| Metric | Mean | Median |
| --- | ---: | ---: |
| Full-description cosine | 0.741 | 0.774 |
| Per-ACU max similarity to synthetic | 0.557 | 0.575 |
| Author ACUs with sim ≥ 0.55 (high alignment) | 0.533 | 0.522 |
| Author ACUs with sim < 0.35 (low alignment) | 0.133 | 0.059 |
| Synthetic claims supported in author text | 0.582 | 0.625 |

The high full-description cosine and the majority of author ACUs
exceeding the high-alignment threshold indicate that paper descriptions
are largely consistent with evidence available on the hosted dataset page.
The low fraction of author ACUs falling below the low-alignment threshold suggests that authors rarely make claims that are absent from the dataset's own documentation (HF card, README, sample rows).

## Human Evidence Check

100 ACU-level oracle attribution decisions were independently checked by two
annotators.

| Annotator | Label accuracy | Macro-F1 | Evidence precision | Grounded rationale |
| --- | ---: | ---: | ---: | ---: |
| Jason | 0.890 | 0.537 | 0.970 | 0.990 |
| Jiaxin | 0.910 | 0.486 | 0.950 | 0.950 |

Inter-annotator agreement:

- Support label: 0.90
- Selected evidence relevance: 0.94
- Rationale groundedness: 0.94

Macro-F1 is lower because the support labels are highly imbalanced: most query
ACUs are unsupported relative to prior-support ACUs.
