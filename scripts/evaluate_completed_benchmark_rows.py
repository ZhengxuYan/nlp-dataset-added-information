#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if "--allow-model-download" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from scv.benchmark_models import BenchmarkDraftRecord
from scv.benchmark_store import (
    load_benchmark_drafts,
    load_previous_work_candidates,
    load_processed_bank,
)


try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None  # type: ignore

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

SentenceTransformer = None  # type: ignore
torch = None  # type: ignore
F = None  # type: ignore
AutoModel = None  # type: ignore
AutoModelForCausalLM = None  # type: ignore
AutoTokenizer = None  # type: ignore
OpenAI = None  # type: ignore
genai = None  # type: ignore
genai_types = None  # type: ignore

try:
    from bespokelabs import curator
except ImportError:
    curator = None  # type: ignore


DEFAULT_DRAFTS = "data/benchmark/benchmark_drafts.jsonl"
DEFAULT_PROCESSED_BANK = "data/benchmark/processed_bank.jsonl"
DEFAULT_PREVIOUS_WORK = "data/benchmark/previous_work_candidates.jsonl"
DEFAULT_RETRIEVAL_CACHE = "data/benchmark/retrieval_cache"


ORDINAL_LABELS = ["repackaging", "incremental", "substantial"]
ORDINAL_TO_INT = {label: idx for idx, label in enumerate(ORDINAL_LABELS)}


@dataclass
class CandidateRecord:
    candidate_id: str
    name: str
    acus: List[str]
    summary_text: str
    domain: str = ""
    role: str = ""
    source_dataset: str = ""
    is_cited: bool = False


def tokenize(text: str) -> List[str]:
    import re
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def safe_mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def reciprocal_rank(rank: Optional[int]) -> float:
    if not rank or rank <= 0:
        return 0.0
    return 1.0 / rank


def ordinal_from_score(score: float) -> str:
    if score < 0.2:
        return "repackaging"
    if score < 0.55:
        return "incremental"
    return "substantial"


def evaluate_retrieval_run(ranked_candidate_ids: Sequence[str], gold_support_ids: Sequence[str]) -> Dict[str, float]:
    gold = list(dict.fromkeys(gold_support_ids))
    ranked = list(ranked_candidate_ids)
    if not gold:
        return {"mrr": 0.0, "recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0}
    first_hit_rank = None
    for rank, candidate_id in enumerate(ranked, start=1):
        if candidate_id in gold:
            first_hit_rank = rank
            break
    return {
        "mrr": reciprocal_rank(first_hit_rank),
        "recall@1": 1.0 if any(candidate_id in gold for candidate_id in ranked[:1]) else 0.0,
        "recall@3": 1.0 if any(candidate_id in gold for candidate_id in ranked[:3]) else 0.0,
        "recall@5": 1.0 if any(candidate_id in gold for candidate_id in ranked[:5]) else 0.0,
    }


def summarize_metric_runs(metric_rows: Iterable[Dict[str, float]]) -> Dict[str, float]:
    rows = list(metric_rows)
    if not rows:
        return {}
    keys = sorted(rows[0].keys())
    return {key: safe_mean([row.get(key, 0.0) for row in rows]) for key in keys}


def average_ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    import math
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_ranks = average_ranks(left)
    right_ranks = average_ranks(right)
    left_mean = safe_mean(left_ranks)
    right_mean = safe_mean(right_ranks)
    num = sum((l - left_mean) * (r - right_mean) for l, r in zip(left_ranks, right_ranks))
    den_left = math.sqrt(sum((l - left_mean) ** 2 for l in left_ranks))
    den_right = math.sqrt(sum((r - right_mean) ** 2 for r in right_ranks))
    denom = den_left * den_right
    return float(num / denom) if denom else 0.0


class AddedInformationLabelOutput(BaseModel):
    label: Literal["repackaging", "incremental", "substantial"] = Field(
        description="Ordinal added-information label."
    )
    score: float = Field(
        description="Continuous score from 0.0 fully supported/repackaging to 1.0 substantial added information."
    )
    rationale: str = Field(description="Brief rationale grounded in the supplied ACUs.")


SupportStatus = Literal["supported", "partially_supported", "unsupported", "contradicted", "not_comparable"]
DeltaType = Literal[
    "task/domain",
    "data/source",
    "annotation/protocol",
    "scale/coverage",
    "evaluation/use",
    "availability/quality",
    "other",
]
Importance = Literal["low", "medium", "high"]

SUPPORT_DELTA_VALUES = {
    "supported": 0.0,
    "partially_supported": 0.5,
    "unsupported": 1.0,
}
EXCLUDED_SUPPORT_STATUSES = {"contradicted", "not_comparable"}
IMPORTANCE_WEIGHTS = {
    "low": 0.5,
    "medium": 1.0,
    "high": 1.5,
}


class ClaimAttributionOutput(BaseModel):
    query_acu_id: str = Field(description="ID of the query ACU, for example q0.")
    query_acu: str = Field(description="The exact query ACU being evaluated.")
    support_status: SupportStatus = Field(description="How well prior ACUs support this query ACU.")
    best_prior_acu_ids: List[str] = Field(
        default_factory=list,
        description="IDs of the most relevant prior ACUs, for example p0 and p3.",
    )
    delta_type: DeltaType = Field(description="Primary type of unsupported or partially supported delta.")
    importance: Importance = Field(description="Importance of this ACU to the dataset contribution.")
    rationale: str = Field(description="Grounded rationale comparing the query ACU to selected prior ACUs.")


class AddedInformationAttributionOutput(BaseModel):
    attributions: List[ClaimAttributionOutput] = Field(
        description="One attribution decision for each query ACU."
    )


ATTRIBUTION_PROMPT = """You are an expert NLP researcher auditing dataset added information.

Your role is evidence attribution, not novelty labeling. For each query ACU, decide whether the prior-support ACUs already support the claim.

Support statuses:
- supported: the query ACU is directly supported by one or more prior ACUs.
- partially_supported: the prior ACUs support part of the claim, but the query ACU adds a meaningful detail, extension, or change.
- unsupported: the query ACU is not supported by the prior ACUs.
- contradicted: the prior ACUs directly conflict with the query ACU.
- not_comparable: the query ACU cannot be compared to the supplied prior ACUs.

Delta types:
- task/domain
- data/source
- annotation/protocol
- scale/coverage
- evaluation/use
- availability/quality
- other

Importance:
- low: incidental metadata or minor implementation detail.
- medium: useful dataset detail.
- high: central contribution claim.

Rules:
- Return exactly one attribution for each query ACU ID.
- Use only prior ACU IDs from the supplied prior list.
- If no prior ACU supports the query ACU, use unsupported and leave best_prior_acu_ids empty.
- The rationale must explicitly mention the query claim and, when applicable, the selected prior ACU content.
- Do not output an overall novelty label.

Query dataset: {query_dataset_name}

Query ACUs:
{query_acus}

Prior-support ACUs:
{prior_acus}

Return structured output only.
"""


ADDED_INFORMATION_PROMPT = """You are evaluating how much added information a query dataset contributes relative to prior-support ACUs.

Labels:
- repackaging: mostly reformats, filters, or lightly repackages the prior support.
- incremental: adds a modest but real extension, annotation layer, scale/domain/language/task variation, or combination.
- substantial: introduces a clearly new construction, capability, task setting, modality, annotation structure, or large new resource.

Query dataset: {query_dataset_name}

Query ACUs:
{query_acus}

Prior-support ACUs:
{prior_acus}

Return structured output only.
"""


if curator is not None:
    class AddedInformationLabeler(curator.LLM):
        response_format = AddedInformationLabelOutput

        def prompt(self, input: dict) -> str:
            return ADDED_INFORMATION_PROMPT.format(
                query_dataset_name=input["query_dataset_name"],
                query_acus="\n".join(f"- {acu}" for acu in input.get("query_acus", [])) or "- None",
                prior_acus="\n".join(f"- {acu}" for acu in input.get("prior_acus", [])) or "- None",
            )


    class AddedInformationAttributor(curator.LLM):
        response_format = AddedInformationAttributionOutput

        def prompt(self, input: dict) -> str:
            return ATTRIBUTION_PROMPT.format(
                query_dataset_name=input["query_dataset_name"],
                query_acus="\n".join(
                    f"- {acu['id']}: {acu['text']}"
                    for acu in input.get("query_acus_with_ids", [])
                ) or "- None",
                prior_acus="\n".join(
                    f"- {acu['id']}: {acu['text']}"
                    for acu in input.get("prior_acus_with_ids", [])
                ) or "- None",
            )
else:
    AddedInformationLabeler = None  # type: ignore
    AddedInformationAttributor = None  # type: ignore


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def unique(items: Iterable[str]) -> List[str]:
    seen = set()
    output = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            output.append(item)
    return output


def stable_hash(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()[:24]


class JsonCache:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def path(self, namespace: str, key_payload) -> Path:
        path = self.base_dir / namespace
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{stable_hash(key_payload)}.json"

    def get(self, namespace: str, key_payload):
        path = self.path(namespace, key_payload)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, namespace: str, key_payload, value):
        path = self.path(namespace, key_payload)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return value


def complete_drafts(drafts_path: str) -> List[BenchmarkDraftRecord]:
    return [
        draft for draft in load_benchmark_drafts(Path(drafts_path))
        if draft.draft_status == "complete"
        and draft.gold_prior_paper_ids
    ]


def read_jsonl_dicts(path: str | Path) -> List[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def acu_text(acu) -> str:
    if isinstance(acu, dict):
        return str(acu.get("text") or "")
    return str(acu or "")


def dataset_record_name(dataset: dict) -> str:
    identity = dataset.get("dataset_identity") or {}
    return str(dataset.get("name") or identity.get("canonical_name") or dataset.get("dataset_id") or "")


def complete_acl_drafts(path: str) -> List[BenchmarkDraftRecord]:
    drafts: List[BenchmarkDraftRecord] = []
    for row in read_jsonl_dicts(path):
        if row.get("annotation_status") != "complete":
            continue
        query_acus = [acu_text(acu) for acu in row.get("query_acus") or [] if acu_text(acu)]
        prior_acus = [acu_text(acu) for acu in row.get("gold_prior_support_acus") or [] if acu_text(acu)]
        gold_ids = [str(pid) for pid in row.get("gold_prior_paper_ids") or [] if pid]
        if not query_acus or not prior_acus or not gold_ids:
            continue
        drafts.append(BenchmarkDraftRecord(
            query_paper_id=str(row.get("benchmark_id") or row.get("query_dataset_id") or row.get("query_paper_id")),
            query_dataset_name=str(row.get("query_dataset_name") or ""),
            query_acus=query_acus,
            gold_prior_paper_ids=gold_ids,
            gold_prior_dataset_names=[
                str(ref.get("candidate_dataset_name") or "")
                for ref in row.get("gold_prior_support_refs") or []
                if ref.get("candidate_dataset_name")
            ],
            gold_prior_support_acus=prior_acus,
            draft_status="complete",
            annotation_notes="ACL citation-grounded benchmark row.",
        ))
    return drafts


def processed_payloads(processed_bank_path: str) -> Dict[str, dict]:
    payloads: Dict[str, dict] = {}
    for row in load_processed_bank(Path(processed_bank_path)):
        if row.processing_status != "processed":
            continue
        path = Path(row.processed_json_path)
        if not path.exists():
            continue
        try:
            payloads[row.paper_id] = load_json(path)
        except Exception:
            continue
    return payloads


def fulltext_extraction_payloads(path: str) -> Dict[str, dict]:
    payloads: Dict[str, dict] = {}
    for row in read_jsonl_dicts(path):
        paper_id = str(row.get("paper_id") or "")
        if paper_id:
            payloads[paper_id] = row
    return payloads


def processed_to_candidate(paper_id: str, payload: dict, *, is_cited: bool = False) -> CandidateRecord:
    dataset_names: List[str] = []
    acus: List[str] = []
    summary_parts: List[str] = []
    domains: List[str] = []
    roles: List[str] = []
    sources: List[str] = []

    for dataset in payload.get("datasets") or []:
        name = dataset_record_name(dataset)
        if name:
            dataset_names.append(name)
        acus.extend([acu_text(acu) for acu in dataset.get("acus") or [] if acu_text(acu)])
        for key in ("usage_description", "added_information_summary", "novelty_summary"):
            if dataset.get(key):
                summary_parts.append(str(dataset[key]))
        if dataset.get("domain"):
            domains.append(str(dataset["domain"]))
        if dataset.get("role"):
            roles.append(str(dataset["role"]))
        if dataset.get("source_dataset"):
            sources.append(str(dataset["source_dataset"]))

    title = payload.get("title") or paper_id
    summary_text = " ".join([
        title,
        payload.get("contribution_summary") or payload.get("paper_contribution_summary") or "",
        " ".join(dataset_names),
        " ".join(acus),
        " ".join(summary_parts),
    ])
    return CandidateRecord(
        candidate_id=paper_id,
        name="; ".join(dataset_names) or title,
        acus=unique(acus),
        summary_text=summary_text,
        domain=domains[0] if domains else "",
        role=roles[0] if roles else "",
        source_dataset=sources[0] if sources else "",
        is_cited=is_cited,
    )


def query_text_for_draft(draft: BenchmarkDraftRecord) -> str:
    return " ".join([draft.query_dataset_name, *draft.query_acus])


def candidate_brief(candidate: CandidateRecord, max_chars: int = 1400) -> str:
    text = f"Paper ID: {candidate.candidate_id}\nDataset/Paper: {candidate.name}\nSummary: {candidate.summary_text}"
    return text[:max_chars]


def collect_acus_for_papers(paper_ids: Sequence[str], payloads: Dict[str, dict], max_acus: int = 40) -> List[str]:
    acus: List[str] = []
    for paper_id in paper_ids:
        payload = payloads.get(paper_id) or {}
        for dataset in payload.get("datasets") or []:
            acus.extend([acu_text(acu) for acu in dataset.get("acus") or [] if acu_text(acu)])
    return unique(acus)[:max_acus]


def candidate_papers_by_query(previous_work_path: str) -> Dict[str, set]:
    by_query: Dict[str, set] = defaultdict(set)
    for candidate in load_previous_work_candidates(Path(previous_work_path)):
        if candidate.resolved_paper_id:
            by_query[candidate.query_paper_id].add(candidate.resolved_paper_id)
    return by_query


def lexical_rank(
    query_name: str,
    query_acus: Sequence[str],
    candidates: Sequence[CandidateRecord],
    top_k: int,
) -> List[str]:
    if BM25Okapi is None:
        return []
    corpus_tokens = [tokenize(candidate.summary_text) for candidate in candidates]
    bm25 = BM25Okapi(corpus_tokens)
    query_text = " ".join([query_name, *query_acus])
    scores = bm25.get_scores(tokenize(query_text))
    return [
        candidate.candidate_id
        for candidate, _ in sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)[:top_k]
    ]


class SimpleDenseIndex:
    _model = None

    def __init__(self, candidates: Sequence[CandidateRecord], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if np is None:
            raise RuntimeError("sentence-transformers or numpy is unavailable.")
        self.candidates = list(candidates)
        self.model = self._get_model(model_name)
        self.doc_texts = [candidate.summary_text for candidate in self.candidates]
        self.doc_embeddings = self.model.encode(
            self.doc_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.tokenized_corpus = [tokenize(candidate.summary_text) for candidate in self.candidates]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if BM25Okapi is not None else None

    @classmethod
    def _get_model(cls, model_name: str):
        if cls._model is None:
            sentence_transformer = ensure_sentence_transformer()
            local = os.environ.get("BENCHMARK_DENSE_MODEL_PATH") or find_local_minilm_snapshot()
            cls._model = sentence_transformer(local or model_name)
        return cls._model

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        min_v = float(scores.min())
        max_v = float(scores.max())
        if max_v - min_v < 1e-8:
            return np.ones_like(scores, dtype=float)
        return (scores - min_v) / (max_v - min_v)

    def rank(self, query_name: str, query_acus: Sequence[str], top_k: int, method: str) -> List[str]:
        query_text = " ".join([query_name, *query_acus])
        query_embedding = self.model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        dense_scores = self.doc_embeddings @ query_embedding
        if method == "dense":
            final_scores = dense_scores
        elif method == "fusion":
            lexical_scores = np.zeros(len(self.candidates), dtype=float)
            if self.bm25 is not None:
                lexical_scores = np.asarray(self.bm25.get_scores(tokenize(query_text)), dtype=float)
            final_scores = (0.6 * self._normalize(dense_scores)) + (0.4 * self._normalize(lexical_scores))
        else:
            raise ValueError(f"SimpleDenseIndex does not support method {method}")
        ranked_indices = np.argsort(-final_scores)[:top_k]
        return [self.candidates[index].candidate_id for index in ranked_indices]


class CorpusDenseIndex:
    _model = None

    def __init__(self, candidates: Sequence[CandidateRecord]):
        if np is None:
            raise RuntimeError("sentence-transformers or numpy is unavailable.")
        self.candidates = list(candidates)
        self.model = self._get_model()
        self.doc_texts = [candidate.summary_text for candidate in self.candidates]
        self.doc_embeddings = self.model.encode(
            self.doc_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.tokenized_corpus = [tokenize(candidate.summary_text) for candidate in self.candidates]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if BM25Okapi is not None else None

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            sentence_transformer = ensure_sentence_transformer()
            local = os.environ.get("BENCHMARK_DENSE_MODEL_PATH") or find_local_minilm_snapshot()
            cls._model = sentence_transformer(local or "sentence-transformers/all-MiniLM-L6-v2")
        return cls._model

    @staticmethod
    def _normalize(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        min_v = float(scores.min())
        max_v = float(scores.max())
        if max_v - min_v < 1e-8:
            return np.ones_like(scores, dtype=float)
        return (scores - min_v) / (max_v - min_v)

    def rank(self, draft: BenchmarkDraftRecord, top_k: int, method: str) -> List[str]:
        query_text = query_text_for_draft(draft)
        query_embedding = self.model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        dense_scores = self.doc_embeddings @ query_embedding
        if method == "dense":
            final_scores = dense_scores
        elif method == "fusion":
            lexical_scores = np.zeros(len(self.candidates), dtype=float)
            if self.bm25 is not None:
                lexical_scores = np.asarray(self.bm25.get_scores(tokenize(query_text)), dtype=float)
            final_scores = (0.6 * self._normalize(dense_scores)) + (0.4 * self._normalize(lexical_scores))
        else:
            raise ValueError(f"CorpusDenseIndex does not support method {method}")
        ranked_indices = np.argsort(-final_scores)
        ranked = [self.candidates[index].candidate_id for index in ranked_indices if self.candidates[index].candidate_id != draft.query_paper_id]
        return ranked[:top_k]


def find_local_minilm_snapshot() -> Optional[str]:
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots"
    if not cache_dir.exists():
        return None
    for snapshot in cache_dir.iterdir():
        if (snapshot / "modules.json").exists() and (snapshot / "config.json").exists():
            return str(snapshot)
    return None


def has_local_hf_model(repo_id: str) -> bool:
    cache_name = "models--" + repo_id.replace("/", "--")
    snapshots = Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "snapshots"
    return snapshots.exists() and any(snapshots.iterdir())


def ensure_sentence_transformer():
    global SentenceTransformer
    if SentenceTransformer is None:
        try:
            from sentence_transformers import SentenceTransformer as _SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("sentence-transformers is required for dense retrieval methods.") from exc
        SentenceTransformer = _SentenceTransformer
    return SentenceTransformer


def ensure_torch_transformers(*, causal: bool = False):
    global torch, F, AutoModel, AutoModelForCausalLM, AutoTokenizer
    if torch is None or F is None:
        try:
            import torch as _torch
            import torch.nn.functional as _F
        except ImportError as exc:
            raise RuntimeError("torch is required for Qwen methods.") from exc
        torch = _torch
        F = _F
    if AutoTokenizer is None or AutoModel is None or (causal and AutoModelForCausalLM is None):
        try:
            from transformers import AutoModel as _AutoModel
            from transformers import AutoModelForCausalLM as _AutoModelForCausalLM
            from transformers import AutoTokenizer as _AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("transformers is required for Qwen methods.") from exc
        AutoModel = _AutoModel
        AutoModelForCausalLM = _AutoModelForCausalLM
        AutoTokenizer = _AutoTokenizer
    return torch, F, AutoTokenizer, AutoModel, AutoModelForCausalLM


def ensure_openai_client():
    global OpenAI
    if OpenAI is None:
        try:
            from openai import OpenAI as _OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is required for GPT retrieval methods.") from exc
        OpenAI = _OpenAI
    return OpenAI()


def ensure_google_genai():
    global genai, genai_types
    if genai is None:
        try:
            from google import genai as _genai
            from google.genai import types as _genai_types
        except ImportError as exc:
            raise RuntimeError("google-genai is required for Gemini embeddings.") from exc
        genai = _genai
        genai_types = _genai_types
    return genai, genai_types


@dataclass
class RetrievalContext:
    drafts: Sequence[BenchmarkDraftRecord]
    payloads: Dict[str, dict]
    cited_by_query: Dict[str, set]
    cache: JsonCache
    top_k: int
    allow_model_download: bool
    allow_fallback_methods: bool
    rerank_depth: int
    gpt_model: str

    @property
    def corpus_ids(self) -> List[str]:
        return list(self.payloads.keys())

    @property
    def corpus_candidates(self) -> List[CandidateRecord]:
        return [processed_to_candidate(paper_id, payload) for paper_id, payload in self.payloads.items()]


class RetrieverMethod:
    method_type = "unknown"
    cost = "unknown"

    def __init__(self, ctx: RetrievalContext):
        self.ctx = ctx

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        raise NotImplementedError

    def _candidates_for_query(self, draft: BenchmarkDraftRecord) -> List[CandidateRecord]:
        return [
            processed_to_candidate(
                paper_id,
                payload,
                is_cited=paper_id in self.ctx.cited_by_query.get(draft.query_paper_id, set()),
            )
            for paper_id, payload in self.ctx.payloads.items()
            if paper_id != draft.query_paper_id
        ]


class BM25Retriever(RetrieverMethod):
    method_type = "lexical"
    cost = "local"

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        return lexical_rank(draft.query_dataset_name, draft.query_acus, self._candidates_for_query(draft), top_k)


class MiniLMDenseRetriever(RetrieverMethod):
    method_type = "dense"
    cost = "local"

    def __init__(self, ctx: RetrievalContext):
        super().__init__(ctx)
        self.index = CorpusDenseIndex(ctx.corpus_candidates)

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        return self.index.rank(draft, top_k, "dense")


class MiniLMFusionRetriever(RetrieverMethod):
    method_type = "hybrid"
    cost = "local"

    def __init__(self, ctx: RetrievalContext):
        super().__init__(ctx)
        self.index = CorpusDenseIndex(ctx.corpus_candidates)

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        return self.index.rank(draft, top_k, "fusion")


class HybridExactRetriever(RetrieverMethod):
    method_type = "exact_existing"
    cost = "local_model"

    def __init__(self, ctx: RetrievalContext, method: str):
        super().__init__(ctx)
        self.method = method
        splade_required = method in {"splade", "rank_fusion", "hybrid_rerank"}
        colbert_required = method in {"colbert", "rank_fusion", "hybrid_rerank"}
        if splade_required and not ctx.allow_fallback_methods and not ctx.allow_model_download:
            if not has_local_hf_model("naver/splade-cocondenser-ensembledistil"):
                raise RuntimeError(
                    "Exact SPLADE-dependent method requested, but naver/splade-cocondenser-ensembledistil "
                    "is not available in the local HuggingFace cache. Re-run with --allow-model-download "
                    "to download it, or use --allow-fallback-methods to explicitly permit approximations."
                )
        if colbert_required and not ctx.allow_fallback_methods:
            raise RuntimeError(
                "Strict ColBERT-dependent method requested, but this repo only has a MiniLM token-MaxSim "
                "ColBERT-style approximation, not an exact ColBERT/LateOn implementation. Use the `lateon` "
                "method after installing PyLate for an exact late-interaction baseline, or pass "
                "--allow-fallback-methods to explicitly run the legacy approximation."
            )
        from scv.benchmarking import HybridSupportRetriever as _HybridSupportRetriever
        _HybridSupportRetriever.STRICT_EXACT_METHODS = not ctx.allow_fallback_methods
        self.retriever_cls = _HybridSupportRetriever

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        retriever = self.retriever_cls(self._candidates_for_query(draft))
        return [
            candidate_id
            for candidate_id, _, _ in retriever.rank(
                draft.query_dataset_name,
                draft.query_acus,
                top_k=top_k,
                method=self.method,
            )
        ]


def _last_token_pool(last_hidden_states, attention_mask):
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def _load_transformer_embedding_model(model_name: str):
    ensure_torch_transformers(causal=False)
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModel.from_pretrained(model_name)
    if torch.backends.mps.is_available():
        model = model.to("mps")
    model.eval()
    return tokenizer, model


class TransformerEmbeddingRetriever(RetrieverMethod):
    method_type = "dense"
    cost = "local_model"
    _model_cache: Dict[str, Tuple[object, object]] = {}

    def __init__(self, ctx: RetrievalContext, model_name: str, instruction: str):
        super().__init__(ctx)
        self.model_name = model_name
        self.instruction = instruction
        self.namespace = f"embeddings_{model_name.replace('/', '_')}"
        if not ctx.allow_model_download and not has_local_hf_model(model_name):
            raise RuntimeError(
                f"{model_name} is not available in the local HuggingFace cache. "
                "Re-run with --allow-model-download to download it."
            )

    def _embed(self, texts: Sequence[str], *, is_query: bool) -> List[List[float]]:
        input_texts = [
            f"Instruct: {self.instruction}\nQuery: {text}" if is_query and self.instruction else text
            for text in texts
        ]
        key = {"model": self.model_name, "texts": input_texts}
        cached = self.ctx.cache.get(self.namespace, key)
        if cached is not None:
            return cached
        if self.model_name not in self._model_cache:
            self._model_cache[self.model_name] = _load_transformer_embedding_model(self.model_name)
        tokenizer, model = self._model_cache[self.model_name]
        all_embeddings: List[List[float]] = []
        batch_size = int(os.environ.get("QWEN_EMBED_BATCH_SIZE", "2"))
        max_length = int(os.environ.get("QWEN_EMBED_MAX_LENGTH", "2048"))
        device = next(model.parameters()).device
        for start in range(0, len(input_texts), batch_size):
            batch = input_texts[start:start + batch_size]
            batch_dict = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            batch_dict = {key: value.to(device) for key, value in batch_dict.items()}
            with torch.no_grad():
                outputs = model(**batch_dict)
                embeddings = _last_token_pool(outputs.last_hidden_state, batch_dict["attention_mask"])
                embeddings = F.normalize(embeddings, p=2, dim=1)
            all_embeddings.extend(embeddings.cpu().numpy().tolist())
        return self.ctx.cache.set(self.namespace, key, all_embeddings)

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        candidates = self._candidates_for_query(draft)
        doc_embeddings = np.asarray(self._embed([candidate.summary_text for candidate in candidates], is_query=False), dtype=float)
        query_embedding = np.asarray(self._embed([query_text_for_draft(draft)], is_query=True)[0], dtype=float)
        scores = doc_embeddings @ query_embedding
        ranked_indices = np.argsort(-scores)[:top_k]
        return [candidates[index].candidate_id for index in ranked_indices]


class GeminiEmbeddingRetriever(RetrieverMethod):
    method_type = "dense_api"
    cost = "api"

    def __init__(self, ctx: RetrievalContext, model_name: str = "gemini-embedding-001"):
        super().__init__(ctx)
        self.model_name = model_name
        self.namespace = f"gemini_embeddings_{model_name}"
        google_genai, _ = ensure_google_genai()
        self.client = google_genai.Client()

    def _embed_one(self, text: str, task_type: str) -> List[float]:
        key = {"model": self.model_name, "task_type": task_type, "text": text}
        cached = self.ctx.cache.get(self.namespace, key)
        if cached is not None:
            return cached
        kwargs = {"model": self.model_name, "contents": text}
        if genai_types is not None:
            kwargs["config"] = genai_types.EmbedContentConfig(task_type=task_type)
        result = self.client.models.embed_content(**kwargs)
        embedding = result.embeddings[0].values if hasattr(result.embeddings[0], "values") else result.embeddings[0]
        return self.ctx.cache.set(self.namespace, key, list(embedding))

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        candidates = self._candidates_for_query(draft)
        doc_embeddings = np.asarray([self._embed_one(candidate.summary_text, "RETRIEVAL_DOCUMENT") for candidate in candidates], dtype=float)
        query_embedding = np.asarray(self._embed_one(query_text_for_draft(draft), "RETRIEVAL_QUERY"), dtype=float)
        doc_embeddings = doc_embeddings / np.maximum(np.linalg.norm(doc_embeddings, axis=1, keepdims=True), 1e-12)
        query_embedding = query_embedding / max(np.linalg.norm(query_embedding), 1e-12)
        scores = doc_embeddings @ query_embedding
        ranked_indices = np.argsort(-scores)[:top_k]
        return [candidates[index].candidate_id for index in ranked_indices]


class GPTQueryRewriteBM25Retriever(RetrieverMethod):
    method_type = "llm_query_rewrite"
    cost = "api"

    def __init__(self, ctx: RetrievalContext, base: str):
        super().__init__(ctx)
        self.client = ensure_openai_client()
        self.base = base
        self.dense = MiniLMDenseRetriever(ctx) if base == "dense" else None

    def rewrite(self, draft: BenchmarkDraftRecord) -> str:
        key = {"model": self.ctx.gpt_model, "query": query_text_for_draft(draft)}
        cached = self.ctx.cache.get("gpt_query_rewrites", key)
        if cached is not None:
            return cached["query"]
        prompt = (
            "Rewrite this dataset-prior retrieval query into a concise search query. "
            "The goal is to retrieve earlier dataset papers, source datasets, or benchmark papers that support comparison. "
            "Return only the rewritten query.\n\n"
            f"Dataset: {draft.query_dataset_name}\n"
            f"ACUs:\n" + "\n".join(f"- {acu}" for acu in draft.query_acus)
        )
        response = self.client.responses.create(model=self.ctx.gpt_model, input=prompt)
        rewritten = response.output_text.strip()
        return self.ctx.cache.set("gpt_query_rewrites", key, {"query": rewritten})["query"]

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        rewritten = self.rewrite(draft)
        if self.base == "bm25":
            return lexical_rank(rewritten, [], self._candidates_for_query(draft), top_k)
        if self.base == "dense":
            synthetic = BenchmarkDraftRecord(
                query_paper_id=draft.query_paper_id,
                query_dataset_name=rewritten,
                query_acus=[],
                gold_prior_paper_ids=draft.gold_prior_paper_ids,
                gold_added_information_label=draft.gold_added_information_label,
            )
            return self.dense.rank(synthetic, top_k)
        raise ValueError(f"Unknown GPT rewrite base: {self.base}")


class GPTListwiseReranker(RetrieverMethod):
    method_type = "llm_reranker"
    cost = "api"

    def __init__(self, ctx: RetrievalContext, oracle: bool = False):
        super().__init__(ctx)
        self.client = ensure_openai_client()
        self.oracle = oracle
        self.pooler = MiniLMFusionRetriever(ctx)

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        pool = self.pooler.rank(draft, max(top_k, self.ctx.rerank_depth))
        if self.oracle:
            pool = unique(list(draft.gold_prior_paper_ids) + pool)
        candidates_by_id = {candidate.candidate_id: candidate for candidate in self._candidates_for_query(draft)}
        pool = [paper_id for paper_id in pool if paper_id in candidates_by_id][:self.ctx.rerank_depth]
        key = {
            "model": self.ctx.gpt_model,
            "oracle": self.oracle,
            "query": query_text_for_draft(draft),
            "pool": pool,
        }
        cached = self.ctx.cache.get("gpt_listwise_rerank", key)
        if cached is not None:
            return cached["ranking"][:top_k]
        candidate_block = "\n\n".join(candidate_brief(candidates_by_id[paper_id]) for paper_id in pool)
        prompt = (
            "Rank candidate prior-support papers for the query dataset. "
            "A good prior-support paper is an earlier dataset, corpus, benchmark, or source dataset useful for comparing what the query dataset adds. "
            "Return JSON only with this schema: {\"ranking\": [\"paper_id\", ...]}.\n\n"
            f"Query dataset: {draft.query_dataset_name}\n"
            f"Query ACUs:\n" + "\n".join(f"- {acu}" for acu in draft.query_acus) + "\n\n"
            f"Candidates:\n{candidate_block}"
        )
        response = self.client.responses.create(model=self.ctx.gpt_model, input=prompt)
        text = response.output_text.strip()
        try:
            parsed = json.loads(text)
            ranking = [paper_id for paper_id in parsed.get("ranking", []) if paper_id in pool]
        except Exception:
            ranking = []
        ranking = unique(ranking + pool)
        return self.ctx.cache.set("gpt_listwise_rerank", key, {"ranking": ranking})["ranking"][:top_k]


class QwenReranker(RetrieverMethod):
    method_type = "local_reranker"
    cost = "local_model"

    def __init__(self, ctx: RetrievalContext, model_name: str = "Qwen/Qwen3-Reranker-0.6B"):
        super().__init__(ctx)
        self.model_name = model_name
        if not ctx.allow_model_download and not has_local_hf_model(model_name):
            raise RuntimeError(
                f"{model_name} is not available in the local HuggingFace cache. "
                "Re-run with --allow-model-download to download it."
            )
        self.pooler = MiniLMFusionRetriever(ctx)
        ensure_torch_transformers(causal=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()
        self.true_id = self.tokenizer("yes", add_special_tokens=False).input_ids[0]
        self.false_id = self.tokenizer("no", add_special_tokens=False).input_ids[0]

    def _score_pair(self, query: str, document: str) -> float:
        key = {"model": self.model_name, "query": query, "document": document[:3000]}
        cached = self.ctx.cache.get("qwen_reranker_scores", key)
        if cached is not None:
            return float(cached["score"])
        prompt = (
            "Given a query and a document, determine whether the document is a relevant prior-support paper. "
            "Answer yes or no.\n\n"
            f"Query: {query}\n\nDocument: {document[:3000]}\n\nAnswer:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1, [self.true_id, self.false_id]]
            probs = torch.softmax(logits, dim=0)
            score = float(probs[0].cpu())
        return float(self.ctx.cache.set("qwen_reranker_scores", key, {"score": score})["score"])

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        pool = self.pooler.rank(draft, max(top_k, self.ctx.rerank_depth))
        candidates = {candidate.candidate_id: candidate for candidate in self._candidates_for_query(draft)}
        query = query_text_for_draft(draft)
        scored = [(paper_id, self._score_pair(query, candidates[paper_id].summary_text)) for paper_id in pool if paper_id in candidates]
        return [paper_id for paper_id, _ in sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]]


class LateOnRetriever(RetrieverMethod):
    method_type = "late_interaction"
    cost = "local_model"

    def __init__(self, ctx: RetrievalContext):
        super().__init__(ctx)
        try:
            import pylate  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("PyLate is not installed. Install pylate to run exact LateOn late-interaction retrieval.") from exc

    def rank(self, draft: BenchmarkDraftRecord, top_k: int) -> List[str]:
        raise RuntimeError("LateOn exact retrieval is not wired yet; PyLate is required and unavailable in this environment.")


def build_retriever(method: str, ctx: RetrievalContext) -> RetrieverMethod:
    aliases = {
        "bm25": "lexical",
        "minilm_dense": "dense",
        "minilm_fusion": "fusion",
        "gpt_5_4_query_rewrite_bm25": "gpt_query_rewrite_bm25",
        "gpt_5_4_query_rewrite_dense": "gpt_query_rewrite_dense",
        "gpt_5_4_listwise_rerank": "gpt_listwise_rerank",
        "gpt_5_4_oracle_tournament": "gpt_oracle_tournament",
    }
    method = aliases.get(method, method)
    if method == "lexical":
        return BM25Retriever(ctx)
    if method == "dense":
        return MiniLMDenseRetriever(ctx)
    if method == "fusion":
        return MiniLMFusionRetriever(ctx)
    if method in {"splade", "colbert", "rank_fusion", "hybrid_rerank"}:
        return HybridExactRetriever(ctx, method)
    if method == "qwen3_embedding_0_6b":
        return TransformerEmbeddingRetriever(ctx, "Qwen/Qwen3-Embedding-0.6B", "Given a dataset paper description, retrieve prior dataset, corpus, benchmark, or source dataset papers that support comparison.")
    if method == "qwen3_embedding_4b":
        return TransformerEmbeddingRetriever(ctx, "Qwen/Qwen3-Embedding-4B", "Given a dataset paper description, retrieve prior dataset, corpus, benchmark, or source dataset papers that support comparison.")
    if method == "qwen3_reranker_0_6b":
        return QwenReranker(ctx, "Qwen/Qwen3-Reranker-0.6B")
    if method == "gemini_embedding_001":
        return GeminiEmbeddingRetriever(ctx)
    if method == "gpt_query_rewrite_bm25":
        return GPTQueryRewriteBM25Retriever(ctx, "bm25")
    if method == "gpt_query_rewrite_dense":
        return GPTQueryRewriteBM25Retriever(ctx, "dense")
    if method == "gpt_listwise_rerank":
        return GPTListwiseReranker(ctx, oracle=False)
    if method == "gpt_oracle_tournament":
        return GPTListwiseReranker(ctx, oracle=True)
    if method == "lateon":
        return LateOnRetriever(ctx)
    raise ValueError(f"Unknown retrieval method: {method}")


def hybrid_debug_counters() -> Dict[str, int]:
    try:
        from scv.benchmarking import HybridSupportRetriever as _HybridSupportRetriever
    except Exception:
        return {}
    return _HybridSupportRetriever.get_debug_counters()


def format_markdown_report(report: dict) -> str:
    retrieval = report.get("retrieval") or {}
    lines = [
        "# Completed Benchmark Retrieval Evaluation",
        "",
        f"- Complete rows: {report.get('row_counts', {}).get('complete', 0)}",
        f"- Processed corpus papers: {report.get('row_counts', {}).get('processed_corpus', 0)}",
        "",
        "| Method | MRR | R@1 | R@3 | R@5 | R@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, metrics in retrieval.items():
        lines.append(
            "| {method} | {mrr:.3f} | {r1:.3f} | {r3:.3f} | {r5:.3f} | {r10:.3f} |".format(
                method=method,
                mrr=metrics.get("mrr", 0.0),
                r1=metrics.get("recall@1", 0.0),
                r3=metrics.get("recall@3", 0.0),
                r5=metrics.get("recall@5", 0.0),
                r10=metrics.get("recall@10", 0.0),
            )
        )
    skipped = report.get("skipped") or {}
    if skipped:
        lines.extend(["", "## Skipped / Failed Methods"])
        for key, values in skipped.items():
            lines.append(f"- `{key}`: {len(values)} issue(s). First: {values[0] if values else ''}")
    attribution = report.get("added_information_attribution") or {}
    if attribution:
        lines.extend([
            "",
            "## Added-Information Attribution",
            "",
            "| Condition | N | Mean Score | Supported | Partial | Unsupported |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for condition, summary in (attribution.get("conditions") or {}).items():
            percentages = summary.get("mean_support_percentages") or {}
            lines.append(
                "| {condition} | {n} | {score:.3f} | {supported:.3f} | {partial:.3f} | {unsupported:.3f} |".format(
                    condition=condition,
                    n=summary.get("n", 0),
                    score=summary.get("mean_added_information_score", 0.0),
                    supported=percentages.get("supported", 0.0),
                    partial=percentages.get("partially_supported", 0.0),
                    unsupported=percentages.get("unsupported", 0.0),
                )
            )
        evidence_eval = attribution.get("evidence_quality")
        if evidence_eval:
            lines.extend([
                "",
                "## Evidence-Quality Evaluation",
                "",
                f"- N: {evidence_eval.get('n', 0)}",
                f"- Evidence-label accuracy: {evidence_eval.get('evidence_label_accuracy', 0.0):.3f}",
                f"- Macro-F1: {evidence_eval.get('macro_f1', 0.0):.3f}",
                f"- Evidence precision: {evidence_eval.get('evidence_precision', 0.0):.3f}",
                f"- Rationale groundedness: {evidence_eval.get('rationale_groundedness_rate', 0.0):.3f}",
            ])
    return "\n".join(lines) + "\n"


def run_retrieval_eval(
    drafts: Sequence[BenchmarkDraftRecord],
    payloads: Dict[str, dict],
    cited_by_query: Dict[str, set],
    methods: Sequence[str],
    top_k: int,
    *,
    cache_dir: str,
    allow_model_download: bool,
    allow_fallback_methods: bool,
    rerank_depth: int,
    gpt_model: str,
) -> tuple[Dict[str, dict], Dict[str, List[dict]], Dict[str, List[str]]]:
    metric_rows: Dict[str, List[Dict[str, float]]] = {method: [] for method in methods}
    misses: Dict[str, List[dict]] = {method: [] for method in methods}
    skipped: Dict[str, List[str]] = defaultdict(list)
    method_objects: Dict[str, RetrieverMethod] = {}
    ctx = RetrievalContext(
        drafts=drafts,
        payloads=payloads,
        cited_by_query=cited_by_query,
        cache=JsonCache(cache_dir),
        top_k=top_k,
        allow_model_download=allow_model_download,
        allow_fallback_methods=allow_fallback_methods,
        rerank_depth=rerank_depth,
        gpt_model=gpt_model,
    )
    for method in methods:
        try:
            method_objects[method] = build_retriever(method, ctx)
        except Exception as exc:
            skipped[f"{method}_init_failed"].append(str(exc))

    for draft in drafts:
        gold = [paper_id for paper_id in draft.gold_prior_paper_ids if paper_id in payloads]
        if not gold:
            skipped["gold_not_processed"].append(draft.query_paper_id)
            continue
        for method in methods:
            if method not in method_objects:
                continue
            try:
                ranked_ids = method_objects[method].rank(draft, top_k)
                metrics = evaluate_retrieval_run(ranked_ids, gold)
                if top_k >= 10:
                    metrics["recall@10"] = 1.0 if any(candidate_id in gold for candidate_id in ranked_ids[:10]) else 0.0
                metric_rows[method].append(metrics)
                if metrics.get("recall@5", 0.0) == 0.0 and len(misses[method]) < 10:
                    misses[method].append({
                        "query_paper_id": draft.query_paper_id,
                        "query_dataset_name": draft.query_dataset_name,
                        "gold_prior_paper_ids": gold,
                        "top_retrieved": ranked_ids[:5],
                    })
            except Exception as exc:
                skipped[f"{method}_failed"].append(f"{draft.query_paper_id}: {exc}")
                continue

    summaries = {
        method: summarize_metric_runs(rows)
        for method, rows in metric_rows.items()
        if rows
    }
    return summaries, misses, skipped


def macro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    f1s = []
    for label in ORDINAL_LABELS:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append((2 * precision * recall / (precision + recall)) if precision + recall else 0.0)
    return safe_mean(f1s)


def added_information_summary(gold: Sequence[str], pred: Sequence[str]) -> dict:
    gold_int = [ORDINAL_TO_INT[label] for label in gold]
    pred_int = [ORDINAL_TO_INT[label] for label in pred]
    confusion = {
        gold_label: {pred_label: 0 for pred_label in ORDINAL_LABELS}
        for gold_label in ORDINAL_LABELS
    }
    for gold_label, pred_label in zip(gold, pred):
        confusion[gold_label][pred_label] += 1
    return {
        "n": len(gold),
        "accuracy": safe_mean([1.0 if g == p else 0.0 for g, p in zip(gold, pred)]),
        "macro_f1": macro_f1(gold, pred),
        "spearman": spearman_correlation(gold_int, pred_int),
        "confusion": confusion,
    }


def heuristic_added_information_label(query_acus: Sequence[str], prior_acus: Sequence[str]) -> str:
    if not query_acus:
        return "repackaging"
    prior_tokens = set(token for acu in prior_acus for token in tokenize(acu))
    if not prior_tokens:
        return "substantial"
    unsupported = []
    for acu in query_acus:
        tokens = set(tokenize(acu))
        overlap = len(tokens & prior_tokens) / max(len(tokens), 1)
        unsupported.append(1.0 - overlap)
    return ordinal_from_score(safe_mean(unsupported))


def parse_curator_row(row) -> AddedInformationLabelOutput:
    if hasattr(row, "label"):
        return row
    if isinstance(row, dict) and "parsed_response_message" in row:
        parsed = row["parsed_response_message"]
        if isinstance(parsed, AddedInformationLabelOutput):
            return parsed
        return AddedInformationLabelOutput(**parsed)
    if isinstance(row, dict):
        return AddedInformationLabelOutput(**row)
    raise TypeError(f"Unsupported LLM response row: {type(row)}")


def model_to_dict(model: BaseModel) -> dict:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def parse_curator_attribution_row(row) -> AddedInformationAttributionOutput:
    if isinstance(row, AddedInformationAttributionOutput):
        return row
    if hasattr(row, "attributions"):
        return row
    if isinstance(row, dict) and "parsed_response_message" in row:
        parsed = row["parsed_response_message"]
        if isinstance(parsed, AddedInformationAttributionOutput):
            return parsed
        return AddedInformationAttributionOutput(**parsed)
    if isinstance(row, dict):
        return AddedInformationAttributionOutput(**row)
    raise TypeError(f"Unsupported LLM attribution response row: {type(row)}")


def parse_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```").removesuffix("```").strip()
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            candidate = cleaned[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
                return json.loads(repaired)
        raise


def direct_openai_attribution(
    query_dataset_name: str,
    query_acus: Sequence[str],
    prior_acus: Sequence[str],
    *,
    model_name: str,
) -> AddedInformationAttributionOutput:
    client = ensure_openai_client()
    openai_model = model_name.removeprefix("openai/")
    prompt = ATTRIBUTION_PROMPT.format(
        query_dataset_name=query_dataset_name,
        query_acus="\n".join(
            f"- {acu['id']}: {acu['text']}"
            for acu in with_acu_ids(query_acus, "q")
        ) or "- None",
        prior_acus="\n".join(
            f"- {acu['id']}: {acu['text']}"
            for acu in with_acu_ids(prior_acus, "p")
        ) or "- None",
    )
    prompt += (
        "\nReturn exactly this JSON shape with no markdown fences:\n"
        '{"attributions":[{"query_acu_id":"q0","query_acu":"...",'
        '"support_status":"supported|partially_supported|unsupported|contradicted|not_comparable",'
        '"best_prior_acu_ids":["p0"],"delta_type":"task/domain|data/source|annotation/protocol|scale/coverage|evaluation/use|availability/quality|other",'
        '"importance":"low|medium|high","rationale":"..."}]}\n'
    )
    response = client.responses.create(model=openai_model, input=prompt)
    return AddedInformationAttributionOutput(**parse_json_object(response.output_text))


def with_acu_ids(acus: Sequence[str], prefix: str) -> List[dict]:
    return [
        {"id": f"{prefix}{idx}", "text": acu}
        for idx, acu in enumerate(acus)
        if acu
    ]


def normalize_attributions(
    output: AddedInformationAttributionOutput,
    query_acus: Sequence[str],
    prior_acus: Sequence[str],
) -> List[ClaimAttributionOutput]:
    expected_query = {f"q{idx}": acu for idx, acu in enumerate(query_acus) if acu}
    allowed_prior_ids = {f"p{idx}" for idx, acu in enumerate(prior_acus) if acu}
    seen = set()
    normalized: List[ClaimAttributionOutput] = []

    for attribution in output.attributions:
        if attribution.query_acu_id not in expected_query:
            raise ValueError(f"Unknown query_acu_id: {attribution.query_acu_id}")
        if attribution.query_acu_id in seen:
            raise ValueError(f"Duplicate attribution for query_acu_id: {attribution.query_acu_id}")
        unknown_prior_ids = [prior_id for prior_id in attribution.best_prior_acu_ids if prior_id not in allowed_prior_ids]
        if unknown_prior_ids:
            raise ValueError(f"Unknown best_prior_acu_ids: {unknown_prior_ids}")
        if attribution.query_acu != expected_query[attribution.query_acu_id]:
            attribution.query_acu = expected_query[attribution.query_acu_id]
        normalized.append(attribution)
        seen.add(attribution.query_acu_id)

    missing = [query_id for query_id in expected_query if query_id not in seen]
    if missing:
        raise ValueError(f"Missing attribution for query_acu_id(s): {missing}")
    return normalized


def heuristic_claim_attributions(
    query_acus: Sequence[str],
    prior_acus: Sequence[str],
) -> List[ClaimAttributionOutput]:
    prior_tokens = [(f"p{idx}", acu, set(tokenize(acu))) for idx, acu in enumerate(prior_acus) if acu]
    output = []
    for idx, query_acu in enumerate(query_acus):
        query_tokens = set(tokenize(query_acu))
        best_prior_id = ""
        best_overlap = 0.0
        for prior_id, _, tokens in prior_tokens:
            overlap = len(query_tokens & tokens) / max(len(query_tokens), 1)
            if overlap > best_overlap:
                best_overlap = overlap
                best_prior_id = prior_id
        if not prior_tokens:
            status = "unsupported"
            best_prior_ids: List[str] = []
        elif best_overlap >= 0.75:
            status = "supported"
            best_prior_ids = [best_prior_id]
        elif best_overlap >= 0.25:
            status = "partially_supported"
            best_prior_ids = [best_prior_id]
        else:
            status = "unsupported"
            best_prior_ids = []
        output.append(ClaimAttributionOutput(
            query_acu_id=f"q{idx}",
            query_acu=query_acu,
            support_status=status,  # type: ignore[arg-type]
            best_prior_acu_ids=best_prior_ids,
            delta_type="other",
            importance="medium",
            rationale=(
                f"Heuristic token-overlap attribution for query ACU '{query_acu}'."
                if best_prior_ids
                else f"No prior ACU had enough token overlap to support query ACU '{query_acu}'."
            ),
        ))
    return output


def added_information_profile(attributions: Sequence[ClaimAttributionOutput]) -> dict:
    counts = Counter(attribution.support_status for attribution in attributions)
    total = len(attributions)
    unsupported_by_delta_type = Counter(
        attribution.delta_type
        for attribution in attributions
        if attribution.support_status == "unsupported"
    )
    score_numerator = 0.0
    score_denominator = 0.0
    for attribution in attributions:
        if attribution.support_status in EXCLUDED_SUPPORT_STATUSES:
            continue
        delta_value = SUPPORT_DELTA_VALUES[attribution.support_status]
        weight = IMPORTANCE_WEIGHTS[attribution.importance]
        score_numerator += delta_value * weight
        score_denominator += weight
    score = score_numerator / score_denominator if score_denominator else 0.0
    return {
        "n_query_acus": total,
        "added_information_score": score,
        "support_counts": dict(counts),
        "support_percentages": {
            status: counts.get(status, 0) / total if total else 0.0
            for status in ["supported", "partially_supported", "unsupported", "contradicted", "not_comparable"]
        },
        "unsupported_by_delta_type": dict(unsupported_by_delta_type),
        "excluded_from_score_count": sum(counts.get(status, 0) for status in EXCLUDED_SUPPORT_STATUSES),
    }


def summarize_attribution_profiles(rows: Sequence[dict]) -> dict:
    if not rows:
        return {"n": 0}
    percentages_by_status: Dict[str, List[float]] = defaultdict(list)
    unsupported_by_delta_type: Counter = Counter()
    for row in rows:
        profile = row["profile"]
        for status, value in profile.get("support_percentages", {}).items():
            percentages_by_status[status].append(float(value))
        unsupported_by_delta_type.update(profile.get("unsupported_by_delta_type", {}))
    return {
        "n": len(rows),
        "mean_added_information_score": safe_mean([row["profile"]["added_information_score"] for row in rows]),
        "mean_support_percentages": {
            status: safe_mean(values)
            for status, values in sorted(percentages_by_status.items())
        },
        "unsupported_by_delta_type": dict(unsupported_by_delta_type),
    }


def attribution_cache_key(
    draft: BenchmarkDraftRecord,
    prior_acus: Sequence[str],
    *,
    condition: str,
    method: str,
    model_name: str,
) -> dict:
    return {
        "query_paper_id": draft.query_paper_id,
        "query_dataset_name": draft.query_dataset_name,
        "query_acus": list(draft.query_acus),
        "prior_acus": list(prior_acus),
        "condition": condition,
        "method": method,
        "model_name": model_name,
        "schema": "claim_attribution_v1",
    }


def run_attributor_for_example(
    draft: BenchmarkDraftRecord,
    prior_acus: Sequence[str],
    *,
    condition: str,
    method: str,
    model_name: str,
    cache: JsonCache,
) -> dict:
    key = attribution_cache_key(
        draft,
        prior_acus,
        condition=condition,
        method=method,
        model_name=model_name,
    )
    cached = cache.get("added_information_attribution", key)
    if cached is not None:
        return cached

    query_acus = list(draft.query_acus)
    if method == "heuristic":
        attributions = heuristic_claim_attributions(query_acus, prior_acus)
    elif method == "llm":
        output = direct_openai_attribution(
            draft.query_dataset_name,
            query_acus,
            prior_acus,
            model_name=model_name,
        )
        attributions = normalize_attributions(output, query_acus, prior_acus)
    else:
        raise ValueError(f"Unknown attribution method: {method}")

    profile = added_information_profile(attributions)
    result = {
        "query_paper_id": draft.query_paper_id,
        "query_dataset_name": draft.query_dataset_name,
        "condition": condition,
        "attribution_method": method,
        "model_name": model_name,
        "query_acus": with_acu_ids(query_acus, "q"),
        "prior_acus": with_acu_ids(prior_acus, "p"),
        "attributions": [model_to_dict(attribution) for attribution in attributions],
        "profile": profile,
    }
    return cache.set("added_information_attribution", key, result)


def run_added_information_attribution(
    drafts: Sequence[BenchmarkDraftRecord],
    payloads: Dict[str, dict],
    rankings_by_condition: Dict[str, Dict[str, List[str]]],
    *,
    conditions: Sequence[str],
    method: str,
    model_name: str,
    top_k: int,
    cache_dir: str,
) -> dict:
    cache = JsonCache(cache_dir)
    rows = []
    errors = []
    for condition in conditions:
        for draft in drafts:
            if condition == "oracle":
                prior_acus = list(draft.gold_prior_support_acus)
            else:
                ranked_ids = rankings_by_condition.get(condition, {}).get(draft.query_paper_id, [])
                prior_acus = collect_acus_for_papers(ranked_ids[:top_k], payloads)
            try:
                rows.append(run_attributor_for_example(
                    draft,
                    prior_acus,
                    condition=condition,
                    method=method,
                    model_name=model_name,
                    cache=cache,
                ))
            except Exception as exc:
                errors.append({
                    "query_paper_id": draft.query_paper_id,
                    "condition": condition,
                    "error": str(exc),
                })
    return {
        "conditions": {
            condition: summarize_attribution_profiles([
                row for row in rows if row["condition"] == condition
            ])
            for condition in conditions
        },
        "rows": rows,
        "errors": errors,
    }


def write_jsonl(path: str | Path, rows: Sequence[dict]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def attribution_annotation_rows(attribution_rows: Sequence[dict]) -> List[dict]:
    rows = []
    for row in attribution_rows:
        prior_by_id = {prior["id"]: prior["text"] for prior in row.get("prior_acus", [])}
        for attribution in row.get("attributions", []):
            rows.append({
                "query_paper_id": row["query_paper_id"],
                "query_dataset_name": row["query_dataset_name"],
                "condition": row["condition"],
                "query_acu_id": attribution["query_acu_id"],
                "query_acu": attribution["query_acu"],
                "pred_support_status": attribution["support_status"],
                "pred_best_prior_acus": [
                    {"id": prior_id, "text": prior_by_id.get(prior_id, "")}
                    for prior_id in attribution.get("best_prior_acu_ids", [])
                ],
                "pred_delta_type": attribution["delta_type"],
                "pred_importance": attribution["importance"],
                "pred_rationale": attribution["rationale"],
                "gold_support_status": None,
                "selected_evidence_relevant": None,
                "rationale_grounded": None,
            })
    return rows


def support_macro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    labels = ["supported", "partially_supported", "unsupported"]
    f1s = []
    for label in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append((2 * precision * recall / (precision + recall)) if precision + recall else 0.0)
    return safe_mean(f1s)


def evaluate_attribution_human_labels(path: str | Path) -> dict:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    labeled = [
        row for row in rows
        if row.get("gold_support_status") in {"supported", "partially_supported", "unsupported"}
    ]
    if not labeled:
        return {"n": 0, "error": "No rows with gold_support_status."}
    gold = [row["gold_support_status"] for row in labeled]
    pred = [row["pred_support_status"] for row in labeled]
    evidence_rows = [row for row in labeled if row.get("selected_evidence_relevant") is not None]
    rationale_rows = [row for row in labeled if row.get("rationale_grounded") is not None]
    return {
        "n": len(labeled),
        "evidence_label_accuracy": safe_mean([1.0 if g == p else 0.0 for g, p in zip(gold, pred)]),
        "macro_f1": support_macro_f1(gold, pred),
        "evidence_precision": safe_mean([
            1.0 if row.get("selected_evidence_relevant") else 0.0
            for row in evidence_rows
        ]),
        "rationale_groundedness_rate": safe_mean([
            1.0 if row.get("rationale_grounded") else 0.0
            for row in rationale_rows
        ]),
    }


def run_added_information_eval(
    drafts: Sequence[BenchmarkDraftRecord],
    payloads: Dict[str, dict],
    retrieval_rankings: Dict[str, List[str]],
    *,
    mode: str,
    method: str,
    model_name: str,
    top_k: int,
) -> dict:
    examples = []
    gold_labels = []
    pred_labels = []

    for draft in drafts:
        if mode == "oracle":
            prior_acus = list(draft.gold_prior_support_acus)
        else:
            prior_acus = collect_acus_for_papers(retrieval_rankings.get(draft.query_paper_id, [])[:top_k], payloads)
        if not prior_acus:
            continue
        examples.append({
            "query_paper_id": draft.query_paper_id,
            "query_dataset_name": draft.query_dataset_name,
            "query_acus": list(draft.query_acus),
            "prior_acus": prior_acus,
            "gold_label": draft.gold_added_information_label,
        })

    if not examples:
        return {"n": 0, "error": "No examples with prior ACUs."}

    gold_labels = [example["gold_label"] for example in examples]
    if method == "heuristic":
        pred_labels = [
            heuristic_added_information_label(example["query_acus"], example["prior_acus"])
            for example in examples
        ]
    elif method == "llm":
        if curator is None or AddedInformationLabeler is None:
            return {"n": len(examples), "error": "bespokelabs.curator is unavailable."}
        labeler = AddedInformationLabeler(model_name=model_name)
        responses = labeler(examples)
        pred_labels = [parse_curator_row(row).label for row in responses.dataset]
    else:
        raise ValueError(f"Unknown added-information method: {method}")

    result = added_information_summary(gold_labels, pred_labels)
    result["examples"] = [
        {
            "query_paper_id": example["query_paper_id"],
            "gold": gold,
            "pred": pred,
        }
        for example, gold, pred in zip(examples[:10], gold_labels[:10], pred_labels[:10])
    ]
    return result


def build_rankings_for_method(
    drafts: Sequence[BenchmarkDraftRecord],
    payloads: Dict[str, dict],
    cited_by_query: Dict[str, set],
    method: str,
    top_k: int,
    *,
    cache_dir: str,
    allow_model_download: bool,
    allow_fallback_methods: bool,
    rerank_depth: int,
    gpt_model: str,
) -> Dict[str, List[str]]:
    ctx = RetrievalContext(
        drafts=drafts,
        payloads=payloads,
        cited_by_query=cited_by_query,
        cache=JsonCache(cache_dir),
        top_k=top_k,
        allow_model_download=allow_model_download,
        allow_fallback_methods=allow_fallback_methods,
        rerank_depth=rerank_depth,
        gpt_model=gpt_model,
    )
    retriever = build_retriever(method, ctx)
    rankings = {}
    for draft in drafts:
        rankings[draft.query_paper_id] = retriever.rank(draft, top_k)
    return rankings


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate complete benchmark rows for retrieval and added-information estimation.")
    parser.add_argument("--drafts", default=DEFAULT_DRAFTS)
    parser.add_argument("--processed-bank", default=DEFAULT_PROCESSED_BANK)
    parser.add_argument("--acl-benchmark-jsonl", default=None, help="Use ACL citation-grounded benchmark rows instead of legacy benchmark drafts.")
    parser.add_argument("--prior-extractions-jsonl", default=None, help="Use full-text prior extraction JSONL as the retrieval corpus.")
    parser.add_argument("--previous-work", default=DEFAULT_PREVIOUS_WORK)
    parser.add_argument("--model", default=os.environ.get("BENCHMARK_BUILDER_MODEL", "gpt-5.4"))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N complete rows for smoke tests.")
    parser.add_argument("--methods", nargs="+", default=["lexical", "dense", "fusion", "rank_fusion", "hybrid_rerank"])
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--added-info-method", choices=["heuristic", "llm"], default="heuristic")
    parser.add_argument("--end-to-end-retrieval-method", default="hybrid_rerank")
    parser.add_argument("--run-attribution", action="store_true", help="Run claim-level added-information evidence attribution.")
    parser.add_argument("--attribution-method", choices=["heuristic", "llm"], default="heuristic")
    parser.add_argument(
        "--attribution-conditions",
        nargs="+",
        default=["oracle", "fusion"],
        help="Attribution support conditions. Use `oracle` or any retrieval method name.",
    )
    parser.add_argument("--attribution-output-jsonl", default=None, help="Write claim-level attribution rows as JSONL.")
    parser.add_argument("--attribution-annotation-jsonl", default=None, help="Write an ACU-level human annotation template JSONL.")
    parser.add_argument("--attribution-human-eval-jsonl", default=None, help="Evaluate completed human labels for attribution evidence quality.")
    parser.add_argument("--allow-model-download", action="store_true", help="Allow sentence-transformers/HuggingFace to download missing dense models.")
    parser.add_argument("--allow-fallback-methods", action="store_true", help="Allow SPLADE/ColBERT fallback behavior from HybridSupportRetriever.")
    parser.add_argument("--cache-dir", default=DEFAULT_RETRIEVAL_CACHE)
    parser.add_argument("--rerank-depth", type=int, default=50)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-markdown", default=None)
    args = parser.parse_args()

    if not args.allow_model_download:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    drafts = complete_acl_drafts(args.acl_benchmark_jsonl) if args.acl_benchmark_jsonl else complete_drafts(args.drafts)
    if args.limit is not None:
        drafts = drafts[:args.limit]
    if not drafts:
        raise SystemExit("No complete benchmark rows found.")
    payloads = fulltext_extraction_payloads(args.prior_extractions_jsonl) if args.prior_extractions_jsonl else processed_payloads(args.processed_bank)
    cited_by_query = {} if args.acl_benchmark_jsonl else candidate_papers_by_query(args.previous_work)

    retrieval, misses, skipped = run_retrieval_eval(
        drafts,
        payloads,
        cited_by_query,
        methods=args.methods,
        top_k=args.top_k,
        cache_dir=args.cache_dir,
        allow_model_download=args.allow_model_download,
        allow_fallback_methods=args.allow_fallback_methods,
        rerank_depth=args.rerank_depth,
        gpt_model=args.model,
    )

    report = {
        "row_counts": {
            "complete": len(drafts),
            "processed_corpus": len(payloads),
        },
        "legacy_label_distribution": dict(Counter(draft.gold_added_information_label for draft in drafts if draft.gold_added_information_label)),
        "retrieval": retrieval,
        "miss_examples": misses,
        "skipped": dict(skipped),
        "debug_counters": hybrid_debug_counters(),
    }

    if not args.retrieval_only:
        report["added_information"] = {}
        report["added_information"]["oracle"] = run_added_information_eval(
            drafts,
            payloads,
            {},
            mode="oracle",
            method=args.added_info_method,
            model_name=args.model,
            top_k=args.top_k,
        )
        try:
            rankings = build_rankings_for_method(
                drafts,
                payloads,
                cited_by_query,
                args.end_to_end_retrieval_method,
                args.top_k,
                cache_dir=args.cache_dir,
                allow_model_download=args.allow_model_download,
                allow_fallback_methods=args.allow_fallback_methods,
                rerank_depth=args.rerank_depth,
                gpt_model=args.model,
            )
        except Exception as exc:
            if args.end_to_end_retrieval_method != "lexical":
                try:
                    rankings = build_rankings_for_method(
                        drafts,
                        payloads,
                        cited_by_query,
                        "lexical",
                        args.top_k,
                        cache_dir=args.cache_dir,
                        allow_model_download=args.allow_model_download,
                        allow_fallback_methods=args.allow_fallback_methods,
                        rerank_depth=args.rerank_depth,
                        gpt_model=args.model,
                    )
                except Exception as lexical_exc:
                    report["added_information"]["end_to_end"] = {
                        "error": str(exc),
                        "lexical_fallback_error": str(lexical_exc),
                    }
                else:
                    report["added_information"]["end_to_end"] = run_added_information_eval(
                        drafts,
                        payloads,
                        rankings,
                        mode="end_to_end",
                        method=args.added_info_method,
                        model_name=args.model,
                        top_k=args.top_k,
                    )
                    report["added_information"]["end_to_end"]["retrieval_method"] = "lexical_fallback"
                    report["added_information"]["end_to_end"]["fallback_reason"] = str(exc)
            else:
                report["added_information"]["end_to_end"] = {"error": str(exc)}
        else:
            report["added_information"]["end_to_end"] = run_added_information_eval(
                drafts,
                payloads,
                rankings,
                mode="end_to_end",
                method=args.added_info_method,
                model_name=args.model,
                top_k=args.top_k,
            )

    if args.run_attribution:
        attribution_conditions = unique(args.attribution_conditions)
        rankings_by_condition: Dict[str, Dict[str, List[str]]] = {}
        attribution_skipped: Dict[str, List[str]] = defaultdict(list)
        for condition in attribution_conditions:
            if condition == "oracle":
                continue
            try:
                rankings_by_condition[condition] = build_rankings_for_method(
                    drafts,
                    payloads,
                    cited_by_query,
                    condition,
                    args.top_k,
                    cache_dir=args.cache_dir,
                    allow_model_download=args.allow_model_download,
                    allow_fallback_methods=args.allow_fallback_methods,
                    rerank_depth=args.rerank_depth,
                    gpt_model=args.model,
                )
            except Exception as exc:
                attribution_skipped[f"{condition}_ranking_failed"].append(str(exc))
                rankings_by_condition[condition] = {}

        attribution_report = run_added_information_attribution(
            drafts,
            payloads,
            rankings_by_condition,
            conditions=attribution_conditions,
            method=args.attribution_method,
            model_name=args.model,
            top_k=args.top_k,
            cache_dir=args.cache_dir,
        )
        if attribution_skipped:
            attribution_report["skipped"] = dict(attribution_skipped)
        if args.attribution_output_jsonl:
            write_jsonl(args.attribution_output_jsonl, attribution_report["rows"])
            attribution_report["output_jsonl"] = args.attribution_output_jsonl
        if args.attribution_annotation_jsonl:
            annotation_rows = attribution_annotation_rows(attribution_report["rows"])
            write_jsonl(args.attribution_annotation_jsonl, annotation_rows)
            attribution_report["annotation_jsonl"] = args.attribution_annotation_jsonl
            attribution_report["annotation_rows"] = len(annotation_rows)
        if args.attribution_human_eval_jsonl:
            attribution_report["evidence_quality"] = evaluate_attribution_human_labels(args.attribution_human_eval_jsonl)
        report["added_information_attribution"] = {
            key: value
            for key, value in attribution_report.items()
            if key != "rows"
        }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.output_markdown:
        path = Path(args.output_markdown)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(format_markdown_report(report), encoding="utf-8")


if __name__ == "__main__":
    main()
