#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

from scv.dataset_evidence import DatasetEvidence, collect_dataset_evidence, is_hf_or_github_url

try:
    from bespokelabs import curator
except ImportError:
    curator = None  # type: ignore

try:
    from pydantic import BaseModel, Field
except ImportError:
    BaseModel = None  # type: ignore
    Field = None  # type: ignore


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


DEFAULT_OUTPUT_DIR = "output/description_alignment"


def configure_vertex_for_litellm(model_name: str) -> None:
    """If model is Vertex, ensure LiteLLM env (VERTEXAI_PROJECT, VERTEXAI_LOCATION)."""
    if not model_name.startswith("vertex_ai/"):
        return
    project = (os.environ.get("VERTEXAI_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
    location = (os.environ.get("VERTEXAI_LOCATION") or "us-central1").strip()
    if not project:
        raise SystemExit(
            "Vertex model requires a GCP project id. Set VERTEXAI_PROJECT or GOOGLE_CLOUD_PROJECT, e.g.:\n"
            "  export VERTEXAI_PROJECT=your-project-id\n"
            "  export VERTEXAI_LOCATION=us-central1   # optional; defaults to us-central1\n"
            "  gcloud auth application-default login\n"
            "Or set GOOGLE_APPLICATION_CREDENTIALS to a service account JSON path."
        )
    os.environ.setdefault("VERTEXAI_PROJECT", project)
    os.environ.setdefault("VERTEXAI_LOCATION", location)


def unique(items: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def join_list(values: Sequence[str]) -> str:
    return " ".join(str(v) for v in values if v)


@dataclass
class IntroducedDatasetRow:
    paper_id: str
    paper_title: str
    dataset_name: str
    domain: str
    role: str
    source_dataset: str
    main_tasks: List[str]
    languages: List[str]
    availability_url: str
    author_text: str
    author_acus: List[str]


def _availability_url_from_dataset(dataset: dict) -> str:
    url = str(dataset.get("availability_url") or "").strip()
    if url.lower() in {"", "none", "unknown", "nan"}:
        return ""
    return url


def _introduced_row(
    *,
    paper_id: str,
    paper_title: str,
    dataset: dict,
    author_acus: List[str],
    author_text: str,
) -> IntroducedDatasetRow:
    return IntroducedDatasetRow(
        paper_id=paper_id,
        paper_title=paper_title,
        dataset_name=str(dataset.get("name") or ""),
        domain=str(dataset.get("domain") or ""),
        role=str(dataset.get("role") or ""),
        source_dataset=str(dataset.get("source_dataset") or ""),
        main_tasks=list(dataset.get("main_tasks") or []),
        languages=list(dataset.get("languages") or []),
        availability_url=_availability_url_from_dataset(dataset),
        author_text=author_text,
        author_acus=author_acus,
    )


def load_introduced_from_jsonl(input_path: str) -> List[IntroducedDatasetRow]:
    """Load rows from a generic input JSONL.

    Required fields per line:
      paper_id       str   unique identifier for the source paper or record
      dataset_name   str   name of the introduced dataset
      author_acus    list  atomic claims from the author description (list of strings)

    Optional fields:
      author_text      str   full author-written description (built from acus if omitted)
      availability_url str   Hugging Face / GitHub / other hosted URL
      paper_title, domain, role, source_dataset, main_tasks, languages
    """
    rows: List[IntroducedDatasetRow] = []
    path = Path(input_path)
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            author_acus = unique([str(a) for a in record.get("author_acus") or [] if a])
            author_text = str(record.get("author_text") or "").strip()
            if not author_text and author_acus:
                dataset_name = str(record.get("dataset_name") or "")
                author_text = join_list([f"Dataset: {dataset_name}.", " ".join(author_acus)])
            if not author_text:
                continue
            rows.append(
                IntroducedDatasetRow(
                    paper_id=str(record.get("paper_id") or ""),
                    paper_title=str(record.get("paper_title") or record.get("paper_id") or ""),
                    dataset_name=str(record.get("dataset_name") or ""),
                    domain=str(record.get("domain") or ""),
                    role=str(record.get("role") or ""),
                    source_dataset=str(record.get("source_dataset") or ""),
                    main_tasks=list(record.get("main_tasks") or []),
                    languages=list(record.get("languages") or []),
                    availability_url=str(record.get("availability_url") or "").strip(),
                    author_text=author_text,
                    author_acus=author_acus,
                )
            )
    return rows


def filter_hf_or_github_rows(rows: Sequence[IntroducedDatasetRow]) -> List[IntroducedDatasetRow]:
    return [row for row in rows if is_hf_or_github_url(row.availability_url)]


def acl_acu_texts(query_acus: Sequence) -> List[str]:
    texts: List[str] = []
    for acu in query_acus or []:
        if isinstance(acu, dict):
            text = str(acu.get("text") or "").strip()
        else:
            text = str(acu).strip()
        if text:
            texts.append(text)
    return unique(texts)


def availability_url_from_acl(availability: dict) -> str:
    """Pick a primary hosted URL from ACL benchmark availability block."""
    if not availability:
        return ""
    for hf_id in availability.get("huggingface_ids") or []:
        hf_id = str(hf_id).strip()
        if not hf_id:
            continue
        if hf_id.startswith("http"):
            return hf_id
        return f"https://huggingface.co/datasets/{hf_id.strip('/')}"
    for repo in availability.get("github_repos") or []:
        repo = str(repo).strip()
        if repo:
            if repo.startswith("http"):
                return repo
            return f"https://github.com/{repo.strip('/')}"
    for url in availability.get("dataset_urls") or []:
        url = str(url).strip()
        if url:
            return url
    for url in availability.get("project_page_urls") or []:
        url = str(url).strip()
        if url:
            return url
    return ""


def load_introduced_from_acl_jsonl(
    acl_jsonl_path: str,
    *,
    require_released: bool = False,
) -> List[IntroducedDatasetRow]:
    """Load query datasets from ACL prior-support benchmark JSONL."""
    rows: List[IntroducedDatasetRow] = []
    path = Path(acl_jsonl_path)
    if not path.exists():
        return rows

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            availability = record.get("availability") or {}
            if require_released and str(availability.get("release_status") or "").lower() != "released":
                continue

            acus = acl_acu_texts(record.get("query_acus") or [])
            if not acus:
                continue

            coverage = record.get("coverage") or {}
            construction = record.get("construction") or {}
            domains = coverage.get("domains") or []
            tasks = coverage.get("tasks") or []
            languages = coverage.get("languages") or []
            source_datasets = construction.get("source_datasets") or []
            source_names = [
                str(item.get("name") or "")
                for item in source_datasets
                if isinstance(item, dict) and item.get("name")
            ]

            dataset_name = str(record.get("query_dataset_name") or record.get("query_dataset_id") or "")
            paper_id = str(record.get("query_paper_id") or record.get("benchmark_id") or "")
            paper_title = str(record.get("query_title") or paper_id)
            collection = str(construction.get("collection_method") or "")
            author_text = join_list(
                [
                    f"Dataset: {dataset_name}.",
                    collection,
                    " ".join(acus),
                ]
            ).strip()

            dataset_meta = {
                "name": dataset_name,
                "domain": ", ".join(domains) if domains else "",
                "role": str(record.get("query_dataset_role") or ""),
                "source_dataset": ", ".join(source_names) if source_names else "",
                "main_tasks": list(tasks),
                "languages": list(languages),
                "availability_url": availability_url_from_acl(availability),
            }
            rows.append(
                _introduced_row(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    dataset=dataset_meta,
                    author_acus=acus,
                    author_text=author_text,
                )
            )
    return rows


def apply_row_limit(rows: List[IntroducedDatasetRow], limit: Optional[int], seed: int) -> List[IntroducedDatasetRow]:
    if limit is None or limit <= 0 or len(rows) <= limit:
        return rows
    rng = random.Random(seed)
    return rng.sample(rows, limit)


if curator is not None and BaseModel is not None and Field is not None:

    class SyntheticDatasetDescription(BaseModel):  # type: ignore
        description: str = Field(description="4-8 sentence dataset description without reading the paper.")
        key_claims: List[str] = Field(
            description="4-8 short atomic claims, one fact per sentence, about the dataset."
        )

    class SyntheticDescriptionGenerator(curator.LLM):  # type: ignore
        response_format = SyntheticDatasetDescription

        def prompt(self, input: dict) -> str:
            return build_synthetic_prompt(input)
else:
    SyntheticDescriptionGenerator = None  # type: ignore
    SyntheticDatasetDescription = None  # type: ignore


def build_synthetic_prompt(input: dict) -> str:
    basis = input.get("synthetic_basis", input.get("mode", "actual"))
    if basis == "actual":
        evidence = (input.get("dataset_evidence") or "").strip() or "No evidence available."
        return f"""You are writing a dataset description based ONLY on evidence from the actual hosted dataset.
You have NOT read the introducing research paper and you do not know its ACUs.

Dataset name (for context only): {input.get('dataset_name', '')}

Evidence from the hosted dataset (cards, metadata, README, sample rows):
{evidence}

Write:
1) A realistic dataset description (4-6 sentences) supported by the evidence above.
2) 4-8 atomic factual claims (one simple fact per sentence).

Rules:
- Only state facts supported by the evidence. If uncertain, omit the claim.
- Do not mention the paper, ACUs, or that evidence was limited.
"""
    if basis == "name_only":
        return f"""You are writing a public dataset card description for an NLP dataset.
You have NOT read the introducing research paper and you do not know its ACUs.

You only know the dataset name:
{input.get('dataset_name', '')}

Write:
1) A realistic dataset description (4-6 sentences).
2) 4-8 atomic factual claims (one simple fact per sentence).

Use only generally plausible public knowledge. If uncertain, stay conservative and generic.
Do not mention that this is hypothetical or that you lack the paper.
"""
    tasks = ", ".join(input.get("main_tasks") or []) or "Unknown"
    languages = ", ".join(input.get("languages") or []) or "Unknown"
    return f"""You are writing a public dataset card description for an NLP dataset.
You have NOT read the introducing research paper and you do not know its ACUs.

You only know structured metadata:
- Dataset name: {input.get('dataset_name', '')}
- Domain: {input.get('domain', '')}
- Role: {input.get('role', '')}
- Source dataset: {input.get('source_dataset', '')}
- Main tasks: {tasks}
- Languages: {languages}

Write:
1) A realistic dataset description (4-6 sentences).
2) 4-8 atomic factual claims (one simple fact per sentence).

Use only the metadata above. Do not invent precise numbers unless they are very standard public facts.
Do not mention that this is hypothetical or that you lack the paper.
"""


def parse_curator_row(row) -> Optional[SyntheticDatasetDescription]:
    if hasattr(row, "description"):
        return row  # type: ignore
    if isinstance(row, dict) and "parsed_response_message" in row:
        parsed = row["parsed_response_message"]
        if isinstance(parsed, dict):
            return SyntheticDatasetDescription(**parsed)
    if isinstance(row, dict) and "description" in row:
        return SyntheticDatasetDescription(**row)
    return None


@dataclass
class SyntheticDesc:
    description: str
    key_claims: List[str]


def template_synthetic_description(
    row: IntroducedDatasetRow,
    synthetic_basis: str,
    evidence: Optional[DatasetEvidence] = None,
) -> SyntheticDesc:
    if synthetic_basis == "actual" and evidence and evidence.ok:
        text = evidence.text[:1200]
        claims = split_sentences(text)[:6] or [f"The dataset is named {row.dataset_name}."]
        return SyntheticDesc(description=text, key_claims=claims)

    claims = row.author_acus[:6] if row.author_acus else [
        f"The dataset is named {row.dataset_name}.",
        f"It is used in the domain of {row.domain or 'NLP'}.",
    ]
    if synthetic_basis == "name_only":
        text = (
            f"{row.dataset_name} is an NLP dataset used for research benchmarks and model evaluation. "
            "It is commonly referenced in dataset discovery and added-information studies."
        )
    else:
        text = (
            f"{row.dataset_name} is an NLP dataset in the {row.domain or 'general'} domain, "
            f"typically used as {row.role or 'a benchmark or resource'}. "
            f"It may build on prior resources such as {row.source_dataset or 'related corpora'}."
        )
    return SyntheticDesc(description=text, key_claims=claims)


def gather_evidence_for_rows(
    rows: Sequence[IntroducedDatasetRow],
    *,
    search_hf_if_missing: bool,
    max_sample_rows: int,
    cache_dir: Optional[Path],
) -> Dict[str, DatasetEvidence]:
    evidence_by_key: Dict[str, DatasetEvidence] = {}
    for row in rows:
        key = f"{row.paper_id}::{row.dataset_name}"
        cache_path = cache_dir / f"{key.replace(':', '_')}.json" if cache_dir else None
        if cache_path and cache_path.exists():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                evidence_by_key[key] = DatasetEvidence(**payload)
                continue
            except Exception:
                pass

        evidence = collect_dataset_evidence(
            dataset_name=row.dataset_name,
            availability_url=row.availability_url,
            search_hf_if_missing=search_hf_if_missing,
            max_sample_rows=max_sample_rows,
        )
        evidence_by_key[key] = evidence
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "text": evidence.text,
                        "sources": evidence.sources,
                        "hf_dataset_id": evidence.hf_dataset_id,
                        "availability_url": evidence.availability_url,
                        "errors": evidence.errors,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
    return evidence_by_key


def _parse_synthetic_json(content: str) -> SyntheticDesc:
    payload = json.loads(content)
    if isinstance(payload, dict) and "parsed_response_message" in payload:
        payload = payload["parsed_response_message"]
    description = str(payload.get("description") or "").strip()
    claims = [str(c).strip() for c in payload.get("key_claims") or [] if str(c).strip()]
    if not description:
        raise ValueError("missing description in LLM JSON")
    return SyntheticDesc(description=description, key_claims=claims)


def generate_synthetic_via_litellm(inputs: Sequence[dict], model_name: str) -> List[SyntheticDesc]:
    try:
        import litellm
    except ImportError as exc:
        raise RuntimeError(
            "Install LLM support: pip install litellm  (or pip install bespokelabs-curator)"
        ) from exc

    results: List[SyntheticDesc] = []
    for inp in inputs:
        prompt = build_synthetic_prompt(inp)
        response = litellm.completion(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                    + '\n\nReturn JSON only: {"description": "...", "key_claims": ["...", "..."]}',
                }
            ],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        results.append(_parse_synthetic_json(content))
    return results


def generate_synthetic_descriptions(
    rows: Sequence[IntroducedDatasetRow],
    synthetic_basis: str,
    model_name: str,
    evidence_by_key: Optional[Dict[str, DatasetEvidence]] = None,
) -> Dict[str, SyntheticDesc]:
    inputs = []
    keys: List[str] = []
    for row in rows:
        key = f"{row.paper_id}::{row.dataset_name}"
        keys.append(key)
        evidence = (evidence_by_key or {}).get(key)
        inputs.append(
            {
                "synthetic_basis": synthetic_basis,
                "mode": synthetic_basis,
                "dataset_name": row.dataset_name,
                "domain": row.domain,
                "role": row.role,
                "source_dataset": row.source_dataset,
                "main_tasks": row.main_tasks,
                "languages": row.languages,
                "dataset_evidence": evidence.text if evidence else "",
            }
        )

    parsed_rows: List[SyntheticDesc] = []
    if SyntheticDescriptionGenerator is not None:
        generator = SyntheticDescriptionGenerator(model_name=model_name)
        responses = generator(inputs)
        dataset = getattr(responses, "dataset", responses)
        for row in dataset:
            parsed = parse_curator_row(row)
            if parsed is None:
                raise ValueError("Curator returned an unparseable synthetic description row.")
            parsed_rows.append(
                SyntheticDesc(description=parsed.description, key_claims=list(parsed.key_claims))
            )
    else:
        parsed_rows = generate_synthetic_via_litellm(inputs, model_name)

    out: Dict[str, SyntheticDesc] = {}
    for key, parsed, row in zip(keys, parsed_rows, rows):
        out[key] = parsed
    return out


def load_sentence_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("sentence-transformers is required for alignment metrics.") from exc
    return SentenceTransformer("all-MiniLM-L6-v2")


def encode_texts(model, texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=float)
    return model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)


def cosine_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    if queries.size == 0 or docs.size == 0:
        return np.zeros((len(queries), len(docs)), dtype=float)
    return queries @ docs.T


@dataclass
class AlignmentMetrics:
    description_cosine: float
    author_acu_mean_max_sim: float
    author_acu_median_max_sim: float
    author_acu_high_alignment_rate: float
    author_acu_low_alignment_rate: float
    synthetic_claim_mean_max_sim: float
    synthetic_claim_supported_rate: float
    author_acu_count: int
    synthetic_claim_count: int


def compare_descriptions(
    author_text: str,
    author_acus: Sequence[str],
    synthetic: SyntheticDesc,
    model,
    high_threshold: float,
    low_threshold: float,
) -> AlignmentMetrics:
    synthetic_text = join_list([synthetic.description, " ".join(synthetic.key_claims)]).strip()
    author_sents = split_sentences(author_text) or [author_text]
    synthetic_sents = split_sentences(synthetic_text) or [synthetic_text]
    synthetic_claims = [c.strip() for c in synthetic.key_claims if c.strip()]

    author_emb = encode_texts(model, author_sents)
    synthetic_emb = encode_texts(model, synthetic_sents)
    claim_emb = encode_texts(model, synthetic_claims) if synthetic_claims else np.zeros((0, model.get_sentence_embedding_dimension()))

    full_author_emb = encode_texts(model, [author_text])
    full_synthetic_emb = encode_texts(model, [synthetic_text])
    description_cosine = float((full_author_emb @ full_synthetic_emb.T)[0, 0]) if full_author_emb.size else 0.0

    acu_max_sims: List[float] = []
    if author_acus and synthetic_emb.size:
        acu_embs = encode_texts(model, list(author_acus))
        sims = cosine_matrix(acu_embs, synthetic_emb)
        acu_max_sims = sims.max(axis=1).tolist()
    elif author_acus:
        acu_max_sims = [0.0] * len(author_acus)

    claim_max_sims: List[float] = []
    if synthetic_claims and author_emb.size:
        sims = cosine_matrix(claim_emb, author_emb)
        claim_max_sims = sims.max(axis=1).tolist()

    def rate(values: Sequence[float], threshold: float, above: bool) -> float:
        if not values:
            return 0.0
        if above:
            return float(sum(1 for v in values if v >= threshold) / len(values))
        return float(sum(1 for v in values if v < threshold) / len(values))

    return AlignmentMetrics(
        description_cosine=description_cosine,
        author_acu_mean_max_sim=float(np.mean(acu_max_sims)) if acu_max_sims else 0.0,
        author_acu_median_max_sim=float(np.median(acu_max_sims)) if acu_max_sims else 0.0,
        author_acu_high_alignment_rate=rate(acu_max_sims, high_threshold, above=True),
        author_acu_low_alignment_rate=rate(acu_max_sims, low_threshold, above=False),
        synthetic_claim_mean_max_sim=float(np.mean(claim_max_sims)) if claim_max_sims else 0.0,
        synthetic_claim_supported_rate=rate(claim_max_sims, high_threshold, above=True),
        author_acu_count=len(author_acus),
        synthetic_claim_count=len(synthetic_claims),
    )


def summarize_metrics(rows: List[Dict]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = [
        "description_cosine",
        "author_acu_mean_max_sim",
        "author_acu_median_max_sim",
        "author_acu_high_alignment_rate",
        "author_acu_low_alignment_rate",
        "synthetic_claim_mean_max_sim",
        "synthetic_claim_supported_rate",
    ]
    summary: Dict[str, float] = {"n_datasets": float(len(rows))}
    for key in keys:
        summary[f"mean_{key}"] = float(np.mean([r[key] for r in rows]))
        summary[f"median_{key}"] = float(np.median([r[key] for r in rows]))
    return summary


def build_summary_notes(summary: Dict[str, float], high_threshold: float, low_threshold: float) -> Dict[str, str]:
    n = int(summary.get("n_datasets", 0))
    mean_desc = summary.get("mean_description_cosine", 0.0)
    mean_acu = summary.get("mean_author_acu_mean_max_sim", 0.0)
    high_rate = summary.get("mean_author_acu_high_alignment_rate", 0.0)
    low_rate = summary.get("mean_author_acu_low_alignment_rate", 0.0)

    return {
        "sample_size": str(n),
        "description_alignment": (
            f"On {n} datasets, mean full-description cosine similarity is {mean_desc:.3f} "
            f"and mean per-ACU max similarity to synthetic text is {mean_acu:.3f}."
        ),
        "high_alignment_summary": (
            f"{high_rate * 100:.1f}% of author ACUs exceed similarity {high_threshold:.2f} to synthetic text."
        ),
        "low_alignment_summary": (
            f"{low_rate * 100:.1f}% of author ACUs fall below similarity {low_threshold:.2f} to synthetic text."
        ),
        "no_paper_path": (
            "Synthetic descriptions can be generated from the actual hosted dataset (Hugging Face cards, "
            "sample rows, GitHub README) without reading the paper — a path for datasets "
            "even when no paper exists."
        ),
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description=(
            "Compare author-written dataset descriptions with LLM-synthesized descriptions.\n\n"
            "Input JSONL schema (one record per line):\n"
            "  paper_id         str   unique identifier for the source paper or record\n"
            "  dataset_name     str   name of the introduced dataset\n"
            "  author_acus      list  atomic claims from the author description (list of strings)\n"
            "  author_text      str   full author-written description (built from acus if omitted)\n"
            "  availability_url str   Hugging Face / GitHub / other hosted URL (optional)\n"
            "  paper_title, domain, role, source_dataset, main_tasks, languages  (all optional)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input-jsonl",
        default="",
        help="Path to input JSONL (see schema above). Required unless --source acl is used.",
    )
    parser.add_argument(
        "--source",
        choices=["input", "acl"],
        default="input",
        help="input: use --input-jsonl (default); acl: load from ACL prior-support JSONL via --acl-jsonl.",
    )
    parser.add_argument(
        "--acl-jsonl",
        default="",
        help="ACL benchmark JSONL when --source acl.",
    )
    parser.add_argument(
        "--acl-require-released",
        action="store_true",
        help="With --source acl, only rows with availability.release_status=released.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Max datasets to evaluate (0 = no cap).",
    )
    parser.add_argument(
        "--only-hf-or-github",
        action="store_true",
        help="Only datasets whose availability_url is a Hugging Face or GitHub link.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic-basis",
        "--synthetic-mode",
        dest="synthetic_basis",
        choices=["actual", "metadata", "name_only"],
        default="actual",
        help="actual: from hosted dataset evidence; metadata/name_only: no dataset fetch.",
    )
    parser.add_argument(
        "--no-hf-search",
        action="store_true",
        help="Do not search Hugging Face by dataset name when availability_url is missing.",
    )
    parser.add_argument("--max-sample-rows", type=int, default=3, help="Sample rows to pull from HF datasets.")
    parser.add_argument(
        "--evidence-cache-dir",
        default="",
        help="Cache fetched dataset evidence JSON (default: <output-dir>/evidence_cache).",
    )
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "gemini/gemini-2.5-flash"))
    parser.add_argument(
        "--vertex",
        action="store_true",
        help="Use Vertex AI Gemini via LiteLLM (model vertex_ai/gemini-2.5-flash). "
        "Set VERTEXAI_PROJECT or GOOGLE_CLOUD_PROJECT; optional VERTEXAI_LOCATION (default us-central1); "
        "use gcloud auth application-default login or GOOGLE_APPLICATION_CREDENTIALS.",
    )
    parser.add_argument("--high-threshold", type=float, default=0.55)
    parser.add_argument("--low-threshold", type=float, default=0.35)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-llm", action="store_true", help="Use template synthetic text (no API calls).")
    args = parser.parse_args()

    if args.vertex:
        args.model = "vertex_ai/gemini-2.5-flash"
    configure_vertex_for_litellm(args.model)

    if args.source == "acl":
        if not args.acl_jsonl:
            raise SystemExit("--source acl requires --acl-jsonl <path>.")
        rows = load_introduced_from_acl_jsonl(args.acl_jsonl, require_released=args.acl_require_released)
    else:
        if not args.input_jsonl:
            raise SystemExit(
                "Provide --input-jsonl <path> (or use --source acl --acl-jsonl <path>).\n\n"
                "Each JSONL line needs at minimum: paper_id, dataset_name, author_acus."
            )
        rows = load_introduced_from_jsonl(args.input_jsonl)

    if args.only_hf_or_github:
        before = len(rows)
        rows = filter_hf_or_github_rows(rows)
        print(f"Filtered to {len(rows)}/{before} datasets with Hugging Face or GitHub availability_url.")

    limit = args.limit if args.limit > 0 else None
    rows = apply_row_limit(rows, limit, args.seed)
    if limit:
        print(f"Using {len(rows)} datasets after --limit {limit}.")
    if not rows:
        raise SystemExit(
            f"No datasets found (source={args.source}). "
            "Check that your input file exists and has valid records."
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.evidence_cache_dir) if args.evidence_cache_dir else out_dir / "evidence_cache"

    evidence_by_key: Dict[str, DatasetEvidence] = {}
    if args.synthetic_basis == "actual":
        print(f"Fetching dataset evidence (cache: {cache_dir})...")
        evidence_by_key = gather_evidence_for_rows(
            rows,
            search_hf_if_missing=not args.no_hf_search,
            max_sample_rows=args.max_sample_rows,
            cache_dir=cache_dir,
        )
        ok = sum(1 for e in evidence_by_key.values() if e.ok)
        print(f"  Evidence retrieved for {ok}/{len(rows)} datasets.")

    if args.skip_llm:
        synthetic_by_key = {
            f"{r.paper_id}::{r.dataset_name}": template_synthetic_description(
                r, args.synthetic_basis, evidence_by_key.get(f"{r.paper_id}::{r.dataset_name}")
            )
            for r in rows
        }
    else:
        print(f"Generating synthetic descriptions with model={args.model}...")
        synthetic_by_key = generate_synthetic_descriptions(
            rows, args.synthetic_basis, args.model, evidence_by_key
        )

    model = load_sentence_model()
    results: List[Dict] = []
    for row in rows:
        key = f"{row.paper_id}::{row.dataset_name}"
        synthetic = synthetic_by_key[key]
        metrics = compare_descriptions(
            row.author_text,
            row.author_acus,
            synthetic,
            model,
            high_threshold=args.high_threshold,
            low_threshold=args.low_threshold,
        )
        evidence = evidence_by_key.get(key)
        results.append(
            {
                "paper_id": row.paper_id,
                "paper_title": row.paper_title,
                "dataset_name": row.dataset_name,
                "domain": row.domain,
                "role": row.role,
                "source_dataset": row.source_dataset,
                "availability_url": row.availability_url,
                "synthetic_basis": args.synthetic_basis,
                "dataset_evidence_sources": evidence.sources if evidence else [],
                "hf_dataset_id": evidence.hf_dataset_id if evidence else None,
                "dataset_evidence_ok": evidence.ok if evidence else False,
                "dataset_evidence_errors": evidence.errors if evidence else [],
                "dataset_evidence_preview": (evidence.text[:500] if evidence and evidence.text else ""),
                "author_text": row.author_text,
                "author_acus": row.author_acus,
                "synthetic_description": synthetic.description,
                "synthetic_key_claims": synthetic.key_claims,
                **metrics.__dict__,
            }
        )
    per_dataset_path = out_dir / "per_dataset.jsonl"
    with open(per_dataset_path, "w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = summarize_metrics(results)
    notes = build_summary_notes(summary, args.high_threshold, args.low_threshold)
    report = {
        "config": {
            "source": args.source,
            "input_jsonl": args.input_jsonl,
            "acl_jsonl": args.acl_jsonl,
            "acl_require_released": args.acl_require_released,
            "limit": limit,
            "only_hf_or_github": args.only_hf_or_github,
            "seed": args.seed,
            "synthetic_basis": args.synthetic_basis,
            "no_hf_search": args.no_hf_search,
            "max_sample_rows": args.max_sample_rows,
            "evidence_cache_dir": str(cache_dir),
            "model": args.model,
            "vertex": args.vertex,
            "high_threshold": args.high_threshold,
            "low_threshold": args.low_threshold,
            "skip_llm": args.skip_llm,
        },
        "aggregate_metrics": summary,
        "summary_notes": notes,
        "per_dataset_path": str(per_dataset_path),
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
