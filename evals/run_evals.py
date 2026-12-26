import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from app.rag.embeddings import EmbeddingGenerator
from app.rag.evaluator import Evaluator
from app.rag.loader import load_pdf
from app.rag.reranker import Reranker
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.schemas.evaluation import ResumeEvaluation

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Job Description & Content-Based Relevance Rubrics
# ---------------------------------------------------------------------------

SAMPLE_AIML_JD = """
Role: AI/ML Engineer (RAG & Applied NLP)
Requirements:
- Strong proficiency in Python, FastAPI, and building REST APIs.
- Hands-on experience with Retrieval-Augmented Generation (RAG), vector databases (FAISS, ChromaDB), and sentence embeddings.
- Experience fine-tuning or deploying transformer models (Hugging Face, PyTorch/Scikit-learn) and reranking pipelines.
- Familiarity with Docker, Git, and automated evaluation or CI/CD workflows.
"""

STRONG_AIML_KEYWORDS = {
    "rag",
    "retrieval-augmented",
    "faiss",
    "chromadb",
    "langchain",
    "langgraph",
    "hugging face",
    "huggingface",
    "transformer",
    "cross-encoder",
    "sentence-transformers",
    "pytorch",
    "tensorflow",
    "fine-tuning",
    "qlora",
    "vector database",
    "embeddings",
    "nlp",
}

PARTIAL_TECH_KEYWORDS = {
    "python",
    "fastapi",
    "machine learning",
    "scikit-learn",
    "pandas",
    "numpy",
    "sql",
    "docker",
    "rest api",
    "deep learning",
    "data science",
}


def infer_relevance_grade_from_text(text: str) -> Tuple[int, List[str]]:
    """
    Determines ground-truth relevance strictly from resume content:
      2 = Strong AI/ML & RAG Match (>= 2 core AI/ML/RAG terms)
      1 = Partial Tech/Data Match   (>= 1 core AI/ML term OR >= 1 general tech term)
      0 = Weak / Non-AI Match       (0 tech/AI matches)
    """
    lowered = text.lower()
    aiml_matches = sorted(kw for kw in STRONG_AIML_KEYWORDS if kw in lowered)
    tech_matches = sorted(kw for kw in PARTIAL_TECH_KEYWORDS if kw in lowered)

    if len(aiml_matches) >= 2:
        return 2, aiml_matches
    if len(aiml_matches) >= 1 or len(tech_matches) >= 1:
        return 1, aiml_matches + tech_matches
    return 0, []


# ---------------------------------------------------------------------------
# 2. Build Isolated Eval Index & Export Auditable Ground Truth
# ---------------------------------------------------------------------------

def build_eval_retriever(
    resumes_dir: Path,
    embedding_model: EmbeddingGenerator,
    ground_truth_path: Path = Path("evals/ground_truth.json"),
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> Tuple[Retriever, Dict[str, int], Dict[str, List[Document]]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    pdf_files = sorted(resumes_dir.rglob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {resumes_dir.resolve()}")

    all_docs: List[Document] = []
    ground_truth: Dict[str, int] = {}
    ground_truth_audit: Dict[str, dict] = {}
    docs_by_candidate: Dict[str, List[Document]] = {}

    for pdf_path in pdf_files:
        filename = pdf_path.name
        raw_text = load_pdf(str(pdf_path))
        chunks = splitter.split_text(raw_text)

        candidate_docs = [
            Document(
                page_content=chunk,
                metadata={"source": filename, "chunk_id": idx},
            )
            for idx, chunk in enumerate(chunks)
        ]

        grade, matched_terms = infer_relevance_grade_from_text(raw_text)

        all_docs.extend(candidate_docs)
        docs_by_candidate[filename] = candidate_docs
        ground_truth[filename] = grade
        ground_truth_audit[filename] = {
            "grade": grade,
            "matched_keywords": matched_terms,
        }

    ground_truth_path.write_text(json.dumps(ground_truth_audit, indent=2))

    embeddings = embedding_model.embed_documents(all_docs)
    vector_store = VectorStore(embedding_dimension=embeddings.shape[1])
    vector_store.add_documents(documents=all_docs, embeddings=embeddings)

    retriever = Retriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
    )
    return retriever, ground_truth, docs_by_candidate


# ---------------------------------------------------------------------------
# 3. Deterministic Retrieval & Reranking Metrics (Recall@K & NDCG@K)
# ---------------------------------------------------------------------------

def deduplicate_candidates(documents: List[Document]) -> List[str]:
    seen = set()
    ranked_sources: List[str] = []
    for doc in documents:
        source = doc.metadata.get("source")
        if source and source not in seen:
            seen.add(source)
            ranked_sources.append(source)
    return ranked_sources


def compute_recall_at_k(
    ranked_sources: List[str],
    ground_truth: Dict[str, int],
    k: int,
    min_grade: int = 2,
) -> float:
    relevant_set = {
        src for src, grade in ground_truth.items() if grade >= min_grade
    }
    if not relevant_set:
        return 0.0

    retrieved_top_k = set(ranked_sources[:k])
    return len(relevant_set.intersection(retrieved_top_k)) / len(relevant_set)


def compute_ndcg_at_k(
    ranked_sources: List[str],
    ground_truth: Dict[str, int],
    k: int,
) -> float:
    def dcg(scores: List[int]) -> float:
        return sum(
            (2**rel - 1) / math.log2(idx + 2)
            for idx, rel in enumerate(scores[:k])
        )

    actual_rels = [ground_truth.get(src, 0) for src in ranked_sources[:k]]
    ideal_rels = sorted(ground_truth.values(), reverse=True)[:k]

    ideal_dcg = dcg(ideal_rels)
    if ideal_dcg == 0:
        return 0.0
    return dcg(actual_rels) / ideal_dcg


# ---------------------------------------------------------------------------
# 4. LLM-as-a-Judge for Faithfulness & Calibration
# ---------------------------------------------------------------------------

class JudgeVerdict(BaseModel):
    is_faithful: bool = Field(
        description="True ONLY if every confirmed skill and evidence quote actually exists in the resume text."
    )
    hallucinated_claims: List[str] = Field(
        description="Any skills or claims marked 'confirmed' that are NOT supported by the resume text."
    )
    calibration_ok: bool = Field(
        description="True if match_score and recommendation align reasonably with the candidate's actual fit."
    )
    critique: str


def judge_evaluation_faithfulness(
    judge_llm,
    job_description: str,
    resume_chunks: List[Document],
    evaluation: ResumeEvaluation,
) -> JudgeVerdict:
    resume_text = "\n\n".join(doc.page_content for doc in resume_chunks)

    judge_prompt = f"""
You are an impartial QA auditor evaluating an AI Resume Screener's output.
Check whether the screener's JSON evaluation is strictly faithful to the provided Resume Chunks.

JOB DESCRIPTION:
{job_description}

RESUME CHUNKS (GROUND TRUTH SOURCE):
{resume_text}

SCREENER OUTPUT (ResumeEvaluation JSON):
{evaluation.model_dump_json(indent=2)}

Rules:
1. Every item in `relevant_skills`, `strengths`, or `requirements_comparison` with status="confirmed" MUST be explicitly supported by the RESUME CHUNKS.
2. If the screener claims a skill is "confirmed" when it is missing from the resume, set `is_faithful=False` and list it in `hallucinated_claims`.
"""
    structured_judge = judge_llm.with_structured_output(JudgeVerdict)
    return structured_judge.invoke([HumanMessage(content=judge_prompt)])


# ---------------------------------------------------------------------------
# 5. Main Execution Runner
# ---------------------------------------------------------------------------

def main() -> None:
    resumes_dir = Path("evals/data")
    embedding_model = EmbeddingGenerator()
    reranker = Reranker()

    from app.llm import llm
    evaluator = Evaluator(llm=llm)

    print(f"1. Indexing resumes from '{resumes_dir}/' using content-based ground truth...")
    retriever, ground_truth, docs_by_candidate = build_eval_retriever(
        resumes_dir=resumes_dir,
        embedding_model=embedding_model,
    )

    strong_files = sorted(f for f, g in ground_truth.items() if g == 2)
    partial_files = sorted(f for f, g in ground_truth.items() if g == 1)
    weak_files = sorted(f for f, g in ground_truth.items() if g == 0)

    print(
        f"   Indexed {len(ground_truth)} resumes -> "
        f"Strong (2): {len(strong_files)}, Partial (1): {len(partial_files)}, Weak (0): {len(weak_files)}"
    )

    retrieved_chunks = retriever.retrieve(query=SAMPLE_AIML_JD, top_k=45)
    retrieved_candidates = deduplicate_candidates(retrieved_chunks)

    reranked_chunks = reranker.rerank(
        query=SAMPLE_AIML_JD,
        documents=retrieved_chunks,
        top_k=30,
    )
    reranked_candidates = deduplicate_candidates(reranked_chunks)

    recall_10 = compute_recall_at_k(retrieved_candidates, ground_truth, k=10, min_grade=2)
    recall_15 = compute_recall_at_k(retrieved_candidates, ground_truth, k=15, min_grade=2)
    ndcg_6_before = compute_ndcg_at_k(retrieved_candidates, ground_truth, k=6)
    ndcg_6_after = compute_ndcg_at_k(reranked_candidates, ground_truth, k=6)
    ndcg_12_after = compute_ndcg_at_k(reranked_candidates, ground_truth, k=12)

    print("\n=== RETRIEVAL & RERANKING BENCHMARK ===")
    print(f"Vector Recall@10 (Strong Matches): {recall_10:.2%}")
    print(f"Vector Recall@15 (Strong Matches): {recall_15:.2%}")
    print(f"NDCG@6 (Before Reranker):          {ndcg_6_before:.4f}")
    print(f"NDCG@6 (After CrossEncoder):       {ndcg_6_after:.4f}")
    print(f"NDCG@12 (After CrossEncoder):      {ndcg_12_after:.4f}")
    print(f"Top 6 Reranked Candidates:         {reranked_candidates[:6]}")

    sample_files = [
        tier_list[0]
        for tier_list in (strong_files, partial_files, weak_files)
        if tier_list
    ]

    print("\n=== LLM EVALUATION & FAITHFULNESS AUDIT ===")
    results_report = {
        "tier_counts": {
            "strong_2": len(strong_files),
            "partial_1": len(partial_files),
            "weak_0": len(weak_files),
        },
        "retrieval_metrics": {
            "recall_at_10": round(recall_10, 4),
            "recall_at_15": round(recall_15, 4),
            "ndcg_at_6_pre_rerank": round(ndcg_6_before, 4),
            "ndcg_at_6_post_rerank": round(ndcg_6_after, 4),
            "ndcg_at_12_post_rerank": round(ndcg_12_after, 4),
        },
        "candidate_audits": [],
    }

    for idx, fname in enumerate(sample_files):
        if idx > 0:
            time.sleep(2.5)  # Avoid free-tier RPM burst limits between candidates

        print(f"Evaluating {fname} (Grade {ground_truth[fname]})...", flush=True)
        try:
            eval_result = evaluator.evaluate(
                job_description=SAMPLE_AIML_JD,
                documents=docs_by_candidate[fname],
            )
            time.sleep(1.5)
            verdict = judge_evaluation_faithfulness(
                judge_llm=llm,
                job_description=SAMPLE_AIML_JD,
                resume_chunks=docs_by_candidate[fname],
                evaluation=eval_result,
            )

            print(
                f"- {fname} (Grade {ground_truth[fname]}) | Score: {eval_result.match_score}/100 "
                f"({eval_result.assessment} -> {eval_result.recommendation}) | "
                f"Faithful: {verdict.is_faithful}",
                flush=True,
            )
            if verdict.hallucinated_claims:
                print(f"  Hallucinations flagged: {verdict.hallucinated_claims}", flush=True)

            results_report["candidate_audits"].append(
                {
                    "candidate": fname,
                    "expected_grade": ground_truth[fname],
                    "match_score": eval_result.match_score,
                    "assessment": eval_result.assessment,
                    "recommendation": eval_result.recommendation,
                    "is_faithful": verdict.is_faithful,
                    "hallucinated_claims": verdict.hallucinated_claims,
                }
            )
        except Exception as exc:
            print(f"- {fname} | Audit skipped due to API error/timeout: {exc}", flush=True)

    output_path = Path("evals/eval_results.json")
    output_path.write_text(json.dumps(results_report, indent=2))
    print(f"\nSaved ground truth to evals/ground_truth.json and report to {output_path}")


if __name__ == "__main__":
    main()