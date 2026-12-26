# AI Resume Screener — RAG

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-00599C?style=for-the-badge&logo=meta&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Groq](https://img.shields.io/badge/Groq-F55036?style=for-the-badge&logo=groq&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

An AI-powered resume screening system that uses Retrieval-Augmented Generation (RAG) to analyze candidate resumes against job descriptions and generate context-aware candidate assessments grounded in retrieved resume information.

---

## Overview

Screening resumes against job requirements is a time-consuming process that requires identifying relevant skills, qualifications, professional experience, and projects from candidate profiles.

**AI Resume Screener — RAG** applies Large Language Models (LLMs) and semantic retrieval to streamline the initial screening process.

The application processes resume documents, converts extracted content into vector embeddings, retrieves relevant information based on job requirements, and provides the retrieved context to an LLM for candidate assessment.

By grounding AI-generated responses in actual resume content, the system aims to improve the relevance, transparency, and reliability of automated candidate evaluations.

## Core Features

- **Resume Processing:** Extract and preprocess textual information from uploaded resume documents.
- **Text Chunking:** Divide extracted content into smaller segments suitable for semantic retrieval.
- **Semantic Embeddings:** Generate vector representations of resume content using Sentence Transformers.
- **Vector Search:** Store and retrieve relevant resume information using FAISS.
- **Job Description Matching:** Identify resume information relevant to specific job requirements.
- **RAG Pipeline:** Combine semantic retrieval with LLM-based generation to produce context-aware assessments.
- **Candidate Evaluation:** Generate structured evaluations based on retrieved resume evidence.
- **Cross-Encoder Reranking:** Improve candidate relevance by refining the ordering of retrieved results.
- **Relevance Filtering:** Apply relevance-based filtering to improve retrieval quality.
- **Automated Evaluation:** Benchmark retrieval, ranking, and LLM grounding using a graded resume dataset.
- **REST API:** Expose application functionality through FastAPI.
- **Containerization:** Support reproducible application deployment using Docker.

## System Architecture

The application follows a modular Retrieval-Augmented Generation architecture.

```text
             Resume + Job Description
                       |
                       v
              Document Processing
                       |
                       v
                Text Extraction
                       |
                       v
                 Text Cleaning
                       |
                       v
               Document Chunking
                       |
                       v
              Embedding Generation
                       |
                       v
                FAISS Vector Store
                       |
                       v
                Semantic Retrieval
                       |
                       v
                Context Reranking
                       |
                       v
                 Prompt Assembly
                       |
                       v
                  LLM Inference
                       |
                       v
               Candidate Assessment
```

### Architecture Components

| Component | Description |
|---|---|
| Document Loader | Loads and extracts content from resume documents. |
| Text Cleaner | Removes unnecessary formatting and normalizes extracted text. |
| Chunker | Splits documents into smaller retrieval-friendly segments. |
| Embedding Model | Converts text segments into numerical vector representations. |
| Vector Store | Stores embeddings and supports similarity-based retrieval. |
| Retriever | Identifies relevant resume information using semantic similarity. |
| Reranker | Refines retrieved results based on relevance. |
| Prompt Manager | Constructs context-aware prompts for the LLM. |
| LLM Pipeline | Generates candidate assessments using retrieved context. |
| Evaluator | Evaluates retrieval and screening quality. |

## RAG Workflow

1. **Input:** Provide candidate resumes and the corresponding job description.
2. **Document Loading:** Extract textual content from resume documents.
3. **Preprocessing:** Clean and normalize the extracted information.
4. **Chunking:** Divide resume content into manageable text segments.
5. **Embedding Generation:** Convert text chunks into semantic embeddings.
6. **Indexing:** Store embeddings in the FAISS vector store.
7. **Retrieval:** Retrieve resume segments relevant to job requirements.
8. **Context Refinement:** Rerank and filter retrieved information before passing it to the language model.
9. **Generation:** Provide the retrieved context and job requirements to the LLM.
10. **Assessment:** Generate a structured candidate evaluation grounded in the available resume evidence.

## Evaluation & Benchmarking

To measure retrieval effectiveness, ranking quality, and LLM grounding, the project includes an automated evaluation harness located in `evals/`.

The evaluation suite uses `evals/run_evals.py` and a graded dataset of **30 resumes**, categorized into:

- 6 Strong AI/ML candidates
- 6 Partially relevant technical candidates
- 18 Weak or irrelevant candidates

The benchmark evaluates the retrieval pipeline, Cross-Encoder reranking performance, and the faithfulness of LLM-generated assessments.

### Benchmark Results

| Stage | Metric | Score | What It Measures |
|---|---|---:|---|
| FAISS Retrieval (`all-MiniLM-L6-v2`) | Recall@10 | **100.00%** | Retrieval of all strong-fit candidates within the top 10 results. |
| FAISS Retrieval (`all-MiniLM-L6-v2`) | Recall@15 | **100.00%** | Retrieval of all strong-fit candidates within the top 15 results. |
| Pre-Rerank Ordering | NDCG@6 | **0.8501** | Ranking quality of the top 6 candidates before reranking. |
| Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2`) | NDCG@6 | **0.9281** | Improved top-6 candidate ordering. |
| Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2`) | NDCG@12 | **0.9930** | Ranking quality across the top 12 candidates. |
| LLM Evaluator (LLM-as-a-Judge Audit) | Faithfulness | **100% (3/3)** | No hallucinated skills or ungrounded confirmed claims in the audited samples. |

### Key Observations

- FAISS retrieval achieved 100% Recall@10 and Recall@15 on the benchmark dataset.
- Cross-Encoder reranking improved NDCG@6 from 0.8501 to 0.9281, representing approximately **9.2% relative improvement**.
- NDCG@12 reached 0.9930 after reranking.
- The LLM grounding audit achieved 100% faithfulness across the three evaluated samples.

These results indicate improved ranking quality and promising grounding performance on the benchmark dataset. They should be interpreted within the scope of the dataset and evaluation sample size rather than as guarantees of performance on unseen resumes.

### Running the Evaluation Suite

From the project root directory, execute:

```bash
python -m evals.run_evals
```

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core development |
| FastAPI | Backend API |
| LangChain | RAG pipeline integration |
| Sentence Transformers | Text embedding generation |
| FAISS | Vector indexing and similarity search |
| Hugging Face | Embedding model ecosystem |
| Cross-Encoder | Retrieval result reranking |
| Groq | LLM inference |
| Docker | Application containerization |
| Docker Compose | Container orchestration |

## Project Structure

```text
ai-resume-screener-rag/
│
├── app/
│   ├── loader.py
│   ├── cleaner.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── prompts.py
│   ├── reranker.py
│   ├── pipeline.py
│   └── evaluator.py
│
├── evals/
│   └── run_evals.py
│
├── tests/
├── uploads/
├── vector_store/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or higher
- Git
- Groq API key
- Docker and Docker Compose (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/Noshaba-Fatima/ai-resume-screener-rag.git
cd ai-resume-screener-rag
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep API credentials and sensitive candidate information out of version control.

### 5. Run the Application

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Access the interactive API documentation at:

`http://127.0.0.1:8000/docs`

## Docker Deployment

Build and launch the application:

```bash
docker compose up --build
```

Stop the application:

```bash
docker compose down
```

## Responsible Use and Limitations

- Generated assessments may contain inaccuracies or incomplete interpretations.
- Retrieval quality depends on document extraction, chunking, embedding quality, and retrieval configuration.
- Complex resume layouts may affect text extraction.
- A resume does not necessarily represent a candidate's complete professional capabilities.
- AI-generated assessments should be treated as decision-support information, not final hiring decisions.
- Human review is necessary before making recruitment decisions.
- Candidate documents and personal information must be handled securely.
- The system should be assessed for potential bias before deployment in real recruitment workflows.
- Benchmark results are specific to the evaluated dataset and should not be interpreted as universal performance guarantees.

## Author

**Noshaba Fatima**

- GitHub: [Noshaba-Fatima](https://github.com/Noshaba-Fatima)
- Portfolio: [Personal Portfolio](https://noshaba-fatima.github.io/)

## Repository

[AI Resume Screener — RAG](https://github.com/Noshaba-Fatima/ai-resume-screener-rag)