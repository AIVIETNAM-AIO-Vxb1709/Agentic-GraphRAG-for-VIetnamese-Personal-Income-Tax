# Vietnamese Personal Income Tax Legal QA System

An agentic RAG system for Vietnamese Personal Income Tax (PIT) regulations, built on real legal documents. The system combines hybrid retrieval, a Neo4j legal knowledge graph, LangGraph-based agent reasoning, and evidence-grounded generation to produce citation-backed legal answers.

## Overview

This project is designed as an end-to-end Legal AI system rather than a simple chatbot. It covers the full pipeline from legal document processing to retrieval, graph expansion, answer generation, UI, and evaluation.

The system focuses on Vietnamese PIT and tax administration regulations for the 2025-2026 period.

## Key Highlights

- Processed 19 Vietnamese tax/legal documents into 2,157 structured legal chunks with article, clause, point, effective-date, and metadata fields.
- Generated normalized 1024-dimensional BGE-M3 embeddings for semantic retrieval.
- Extracted 12,411 legal reference relationships between documents, articles, clauses, and chunks.
- Built a Neo4j legal knowledge graph with `Document` and `Chunk` nodes.
- Implemented hybrid retrieval with BGE-M3 vector search, BM25 full-text search, and Reciprocal Rank Fusion.
- Added effective-date filtering to reduce the risk of retrieving expired or not-yet-effective provisions.
- Built a LangGraph agentic workflow for query understanding, scope control, query decomposition, retrieval, graph expansion, sufficiency checking, and answer synthesis.
- Developed a Streamlit interface with legal QA, source document browsing, reasoning traces, and retrieved citations.
- Built an evaluation framework for retrieval quality, citation quality, RAG quality, latency, and token efficiency.

## System Architecture

```mermaid
flowchart LR
    A["Raw Legal Documents<br/>DOCX / TXT"] --> B["Parsing<br/>Legal Structure Extraction"]
    B --> C["Chunking<br/>Article / Clause / Point"]
    C --> D["Embedding<br/>BGE-M3 1024D"]
    C --> E["Relation Extraction<br/>Legal References"]
    D --> F["Neo4j Knowledge Base"]
    E --> F
    F --> G["Hybrid Retrieval<br/>Vector + BM25 + RRF"]
    F --> H["Graph Retrieval<br/>Exact Lookup + 1-Hop Expansion"]
    G --> I["LangGraph Agent"]
    H --> I
    I --> J["Evidence-Grounded Answer<br/>with Legal Citations"]
    J --> K["Streamlit UI"]
```

## Agent Workflow

```mermaid
flowchart TD
    A["User Query"] --> B["Understand Query"]
    B --> C["Scope Control"]
    C --> D["Query Decomposition"]
    D --> E["Tool-Based Retrieval"]
    E --> F["Hybrid Search"]
    E --> G["Exact Citation Lookup"]
    E --> H["1-Hop Graph Expansion"]
    F --> I["Evidence Sufficiency Check"]
    G --> I
    H --> I
    I --> J{"Enough Evidence?"}
    J -- "No" --> E
    J -- "Yes" --> K["Answer Synthesis"]
    K --> L["Citation-Backed Legal Answer"]
```

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Language | Python |
| Agent Workflow | LangGraph |
| Retrieval | BGE-M3, BM25, Reciprocal Rank Fusion |
| Knowledge Graph | Neo4j, Cypher |
| Embeddings | Sentence Transformers, BGE-M3 |
| LLM | Groq LLM API |
| Evaluation | RAGAS, scikit-learn |
| UI | Streamlit |
| Data Format | JSON, JSONL |

## Repository Structure

```text
.
├── app.py                         # Streamlit entry point
├── requirements.txt               # Python dependencies
├── scripts/
│   ├── run_ingestion.py           # Run parsing, chunking, relations, embeddings
│   ├── build_neo4j.py             # Build Neo4j graph database
│   └── run_evaluation.py          # Run evaluation pipeline
├── src/
│   ├── ingestion/                 # Parser, chunker, embedder, relation extractor
│   ├── database/                  # Neo4j client, schema, loader
│   ├── retrieval/                 # Hybrid retrieval and graph retrieval
│   ├── agent/                     # LangGraph agent workflow and tools
│   ├── generation/                # LLM client and prompts
│   ├── evaluation/                # Evaluation metrics and runner
│   └── ui/                        # Streamlit UI components
├── data/
│   ├── catalog/                   # Legal document catalog
│   ├── processed/                 # Structured chunks and relations
│   └── ground_truth/              # Evaluation test cases and results
└── tests/                         # Parser, chunker, embedder tests
```

## Data Pipeline

The ingestion pipeline has four main stages:

1. Parse legal text into structured JSON.
2. Split legal documents into retrieval-friendly chunks.
3. Extract legal references and relationships.
4. Generate BGE-M3 embeddings for semantic search.

Run the full pipeline:

```bash
python scripts/run_ingestion.py --step all
```

Run a single stage:

```bash
python scripts/run_ingestion.py --step parse
python scripts/run_ingestion.py --step chunk
python scripts/run_ingestion.py --step relations
python scripts/run_ingestion.py --step embed
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/AIVIETNAM-AIO-Vxb1709/Agentic-GraphRAG-for-VIetnamese-Personal-Income-Tax.git
cd Agentic-GraphRAG-for-VIetnamese-Personal-Income-Tax
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j
```

## Build the Neo4j Knowledge Graph

Start Neo4j locally, then run:

```bash
python scripts/build_neo4j.py
```

This creates document nodes, chunk nodes, legal relationships, vector indexes, full-text indexes, and metadata indexes.

## Run the Application

```bash
streamlit run app.py
```

The app provides:

- A legal QA chatbot for Vietnamese PIT questions.
- A source document library for browsing original legal texts.
- Retrieved legal citations.
- Agent reasoning traces, including sub-queries and evidence status.

## Evaluation

The evaluation pipeline covers:

- Retrieval quality: `Recall@K`, `MRR`, `nDCG@K`
- Citation quality: `Citation Precision`, `Citation Recall`
- RAG quality: `Faithfulness`, `Answer Relevancy`, `Semantic Correctness`
- System metrics: `Task Success`, `Latency`, `Token Efficiency`

Run evaluation:

```bash
python scripts/run_evaluation.py --phase all
```

Run only the agent/retrieval evaluation phase:

```bash
python scripts/run_evaluation.py --phase 1
```

Run only RAGAS evaluation from saved results:

```bash
python scripts/run_evaluation.py --phase 2
```

Current benchmark results can be summarized here:

| Metric | Score |
| --- | --- |
| Recall@K | 0.4824 |
| MRR | 0.5520 |
| nDCG@K | 0.5789 |
| Faithfulness | 0.8369 |
| Answer Relevancy | 0.8788 |
| Semantic Correctness | 0.8954 |
| Citation Precision | 0.2057 |
| Citation Recall | 0.5386 |
| Task Success | 1.0000 |



## Notes

- `.env`, virtual environments, caches, raw documents, and large generated files should not be committed.
- Raw legal documents and embeddings may be excluded from GitHub to keep the repository lightweight.
- The repository is intended to demonstrate the system design, code structure, retrieval pipeline, agent workflow, and evaluation process.

## Project Role

Personal project. Designed and implemented the full system, including data ingestion, legal parsing, graph modeling, hybrid retrieval, agent workflow, UI, testing, and evaluation.
