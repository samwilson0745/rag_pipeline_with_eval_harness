# RAG Pipeline with Eval Harness

A production-style Retrieval Augmented Generation (RAG) pipeline built entirely on local LLMs with a custom automated eval harness that measures answer quality across three metrics.

No OpenAI API key needed. Runs fully offline using Ollama.

---

## What it does

Takes a corpus of research papers, indexes them into a vector database, and answers questions by retrieving the most relevant passages and generating a grounded answer — every claim traceable back to a source page.

Built on 3 Arxiv papers: **Attention Is All You Need**, **BERT**, and the original **RAG paper**.

---

## Architecture

```
User question
      │
      ▼
┌─────────────────┐
│  HyDE Rewriter  │  phi generates a hypothetical answer to improve retrieval
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────┐
│        Hybrid Retriever         │
│  Dense (Qdrant) + BM25 → RRF   │  best of semantic + keyword search
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│       Grounded Generator        │  phi answers ONLY from retrieved chunks
└────────────────┬────────────────┘
                 │
                 ▼
    JSON: answer + sources + latency
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | phi (local, via Ollama) |
| Embeddings | nomic-embed-text (local, via Ollama) |
| Vector store | Qdrant |
| Retrieval | Hybrid: dense + BM25 + Reciprocal Rank Fusion |
| API | FastAPI |
| Eval | Custom harness (no external eval dependency) |

---

## Project Structure

```
rag_pipeline_with_eval_harness/
├── app/
│   ├── core/
│   │   ├── loader.py        # PDF ingestion
│   │   ├── chunker.py       # Recursive character splitting
│   │   ├── embedder.py      # nomic-embed-text via Ollama
│   │   ├── vectorstore.py   # Qdrant upsert + search
│   │   ├── rewriter.py      # HyDE query rewriting
│   │   ├── retriever.py     # Hybrid retrieval + RRF
│   │   └── generator.py     # Grounded answer generation
│   ├── main.py              # FastAPI app
│   └── eval.py              # Eval harness
├── data/
│   └── papers/              # PDF corpus goes here
├── eval_dataset.json        # 20 golden QA pairs
├── eval_results.json        # Latest eval scores
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

---

## Eval Results

Tested on 20 QA pairs across 3 Arxiv papers. Scored on faithfulness, context recall, and answer relevancy.

| Configuration | Faithfulness | Context Recall | Answer Relevancy |
|---|---|---|---|
| Full pipeline (HyDE on) | 0.710 | 0.665 | 0.822 |
| HyDE disabled | 0.562 | 0.636 | 0.749 |
| **Improvement with HyDE** | **+0.148** | **+0.029** | **+0.073** |

### What the metrics measure

**Faithfulness** — what fraction of answer sentences are directly supported by the retrieved chunks. Scores below 1.0 indicate the LLM occasionally adds information from training memory despite the grounding prompt.

**Context Recall** — how much of the ground truth answer is covered by the retrieved chunks. This measures retrieval quality independent of generation.

**Answer Relevancy** — cosine similarity between the question embedding and answer embedding. Measures whether the answer addresses what was actually asked.

---

## Architecture Decision Records

### Why HyDE query rewriting?

Questions and answers occupy different regions of vector space. A question like *"what is the attention mechanism?"* is phrased with uncertainty and ends with a question mark. The chunks in the papers are declarative — *"the attention mechanism computes a weighted sum..."*

HyDE bridges this gap: before retrieval, phi generates a hypothetical answer to the question. That fake answer looks mathematically similar to real document chunks, so cosine similarity scores improve. The data confirms this — faithfulness improved by +0.148 and answer relevancy by +0.073 when HyDE is enabled.

The fake answer doesn't need to be factually correct. It just needs to look like the kind of text that would appear in the papers.

### Why hybrid retrieval over pure dense search?

Dense vector search understands semantic meaning but fails on exact matches. If a user asks about a specific acronym like *"MHA"* or a specific equation, dense search may return semantically related but textually different chunks.

BM25 keyword search has the opposite problem — it finds exact term matches but is blind to synonyms and paraphrasing.

Reciprocal Rank Fusion merges both ranked lists by rewarding chunks that rank highly in both. A chunk scoring in the top 5 of both dense and BM25 gets a higher combined score than one that only appears in one list. This gives more robust retrieval than either approach alone.

---

## Run Locally

### Prerequisites

- [Ollama](https://ollama.com) installed
- Docker installed
- Python 3.11+

### Setup

```bash
# 1. Pull models
ollama pull nomic-embed-text
ollama pull phi

# 2. Clone repo
git clone https://github.com/yourusername/rag-arxiv
cd rag-arxiv

# 3. Create virtual environment
python -m venv env
source env/bin/activate        # Windows: env\Scripts\activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Start Qdrant
docker compose up qdrant -d

# 6. Download corpus
curl -L "https://arxiv.org/pdf/1706.03762" -o data/papers/attention_is_all_you_need.pdf
curl -L "https://arxiv.org/pdf/1810.04805" -o data/papers/bert.pdf
curl -L "https://arxiv.org/pdf/2005.11401" -o data/papers/rag_paper.pdf

# 7. Ingest papers into Qdrant
python -m app.ingest

# 8. Start API
uvicorn app.main:app --reload
```

---

## Query the API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the attention mechanism in transformers?"}'
```

Response:

```json
{
  "answer": "The attention mechanism allows each position in a sequence to attend over all positions in the input sequence, computing a weighted sum of values based on query-key similarities.",
  "sources": [
    "attention_is_all_you_need.pdf p.3",
    "attention_is_all_you_need.pdf p.1",
    "attention_is_all_you_need.pdf p.9"
  ],
  "chunks_used": 5,
  "latency_ms": 20732.7
}
```

Interactive API docs available at `http://localhost:8000/docs`.

---

## Run Eval Harness

```bash
python -m app.eval
```

Output:

```
Running eval on 20 questions...
  [1/20] What is the attention mechanism in transformers?...
  ...
========== EVAL RESULTS ==========
Faithfulness:     0.710
Context Recall:   0.665
Answer Relevancy: 0.822
==================================
```

Results saved to `eval_results.json`.

---

## What I'd Do Next

- **Swap phi for GPT-4o-mini** — reduce latency from ~20s to under 2s with minimal cost
- **Fine-tune embeddings** on domain-specific data to improve context recall
- **Query routing** — detect which paper a question is about and restrict retrieval to that source
- **Streaming responses** via Server-Sent Events so the UI feels faster
- **GitHub Actions CI** — run eval harness on every push and fail the build if faithfulness drops below 0.65
- **Chunk size experiment** — test 256 vs 512 vs 1024 token chunks and measure context recall impact

---

## Notes on Latency

Current latency is ~20 seconds per query because phi runs locally on CPU/Neural Engine. This is expected for a local setup. Swapping to any API-based model (GPT-4o-mini, Claude Haiku) would bring this under 2 seconds. The pipeline architecture is model-agnostic — one line change in `generator.py` and `rewriter.py`.