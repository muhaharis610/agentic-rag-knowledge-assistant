# Agentic RAG Knowledge Assistant

A self-correcting document question answering system built with LangGraph, LangChain and Gemini. Instead of answering from the first search results, the agent grades the evidence it retrieved, rewrites the query when the evidence is weak, and only then writes an answer with source and page citations. When the documents do not contain the answer, it says so plainly instead of guessing.

![Architecture](assets/architecture.png)

## Why an agent, not plain RAG

Plain RAG retrieves once and answers, even when the retrieved chunks miss the question. This system adds a control loop:

1. **Retrieve** with hybrid search, BM25 for exact keywords and Gemini embeddings with NumPy cosine similarity for meaning, fused with Reciprocal Rank Fusion.
2. **Grade** the retrieved chunks with Gemini. The grader returns a structured relevant yes or no decision with a short reason. Partial evidence counts as relevant.
3. **Rewrite** the search query with Gemini when grading fails, then retrieve again. Maximum 2 retries.
4. **Generate** a cited answer only from the graded chunks. Every factual claim ends with a citation in the form `[source file name, page number]`. If the chunks cover only part of the question, the answer covers that part and states clearly what the documents do not cover.
5. **Refuse** cleanly when no relevant chunks are found after the retries. The refusal path does not call the language model, so a refusal can never turn into a guessed answer.

The Gradio interface shows the full agent trace next to the answer: the node path, retry count, grader reason and final search query. You can watch the self-correction happen.

## Documents

The knowledge base is three public documents, 132 pages and 473 chunks in total:

| Document | Pages |
| --- | --- |
| IRS Publication 583, Starting a Business and Keeping Records | 28 |
| NIST AI 600-1, Generative AI Profile | 64 |
| OSHA 3885, Recommended Practices for Safety and Health Programs | 40 |

PDF files stay local and out of version control. `data/sample_pdfs/SOURCES.md` lists the sources.

## Verified behaviour

Tested on the documents above:

- "What risks does confabulation create, and how can organisations reduce them?" The first search failed grading, the agent rewrote the query, and the second search produced a cited answer from NIST AI 600-1 pages 10, 51 and 44. Retries: 1.
- "How should workers be involved in hazard identification, and why does worker participation matter?" Cited answer from OSHA 3885 pages 17 and 15. Retries: 0.
- "How long should a business keep employment tax records, and why?" The answer gave the 4 year rule from IRS Publication 583 page 16 and stated plainly that the document does not give the reason. No invented explanation.
- "What is the capital of France?" Two rewrites, retries: 2, then a clean refusal with no citations. The model knows the answer, the system does not let it use outside knowledge.

## Tech stack

- LangGraph `StateGraph` for the agent control loop
- LangChain text splitter for chunking with source and page metadata
- `langchain-google-genai` for Gemini chat and embeddings
- BM25 (`rank-bm25`) plus NumPy cosine similarity, fused with Reciprocal Rank Fusion
- `pypdf` for document loading
- Gradio for the interface

Chunking uses a chunk size of 1000 with 200 overlap. Embeddings are built in batches of 80 with pauses to respect free tier quota, then saved to a local index under `data/index`.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own Gemini API key:

```text
GOOGLE_API_KEY=your_key_here
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
```

Place the three PDFs listed in `data/sample_pdfs/SOURCES.md` into `data/sample_pdfs`, then run:

```powershell
python app.py
```

Open the local URL printed in the terminal, usually `http://127.0.0.1:7860`. The first run builds the embedding index, which takes a few minutes on the free tier. Later runs load the saved index.

To test the agent in the terminal instead of the interface:

```powershell
python test_agent.py
```

## Project structure

```text
app.py                  Gradio interface with answer, citations and agent trace
src/agent.py            LangGraph agent: retrieve, grader, rewrite, generate
src/retriever.py        Hybrid BM25 and embedding retrieval
src/ingestion.py        PDF loading and chunking with page metadata
test_agent.py           Terminal test, one in-document and one out-of-document question
data/sample_pdfs/       Local PDFs, sources listed in SOURCES.md
data/index/             Saved embedding index, generated locally
```

## Design notes

- The grader accepts partial evidence. Rejecting a chunk set because it does not answer every part of a question caused correct refusals to become wrong ones, so relevance means the chunks help answer at least part of the question.
- The generate step mirrors that rule. It answers as much as the chunks support and names the uncovered part in one line, rather than refusing the whole question.
- Gemini responses through `langchain-google-genai` can arrive as a list of text blocks instead of a plain string. A small `extract_text` helper normalises both forms before JSON parsing or query rewriting.
- No API key, index or virtual environment is committed. `.gitignore` covers `.env`, `data/index`, `.venv` and the local PDFs.
