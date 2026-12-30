"""Agentic RAG graph: real retrieve, Gemini grader, rewrite and cited generate.
Checkpoint 8 fix: partial relevance grader and partial cited generate.
"""

import json
import os
import re
from typing import TypedDict

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

from src.ingestion import PROJECT_ROOT
from src.retriever import HybridRetriever

load_dotenv(PROJECT_ROOT / ".env")

CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
MAX_RETRIES = 2

_retriever: HybridRetriever | None = None
_llm: ChatGoogleGenerativeAI | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def get_llm() -> ChatGoogleGenerativeAI:
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(model=CHAT_MODEL)
    return _llm


def extract_text(content) -> str:
    """Gemini content can be a string or a list of text blocks. Return clean text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts).strip()
    return str(content).strip()


class AgentState(TypedDict, total=False):
    question: str
    original_question: str
    chunks: list[dict]
    relevant: bool
    grader_reason: str
    retries: int
    answer: str
    citations: list[str]
    trace: list[str]


def retrieve(state: AgentState) -> AgentState:
    docs = get_retriever().search(state["question"], k=4)
    chunks = [
        {
            "text": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "?"),
        }
        for doc in docs
    ]
    return {"chunks": chunks, "trace": state.get("trace", []) + ["retrieve"]}


def grader(state: AgentState) -> AgentState:
    chunks_text = "\n\n".join(
        f"[{i + 1}] {c['source']} page {c['page']}\n{c['text'][:900]}"
        for i, c in enumerate(state.get("chunks", []))
    )
    prompt = f"""You are a strict relevance grader for a document question answering system.

Question: {state['original_question']}

Retrieved chunks:
{chunks_text}

Decide whether the chunks contain information that answers the question fully or partly.
Relevant must be true if at least one chunk helps answer any part of the question, even when the exact complete answer or every condition is not stated.
A partial answer is useful and must not be rejected for being incomplete.
Relevant must be false only when the chunks are wholly unrelated to the question or contain no information that helps answer any part of it.
Merely sharing a broad topic with no bearing on the question is not enough.

Reply with JSON only, in exactly this shape:
{{"relevant": true, "reason": "one short sentence"}}
or
{{"relevant": false, "reason": "one short sentence"}}"""

    response = get_llm().invoke(prompt)
    raw = extract_text(response.content)
    raw = raw.replace("```json", "").replace("```", "").strip()
    relevant = False
    reason = "Grader reply could not be parsed, treating chunks as not relevant."
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            relevant = bool(parsed.get("relevant", False))
            reason = str(parsed.get("reason", reason))
        except json.JSONDecodeError:
            pass
    return {
        "relevant": relevant,
        "grader_reason": reason,
        "trace": state.get("trace", []) + ["grader"],
    }


def rewrite(state: AgentState) -> AgentState:
    prompt = f"""Rewrite this question as a better document search query.
Keep the same meaning. Use clear keywords that are likely to appear in official documents.
Reply with the rewritten query only, no explanation.

Original question: {state['original_question']}
Previous query: {state['question']}
Why the last search failed: {state.get('grader_reason', '')}"""

    response = get_llm().invoke(prompt)
    new_query = extract_text(response.content).splitlines()[0].strip().strip('"') if extract_text(response.content) else ""
    if not new_query:
        new_query = state["question"]
    return {
        "question": new_query,
        "retries": state.get("retries", 0) + 1,
        "trace": state.get("trace", []) + ["rewrite"],
    }


def generate(state: AgentState) -> AgentState:
    # Checkpoint 8 fix: partial cited generate, only from relevant chunks.
    if not state.get("relevant") or not state.get("chunks"):
        # No LLM call here: refusal must never turn into a guessed answer.
        return {
            "answer": "I could not find this in the documents.",
            "citations": [],
            "trace": state.get("trace", []) + ["generate"],
        }

    chunks_text = "\n\n".join(
        f"[{c['source']}, page {c['page']}]\n{c['text'][:1200]}"
        for c in state["chunks"]
    )
    prompt = f"""Answer the question using only the document chunks below.
Rules:
- Use only information that is in the chunks. Do not add outside knowledge.
- Every factual claim must end with a citation in exactly this form: [source file name, page number]
- Copy the source file name and page number exactly as shown above each chunk.
- Keep the answer short and clear, 3 to 6 sentences.
- Answer as much of the question as the chunks support, even if they cover only part of it.
- If part of the question is not covered by the chunks, say so clearly in one final sentence, for example: The documents do not state the exact conditions for the remaining part.
- Do not refuse the whole question when the chunks answer part of it.
- Reply exactly "I could not find this in the documents." only when the chunks contain nothing relevant to the question at all.

Question: {state['original_question']}

Chunks:
{chunks_text}"""

    response = get_llm().invoke(prompt)
    answer = extract_text(response.content)
    if not answer:
        answer = "I could not find this in the documents."

    citations = []
    for chunk in state["chunks"]:
        label = f"{chunk['source']}, page {chunk['page']}"
        if label not in citations and chunk["source"] in answer:
            citations.append(label)

    return {
        "answer": answer,
        "citations": citations,
        "trace": state.get("trace", []) + ["generate"],
    }


def route_after_grader(state: AgentState) -> str:
    if state.get("relevant") or state.get("retries", 0) >= MAX_RETRIES:
        return "generate"
    return "rewrite"


builder = StateGraph(AgentState)
builder.add_node("retrieve", retrieve)
builder.add_node("grader", grader)
builder.add_node("rewrite", rewrite)
builder.add_node("generate", generate)
builder.set_entry_point("retrieve")
builder.add_edge("retrieve", "grader")
builder.add_conditional_edges(
    "grader",
    route_after_grader,
    {"rewrite": "rewrite", "generate": "generate"},
)
builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", END)

graph = builder.compile()


def ask(question: str) -> AgentState:
    return graph.invoke(
        {
            "question": question,
            "original_question": question,
            "chunks": [],
            "relevant": False,
            "grader_reason": "",
            "retries": 0,
            "answer": "",
            "citations": [],
            "trace": [],
        }
    )
