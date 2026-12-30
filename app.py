"""Checkpoint 7: Gradio UI for the Agentic RAG Knowledge Assistant.

Imports the checkpoint 6 fixed agent from src.agent, including extract_text.
All on-screen text is English.
"""

import gradio as gr

from src.agent import ask

SAMPLE_QUESTIONS = [
    "What is confabulation in generative AI?",
    "What are the core elements of a safety and health program?",
    "What is an EIN?",
    "What is the capital of France?",
]

NODE_LABELS = {
    "retrieve": "Retrieve",
    "grader": "Grader",
    "rewrite": "Rewrite query",
    "generate": "Generate",
}


def format_citations(citations):
    if not citations:
        return "No citations. The agent refused because the documents do not contain this answer."
    return "\n".join(f"- {item}" for item in citations)


def format_trace(result):
    steps = "  →  ".join(NODE_LABELS.get(step, step) for step in result.get("trace", []))
    status = "Relevant chunks found" if result.get("relevant") else "No relevant chunks after retries"
    lines = [
        f"**Path:** {steps}",
        f"**Status:** {status}",
        f"**Retries:** {result.get('retries', 0)} of 2",
        f"**Grader reason:** {result.get('grader_reason', '')}",
        f"**Final search query:** {result.get('question', '')}",
    ]
    return "\n\n".join(lines)


def run_agent(question):
    question = (question or "").strip()
    if not question:
        return (
            question,
            "Please type a question, or choose one of the sample questions.",
            "No citations yet.",
            "The agent trace will appear here after you ask a question.",
        )
    result = ask(question)
    return (
        question,
        result.get("answer", ""),
        format_citations(result.get("citations", [])),
        format_trace(result),
    )


CSS = """
.gradio-container {
    background: #f7f2e7 !important;
    font-family: Inter, ui-sans-serif, system-ui, sans-serif !important;
}
.hero {
    background: linear-gradient(120deg, #0f4c4c 0%, #14707a 62%, #d97706 135%);
    border-radius: 20px;
    color: #ffffff;
    padding: 28px 32px;
    margin-bottom: 18px;
}
.hero h1 { color: #ffffff; font-size: 34px; margin: 0 0 8px 0; }
.hero p { color: #e6f2f2; font-size: 16px; margin: 0; max-width: 760px; }
.stats { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 18px; }
.stat {
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.28);
    border-radius: 14px;
    padding: 10px 16px;
    color: #ffffff;
}
.stat strong { display: block; font-size: 20px; }
.stat span { font-size: 12px; letter-spacing: 0.04em; text-transform: uppercase; }
.card {
    background: #ffffff;
    border: 1px solid #e7dcc8;
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 8px 24px rgba(84, 64, 32, 0.08);
}
.sample-btn button {
    background: #fff7e8 !important;
    border: 1px solid #f0c98a !important;
    color: #7c4a03 !important;
    border-radius: 999px !important;
}
"""

with gr.Blocks(title="Agentic RAG Knowledge Assistant", css=CSS) as demo:
    gr.HTML(
        """
        <div class="hero">
          <h1>Agentic RAG Knowledge Assistant</h1>
          <p>Ask a question. The agent searches the documents, grades what it found,
          rewrites the query when the evidence is weak, and answers only with citations.</p>
          <div class="stats">
            <div class="stat"><strong>3</strong><span>Documents</span></div>
            <div class="stat"><strong>132</strong><span>Pages</span></div>
            <div class="stat"><strong>473</strong><span>Chunks</span></div>
            <div class="stat"><strong>2</strong><span>Max retries</span></div>
          </div>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=5):
            with gr.Group(elem_classes="card"):
                question_box = gr.Textbox(
                    label="Your question",
                    placeholder="Ask something the documents can answer...",
                    lines=3,
                )
                ask_button = gr.Button("Ask the agent", variant="primary")
                gr.Markdown("**Try a sample question**")
                sample_buttons = []
                for sample in SAMPLE_QUESTIONS:
                    sample_buttons.append(
                        gr.Button(sample, elem_classes="sample-btn")
                    )

        with gr.Column(scale=7):
            with gr.Group(elem_classes="card"):
                gr.Markdown("## Answer")
                answer_box = gr.Markdown(
                    "Your cited answer will appear here."
                )
                gr.Markdown("## Citations")
                citations_box = gr.Markdown("No citations yet.")
                gr.Markdown("## Agent trace")
                trace_box = gr.Markdown(
                    "The agent trace will appear here after you ask a question. "
                    "Watch for Retrieve, Grader, Rewrite query and Generate."
                )

    outputs = [question_box, answer_box, citations_box, trace_box]
    ask_button.click(fn=run_agent, inputs=question_box, outputs=outputs)
    question_box.submit(fn=run_agent, inputs=question_box, outputs=outputs)
    for button, sample in zip(sample_buttons, SAMPLE_QUESTIONS):
        button.click(
            fn=lambda q=sample: run_agent(q),
            inputs=None,
            outputs=outputs,
        )

if __name__ == "__main__":
    demo.launch(share=False)
