
from pathlib import Path

import faiss
import gradio as gr
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from document_loader import load_pdf, chunk_documents
from retrieval import search
from rag import generate_answer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_PDF = Path("data/papers/federated_learning.pdf")


# --------------------------------------------------
# 1. Load the embedding model
# --------------------------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(MODEL_NAME)


# --------------------------------------------------
# 2. Build a searchable index from PDF files
# --------------------------------------------------

def build_index_from_files(file_paths):
    """Extract text, create chunks, and build a FAISS index."""

    all_chunks = []

    for file_path in file_paths:
        pages = load_pdf(str(file_path))
        chunks = chunk_documents(pages)

        # Preserve the uploaded filename as the source.
        source_name = Path(file_path).name

        for chunk in chunks:
            chunk["source"] = source_name

        all_chunks.extend(chunks)

    if not all_chunks:
        raise ValueError(
            "No readable text was extracted from the selected PDFs."
        )

    texts = [chunk["text"] for chunk in all_chunks]

    print(f"Creating embeddings for {len(texts)} chunks...")

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, all_chunks


# --------------------------------------------------
# 3. Load the default research paper
# --------------------------------------------------

print("Preparing the default research paper...")

if not DEFAULT_PDF.exists():
    raise FileNotFoundError(
        f"Default research paper not found: {DEFAULT_PDF}"
    )

active_index, active_chunks = build_index_from_files(
    [DEFAULT_PDF]
)

print(f"ResearchPilot ready: {len(active_chunks)} chunks indexed.")


# --------------------------------------------------
# 4. Upload and index research papers
# --------------------------------------------------

def load_uploaded_papers(files):
    """Replace the active collection with uploaded PDFs."""

    global active_index, active_chunks

    if not files:
        raise gr.Error("Please upload at least one PDF.")

    file_paths = [
        file.name if hasattr(file, "name") else str(file)
        for file in files
    ]

    try:
        new_index, new_chunks = build_index_from_files(file_paths)

        # Replace the active collection only after successful indexing.
        active_index = new_index
        active_chunks = new_chunks

        names = sorted({
            chunk["source"] for chunk in active_chunks
        })

        status = (
            "### Papers indexed successfully\n\n"
            + "\n".join(f"- `{name}`" for name in names)
            + f"\n\n**Searchable chunks:** {len(active_chunks)}"
        )

        return status

    except Exception as error:
        raise gr.Error(f"Could not index the PDFs: {error}")


# --------------------------------------------------
# 5. Answer research questions
# --------------------------------------------------

def answer_question(question, history):
    """Retrieve evidence and generate an answer with Qwen."""

    history = list(history or [])

    if not question or not question.strip():
        return "", history, "Enter a question to get started."

    try:
        passages = search(
            query=question.strip(),
            model=embedding_model,
            index=active_index,
            chunks=active_chunks,
            top_k=5,
        )

        if not passages:
            answer = (
                "I couldn't find relevant passages in the indexed papers. "
                "Try rephrasing your question."
            )

            evidence_text = "No relevant passages were retrieved."

        else:
            answer = generate_answer(
                question.strip(),
                passages,
            )

            evidence_parts = [
                "## Retrieved evidence",
                "",
                "These passages were supplied to the language model.",
                "",
            ]

            for i, passage in enumerate(passages, start=1):
                evidence_parts.extend([
                    (
                        f"### {i}. {passage['source']} "
                        f"— page {passage['page']}"
                    ),
                    f"Similarity score: {passage['score']:.3f}",
                    "",
                    passage["text"][:1500],
                    "",
                    "---",
                    "",
                ])

            evidence_text = "\n".join(evidence_parts)

        history.append({
            "role": "user",
            "content": question.strip(),
        })

        history.append({
            "role": "assistant",
            "content": answer,
        })

        return "", history, evidence_text

    except requests.ConnectionError:
        answer = (
            "Cannot connect to Ollama. Check that Ollama is running "
            "and that qwen2.5:3b is available."
        )

    except requests.Timeout:
        answer = (
            "The language model took too long to respond. "
            "Please try again."
        )

    except requests.RequestException as error:
        answer = f"Ollama request failed: {error}"

    except Exception as error:
        answer = f"An error occurred: {error}"

    history.append({
        "role": "user",
        "content": question.strip(),
    })

    history.append({
        "role": "assistant",
        "content": answer,
    })

    return "", history, "See the chat response for the error details."


# --------------------------------------------------
# 6. Build the Gradio interface
# --------------------------------------------------

with gr.Blocks(title="ResearchPilot AI") as demo:

    gr.Markdown(
        """
        # ResearchPilot AI
        ### Your local AI assistant for research papers

        Upload PDFs, ask questions, and inspect the evidence
        used to generate answers.
        """
    )

    with gr.Row():

        # Left panel: paper library
        with gr.Column(scale=1):

            gr.Markdown("## Research library")

            pdf_upload = gr.File(
                label="Upload research PDFs",
                file_count="multiple",
                file_types=[".pdf"],
                type="filepath",
            )

            index_button = gr.Button(
                "Index uploaded papers",
                variant="primary",
            )

            index_status = gr.Markdown(
                f"**Default paper:** `{DEFAULT_PDF.name}`\n\n"
                f"**Indexed chunks:** {len(active_chunks)}"
            )

            gr.Markdown(
                """
                ### How to use

                1. Upload one or more PDFs.
                2. Click **Index uploaded papers**.
                3. Ask a question in the chat.
                4. Expand the evidence panel to inspect sources.

                Indexing a new collection replaces the current collection.
                """
            )

        # Right panel: chat
        with gr.Column(scale=2):

            chatbot = gr.Chatbot(
                label="Research conversation",
                height=480,
            )

            question_box = gr.Textbox(
                label="Ask your research papers",
                placeholder=(
                    "e.g. How does the FES scheme reduce computation?"
                ),
                lines=2,
            )

            ask_button = gr.Button(
                "Ask ResearchPilot",
                variant="primary",
            )

    with gr.Accordion(
        "Inspect retrieved evidence",
        open=False,
    ):
        evidence_panel = gr.Markdown(
            "Retrieved passages will appear here after you ask a question."
        )

    # Display status after indexing uploaded PDFs.
    index_button.click(
        fn=load_uploaded_papers,
        inputs=[pdf_upload],
        outputs=[index_status],
    )

    # Submit questions using either Enter or the button.
    question_box.submit(
        fn=answer_question,
        inputs=[question_box, chatbot],
        outputs=[question_box, chatbot, evidence_panel],
    )

    ask_button.click(
        fn=answer_question,
        inputs=[question_box, chatbot],
        outputs=[question_box, chatbot, evidence_panel],
    )


# --------------------------------------------------
# 7. Launch the app
# --------------------------------------------------

if __name__ == "__main__":
    demo.launch()
