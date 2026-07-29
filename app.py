import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from pypdf import PdfReader

try:
    import docx
except ImportError:
    docx = None


GENERATION_MODEL = "gemini-2.0-flash"
EMBEDDING_MODEL = "gemini-embedding-2"
MAX_GENERATION_CONTEXT_CHARS = 12000


@dataclass
class Chunk:
    index: int
    text: str
    embedding: list[float] | None = None


def get_api_key() -> str | None:
    return st.session_state.get("api_key") or os.getenv("GEMINI_API_KEY")


def make_client() -> genai.Client:
    api_key = get_api_key()
    if not api_key:
        raise ValueError("Add your Gemini API key in the sidebar or set GEMINI_API_KEY.")
    return genai.Client(api_key=api_key)


def read_pdf(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(page.strip() for page in pages if page.strip())


def read_docx(uploaded_file) -> str:
    if docx is None:
        raise ValueError("python-docx is not installed. Install requirements.txt and try again.")
    document = docx.Document(uploaded_file)
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph)


def read_text(uploaded_file) -> str:
    raw = uploaded_file.read()
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_document_text(uploaded_file) -> str:
    extension = uploaded_file.name.lower().rsplit(".", 1)[-1]
    if extension == "pdf":
        text = read_pdf(uploaded_file)
    elif extension == "docx":
        text = read_docx(uploaded_file)
    elif extension in {"txt", "md"}:
        text = read_text(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Upload a PDF, DOCX, TXT, or MD file.")

    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        raise ValueError("I could not extract readable text from this document.")
    return cleaned


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 180) -> list[Chunk]:
    words = text.split()
    chunks: list[Chunk] = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(Chunk(index=len(chunks), text=chunk))
        if end == len(words):
            break
        start = max(end - overlap, start + 1)

    return chunks


def normalize_embedding(value: Any) -> list[float]:
    if hasattr(value, "values"):
        return list(value.values)
    if isinstance(value, dict) and "values" in value:
        return list(value["values"])
    return list(value)


def extract_first_embedding(result: Any) -> list[float]:
    embeddings = getattr(result, "embeddings", None)
    if embeddings:
        return normalize_embedding(embeddings[0])

    embedding = getattr(result, "embedding", None)
    if embedding is not None:
        return normalize_embedding(embedding)

    raise ValueError("Gemini did not return an embedding.")


def embed_texts(client: genai.Client, texts: list[str]) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for text in texts:
        result = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
        embeddings.append(extract_first_embedding(result))
    return embeddings


def cosine_similarity(a: list[float], b: list[float]) -> float:
    vector_a = np.array(a, dtype=float)
    vector_b = np.array(b, dtype=float)
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if denominator == 0:
        return 0.0
    return float(np.dot(vector_a, vector_b) / denominator)


def limit_context(text: str, max_chars: int = MAX_GENERATION_CONTEXT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0]


def select_relevant_context(
    client: genai.Client,
    chunks: list[Chunk],
    section_prompt: str,
    max_chunks: int = 5,
) -> str:
    if not section_prompt.strip():
        return limit_context("\n\n".join(chunk.text for chunk in chunks))

    if any(chunk.embedding is None for chunk in chunks):
        embeddings = embed_texts(client, [chunk.text for chunk in chunks])
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

    query_embedding = embed_texts(client, [section_prompt])[0]
    ranked_chunks = sorted(
        chunks,
        key=lambda chunk: cosine_similarity(chunk.embedding or [], query_embedding),
        reverse=True,
    )
    return "\n\n".join(chunk.text for chunk in ranked_chunks[:max_chunks])


def parse_json_response(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def friendly_api_error(exc: Exception) -> str:
    message = str(exc)
    if "429" in message or "RESOURCE_EXHAUSTED" in message or "quota" in message.lower():
        retry_match = re.search(r"retryDelay['\"]?:\s*['\"]?(\d+)s", message)
        retry_text = f" Wait about {retry_match.group(1)} seconds and try again." if retry_match else ""
        return (
            "Gemini quota/rate limit was reached for this API key or project."
            f"{retry_text} You can also use a different Gemini API key/project, enable billing, "
            "request fewer questions, or narrow the section prompt to reduce token usage."
        )
    return message


def generate_questions(
    client: genai.Client,
    context: str,
    section_prompt: str,
    question_count: int,
) -> list[dict[str, Any]]:
    focus = section_prompt.strip() or "the whole provided document context"
    prompt = f"""
Create {question_count} multiple-choice questions from the document context.

Focus area: {focus}

Rules:
- Use only facts supported by the context.
- Each question must have exactly four options.
- Options must be plausible and concise.
- Return JSON only, with this shape:
{{
  "questions": [
    {{
      "question": "Question text",
      "options": ["A", "B", "C", "D"],
      "answer_index": 0,
      "explanation": "Why the correct answer is right"
    }}
  ]
}}

Document context:
{limit_context(context)}
""".strip()

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.35,
        ),
    )
    payload = parse_json_response(response.text or "{}")
    questions = payload.get("questions", [])
    return [sanitize_question(question) for question in questions][:question_count]


def sanitize_question(question: dict[str, Any]) -> dict[str, Any]:
    options = list(question.get("options", []))[:4]
    while len(options) < 4:
        options.append("Not enough information")

    try:
        answer_index = int(question.get("answer_index", 0))
    except (TypeError, ValueError):
        answer_index = 0
    answer_index = max(0, min(answer_index, 3))

    return {
        "id": str(uuid.uuid4()),
        "question": str(question.get("question", "")).strip(),
        "options": [str(option).strip() for option in options],
        "answer_index": answer_index,
        "explanation": str(question.get("explanation", "")).strip(),
    }


def reset_quiz() -> None:
    st.session_state.questions = []
    st.session_state.answers = {}
    st.session_state.submitted = False
    st.session_state.score = None


def start_new_tab() -> None:
    tab_id = str(uuid.uuid4())
    st.session_state.tabs.append({"id": tab_id, "name": f"Quiz {len(st.session_state.tabs) + 1}"})
    st.session_state.active_tab = tab_id
    st.session_state.tab_state[tab_id] = {
        "questions": [],
        "answers": {},
        "submitted": False,
        "score": None,
    }


def ensure_state() -> None:
    if "api_key" not in st.session_state:
        st.session_state.api_key = ""
    if "tabs" not in st.session_state:
        first_tab = str(uuid.uuid4())
        st.session_state.tabs = [{"id": first_tab, "name": "Quiz 1"}]
        st.session_state.active_tab = first_tab
        st.session_state.tab_state = {
            first_tab: {"questions": [], "answers": {}, "submitted": False, "score": None}
        }


def load_active_tab() -> None:
    state = st.session_state.tab_state[st.session_state.active_tab]
    st.session_state.questions = state["questions"]
    st.session_state.answers = state["answers"]
    st.session_state.submitted = state["submitted"]
    st.session_state.score = state["score"]


def save_active_tab() -> None:
    st.session_state.tab_state[st.session_state.active_tab] = {
        "questions": st.session_state.questions,
        "answers": st.session_state.answers,
        "submitted": st.session_state.submitted,
        "score": st.session_state.score,
    }


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Gemini")
        st.text_input(
            "API key",
            type="password",
            key="api_key",
            help="Paste a Gemini API key or set GEMINI_API_KEY in your environment.",
        )
        st.caption("The app uses Gemini for embeddings, retrieval, and question generation.")

        st.divider()
        st.header("Quiz tabs")
        labels = [tab["name"] for tab in st.session_state.tabs]
        ids = [tab["id"] for tab in st.session_state.tabs]
        current_index = ids.index(st.session_state.active_tab)
        selected_label = st.radio("Open quiz", labels, index=current_index)
        st.session_state.active_tab = ids[labels.index(selected_label)]

        if st.button("New quiz tab", use_container_width=True):
            start_new_tab()
            st.rerun()


def render_generation_form() -> None:
    st.subheader("Generate Questions")
    with st.form("question_generation_form"):
        uploaded_file = st.file_uploader("Upload document", type=["pdf", "docx", "txt", "md"])
        section_prompt = st.text_area(
            "Section or topic to focus on",
            placeholder="Example: generate questions only from the methodology section",
        )
        question_count = st.number_input("Number of questions", min_value=1, max_value=25, value=5)
        submitted = st.form_submit_button("Generate MCQs", use_container_width=True)

    if not submitted:
        return

    if uploaded_file is None:
        st.warning("Upload a document first.")
        return

    try:
        client = make_client()
        with st.spinner("Reading, chunking, embedding, retrieving context, and generating MCQs..."):
            text = extract_document_text(uploaded_file)
            chunks = chunk_text(text)
            context = select_relevant_context(client, chunks, section_prompt)
            st.session_state.questions = generate_questions(
                client=client,
                context=context,
                section_prompt=section_prompt,
                question_count=int(question_count),
            )
            st.session_state.answers = {}
            st.session_state.submitted = False
            st.session_state.score = None
            save_active_tab()
    except Exception as exc:
        st.error(f"Could not generate questions: {friendly_api_error(exc)}")


def render_quiz() -> None:
    questions = st.session_state.get("questions", [])
    if not questions:
        st.info("Upload a document and generate MCQs to begin.")
        return

    st.subheader("Answer MCQs")
    for index, question in enumerate(questions, start=1):
        st.markdown(f"**{index}. {question['question']}**")
        answer = st.radio(
            "Choose one answer",
            question["options"],
            key=f"{st.session_state.active_tab}_{question['id']}",
            index=None,
            disabled=st.session_state.submitted,
            label_visibility="collapsed",
        )
        if answer is not None:
            st.session_state.answers[question["id"]] = question["options"].index(answer)

    left, right = st.columns(2)
    with left:
        if st.button("Submit answers", use_container_width=True, disabled=st.session_state.submitted):
            unanswered = len(questions) - len(st.session_state.answers)
            if unanswered:
                st.warning(f"Answer all questions first. {unanswered} left.")
            else:
                correct = sum(
                    st.session_state.answers[question["id"]] == question["answer_index"]
                    for question in questions
                )
                st.session_state.score = correct
                st.session_state.submitted = True
                save_active_tab()
                st.rerun()
    with right:
        if st.button("Generate again in this tab", use_container_width=True):
            reset_quiz()
            save_active_tab()
            st.rerun()


def render_results() -> None:
    if not st.session_state.get("submitted"):
        return

    questions = st.session_state.questions
    score = st.session_state.score or 0
    st.success(f"Score: {score}/{len(questions)}")

    st.subheader("Corrections")
    for index, question in enumerate(questions, start=1):
        selected_index = st.session_state.answers.get(question["id"])
        correct_index = question["answer_index"]
        selected = question["options"][selected_index] if selected_index is not None else "No answer"
        correct = question["options"][correct_index]
        status = "Correct" if selected_index == correct_index else "Incorrect"

        with st.expander(f"{index}. {status}: {question['question']}", expanded=True):
            st.write(f"Your answer: {selected}")
            st.write(f"Correct answer: {correct}")
            if question["explanation"]:
                st.write(f"Correction: {question['explanation']}")


def main() -> None:
    st.set_page_config(page_title="Intelligent Document Q&A", layout="wide")
    ensure_state()
    render_sidebar()
    load_active_tab()

    st.title("Intelligent Document Q&A")
    st.caption("RAG-style MCQ generation, answer checking, scoring, and corrections with Gemini.")

    render_generation_form()
    st.divider()
    render_quiz()
    render_results()
    save_active_tab()


if __name__ == "__main__":
    main()
