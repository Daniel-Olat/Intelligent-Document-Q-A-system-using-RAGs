# Intelligent Document Q&A

A Streamlit app that uses a RAG-style flow with the Google Gemini API to generate multiple-choice questions from uploaded documents, score answers, and show corrections.

## Features

- Upload PDF, DOCX, TXT, or Markdown documents.
- Optionally focus question generation on a section/topic prompt.
- Uses chunking, Gemini embeddings, and similarity matching for focused retrieval.
- Generates MCQs with four options and one correct answer.
- Lets users answer questions, submit, view score, and read corrections.
- Supports generating again in the same tab or opening a new quiz tab.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your Gemini API key:

```bash
set GEMINI_API_KEY=your_api_key_here
```

PowerShell:

```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

You can also paste the key into the app sidebar.

## Run

```bash
streamlit run app.py
```

## Architecture

```text
Streamlit UI
  -> upload document
  -> optional section/topic prompt + question count
  -> document text extraction
  -> chunking
  -> Gemini embeddings
  -> similarity matching for selected section/topic
  -> Gemini prompt template for MCQ generation
  -> user option selection
  -> local answer verification
  -> score + corrections
  -> regenerate in current tab or create a new quiz tab
```

## Notes

- If no section/topic prompt is provided, the app uses the beginning of the whole document context for generation.
- Keep uploaded documents within Gemini free-tier limits. For very large documents, use a narrower section prompt.
