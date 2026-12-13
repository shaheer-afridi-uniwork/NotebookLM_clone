# Lumen Studio

A source-grounded AI research assistant built with Streamlit and the Gemini API. Upload your own documents, then ask questions, generate summaries, take quizzes, study with flashcards, and listen to an audio overview. Every answer is built from passages retrieved out of your documents, with citations back to where they came from.

<!-- Add a screenshot or short GIF here: ![Lumen Studio](docs/screenshot.png) -->

## Features

- **Notebooks:** keep separate workspaces for different subjects or courses. Each notebook stores its own sources, chat history and study material.
- **Multi-format sources:** upload PDF, DOCX, TXT or Markdown files, or paste text directly. Duplicates are detected and skipped.
- **Grounded Q&A:** questions are answered only from the most relevant passages in your documents, with `[S1]`, `[S2]` citations and a "Sources used" panel.
- **Source scoping:** limit a question to one or more specific sources instead of the whole notebook.
- **Summaries:** brief, standard or detailed study summaries, downloadable as Markdown.
- **Quizzes:** multiple-choice quizzes (5 to 10 questions, three difficulty levels) with explanations and a score.
- **Flashcards:** generate decks of 8 to 30 cards, flip through them, mark cards as known or to review, study only the ones you are still learning, and export a deck to CSV for Anki or Quizlet.
- **Audio overview:** a two-host podcast-style script from your sources, convertible to MP3 with `edge-tts`.
- **Local-first storage:** everything is saved as JSON in a local `data/` folder. No database required.

## How it works

1. **Extract:** text is pulled from each file (`pypdf` for PDFs, `python-docx` for Word files).
2. **Chunk:** the text is split into overlapping passages of about 1,100 characters.
3. **Embed:** each passage is embedded with `gemini-embedding-001` and stored in the notebook file.
4. **Retrieve:** a question is embedded too, and the six most similar passages are found with cosine similarity (NumPy).
5. **Generate:** the passages are sent to a Gemini model with instructions to answer only from them and to cite them.

Summaries, quizzes, flashcards and audio scripts use up to 40 passages sampled evenly across the notebook, so later sources are not ignored.

## Getting started

### Requirements

- Python 3.10 or newer
- Streamlit 1.36 or newer
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### Install

```bash
git clone https://github.com/<your-username>/lumen-studio.git
cd lumen-studio
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` should contain:

```
streamlit
google-genai
numpy
pypdf
python-docx
edge-tts
```

### Run

```bash
export GEMINI_API_KEY="your-key-here"   # Windows PowerShell: $env:GEMINI_API_KEY="your-key-here"
streamlit run app.py
```

You can also skip the environment variable and paste the key into the sidebar.

## Project structure

```
lumen-studio/
├── app.py                 # The whole application
├── requirements.txt
├── .streamlit/
│   └── config.toml        # Dark theme and colors the design is built around
├── data/                  # Created at runtime: notebooks and uploads (not committed)
└── README.md
```

## Configuration

Settings live at the top of `app.py`:

| Setting | Purpose |
| --- | --- |
| `APP_NAME` | The name shown in the sidebar, hero and page title |
| `DEFAULT_MODEL` | Gemini model used for answers, summaries, quizzes and flashcards |
| `EMBED_MODEL` | Gemini embedding model used for retrieval |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | How documents are split into passages |

If generation fails with a "model not found" error, set `DEFAULT_MODEL` to a model name available to your API key.

## Privacy and safety

- Your documents and chat history stay in the local `data/` folder. The text of your passages and questions is sent to the Gemini API to produce embeddings and answers.
- Never commit your API key. Add this to `.gitignore` so your notebooks and local files are not published either:

```
data/
.venv/
__pycache__/
.env
```

## Limitations

- **Storage:** embeddings are stored inside each notebook's JSON file, so notebooks with many large documents will load slowly. A vector store such as FAISS or Chroma would be the natural upgrade.
- **Scanned PDFs:** there is no OCR, so image-only PDFs produce no text.
- **No streaming:** answers appear once fully generated.
- **Single user:** the app is designed for local, single-user use and has no authentication.
- **AI output can be wrong.** Check important claims against the original sources using the citations.

## Roadmap ideas

- Replace JSON embedding storage with a proper vector database
- OCR support for scanned documents
- Streaming answers
- Spaced-repetition scheduling for flashcards
- Per-passage citation previews that show the exact source text

## Author

Built by Shaheer Afridi ([@shaheer-afridi-ds](https://github.com/shaheer-afridi-ds)).

## License

Add a license before publishing (MIT is a common choice for portfolio projects) and describe it here.
