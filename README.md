# NotebookLM_clone# Grounded Studio

Turn your own documents into cited summaries, quizzes, flashcards and podcast-style audio. Every output comes only from the sources you load. If your sources don't contain the answer, the app says so instead of guessing.

Built with Streamlit and Google Gemini (official `google-genai` SDK).

## What it does

| Tab | What you get |
| :--- | :--- |
| **Summary** | An executive overview, key themes and notable details at three depths (Brief, Standard, Detailed), each cited to a page or section with a supporting excerpt. Below it, an **Ask your sources** box answers follow-up questions or refuses when the answer isn't in your material. Export the summary and the Q&A session as Markdown. |
| **Quiz** | 5-10 multiple-choice questions at Easy, Medium or Hard. Live scoring, per-question explanations with the source excerpt, retake, and a downloadable results file. |
| **Flashcards** *(new)* | 6-30 cards in Definitions, Facts & figures or Mixed style. **Study** mode flips cards, tracks "I know this" / "Still learning", and can hide known cards. **Browse all** lists every card. Export to CSV for Anki or Quizlet. |
| **Audio overview** | A two-host conversation built from your documents or from a public YouTube link, with per-turn citations, three voice pairs, an inline player, and MP3 and transcript downloads. |

### Also new in this version

- **Redesigned interface:** a quieter, typography-led layout (Newsreader + IBM Plex Sans), underline tabs, a workspace stats strip (sources, words, reading time, active model), and four accent colours under *Appearance* in the sidebar.
- **Richer source list:** reading time and page/section count per source.
- **Configurable models:** set `GEMINI_MODEL` and `GEMINI_FALLBACK_MODELS` in `.env` so a renamed or retired model never needs a code change.
- **More exports:** quiz results, Q&A session and flashcard deck, in addition to the summary, transcript and audio.

## Setup

**Requirements:** Python 3.10+, a [Gemini API key](https://aistudio.google.com/apikey), and an internet connection (Gemini and the TTS services are online).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file next to `app.py`:

```env
GEMINI_API_KEY=your_key_here

# Optional: override the model list (comma-separated fallbacks)
# GEMINI_MODEL=gemini-3.8-flash
# GEMINI_FALLBACK_MODELS=gemini-3.6-flash,gemini-3.5-flash-lite
```

You can also paste a key into **API and model** in the sidebar at runtime. Never commit `.env` or hardcode keys.

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

> **Check your model names.** The defaults in `app.py` must exist on your Gemini account. If a call fails with HTTP 404, set `GEMINI_MODEL` to a model listed in Google AI Studio.

## How grounding works

- **Closed-world instruction:** one system prompt forbids outside facts, assumptions and invented anecdotes for every feature.
- **Citation anchors:** PDFs are tagged `[Page N]`; TXT, MD, DOCX and pasted text are split into `[Section N]` blocks (about 1,800 characters each) before being sent.
- **Structured output:** responses are validated against Pydantic schemas (`GroundedSummary`, `GroundedQuiz`, `FlashcardDeck`, `AudioOverviewScript`).
- **Deterministic refusal:** when sources fall short, the model sets `sufficient_information=false` and the app shows: *"The provided sources do not contain sufficient information for this."*
- **Known limits:** grounding is enforced by prompting and schema validation. Quotes are requested verbatim but not programmatically verified, so spot-check important citations. Corpora over 450,000 characters are truncated, and the app warns you.

## Architecture

`app.py` is organised into single-responsibility layers:

| Layer | Responsibility |
| :--- | :--- |
| 1. Configuration & prompts | Model settings, presets, themes, system instruction, prompt templates |
| 2. Schemas & models | `SourceDocument` and Pydantic output contracts |
| 3. Document parsing | PDF/DOCX/TXT/MD extraction, cleaning, segmentation, fingerprinting, YouTube URL parsing |
| 4. Gemini agent | Cached client, structured calls, retry with backoff, model failover |
| 5. Audio pipeline | Edge TTS with gTTS fallback, ID3 stripping, transcript-only fallback |
| 6. Exports, theme, UI | Markdown/CSV exporters, CSS injection, session state, tabs |

Changing the loaded sources clears all generated outputs so nothing ever refers to documents that are no longer loaded.

## Project files

```
app.py                          Streamlit application
requirements.txt                Python dependencies
.streamlit/config.toml          Light base theme (matches the custom CSS)
.devcontainer/devcontainer.json GitHub Codespaces / Dev Container setup
```

## Troubleshooting

- **401 / 403:** the API key is missing or invalid. Check `.env` (no quotes or spaces) or try the sidebar override.
- **404 on every model:** the configured model names aren't available to your key. Set `GEMINI_MODEL`.
- **429 / 503:** rate limit or overload. The app retries with backoff and then tries the next model; if it still fails, wait 15-30 seconds.
- **PDF: "No extractable text":** it's likely a scanned image. OCR it first, or paste the text.
- **Encrypted PDF:** upload an unlocked copy.
- **YouTube error:** only public videos work. Private, unlisted, age-restricted and region-locked videos are rejected by Gemini.
- **Audio fails:** both TTS libraries need outbound internet. If both fail, the transcript is still shown and downloadable.
- **Outputs vanished after adding a file:** intentional, see *How grounding works*.

## Security notes

- Keys stay in `.env` or the sidebar field and are never written to disk by the app.
- The dev container disables CORS and XSRF protection **only** so the Codespaces preview works. Remove those flags for any real deployment.
