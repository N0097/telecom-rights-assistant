# Telecom Rights Assistant (India) - RAG chatbot

Answers questions about Indian mobile-user rights (number portability, spam/DND, complaints and appeals,
service quality and outages, tariffs, recharges, roaming, data, caller tunes, bills, SIM limits, lost phones,
prepaid/postpaid rules), **only** from 52 TRAI, DoT and trusted reference documents (including ~70 official TRAI FAQ answers).
Every answer shows its sources; questions the data cannot support are declined.

Pipeline: heading-aware chunking (800/150) -> MiniLM-L6 embeddings in FAISS + TF-IDF keyword index ->
LLM query rewriting (any language -> English) -> dense MiniLM retrieval (hybrid/TF-IDF kept for comparison) -> 3 decline gates -> Groq (gpt-oss-120b, Gemini as backup) answer with [n] citations
-> citation and figure checks. The app's **Evaluation** page runs the 75-question test set live.

## Run it on your Mac (10 minutes)

```bash
cd telecom-rag-bot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then edit .env and paste ONE key (free: aistudio.google.com or console.groq.com)
python build_index.py           # chunk + embed + store (first run downloads the ~90 MB embedding model)
streamlit run app.py
```

No key? The app still runs in retrieval-only mode (shows the matching passages, no written answer).

## Deploy for the "Working Chatbot Link" (Streamlit Community Cloud, free)

1. Create a GitHub account/repo (public), upload this whole folder (`.env` is ignored by `.gitignore`; never upload keys).
2. Go to https://share.streamlit.io -> sign in with GitHub -> **Create app** -> pick the repo, branch `main`, main file `app.py`.
3. **Advanced settings**: Python 3.12. **Secrets**, paste:  `GEMINI_API_KEY = "your-key"`   (or `GROQ_API_KEY = "..."`).
4. Deploy. First start takes 1-3 minutes (installs packages, downloads the embedding model, builds the index).
5. Open the `*.streamlit.app` link, ask 3 questions, then submit that link on Coach LMS.

Live app: https://telecom-rights-assistant.streamlit.app . Free-tier apps sleep when idle: open the link ~10 minutes before presenting.

## Project layout

| Path | What it does |
|---|---|
| `data/docs/*.md` | The dataset: 52 documents (14 official FAQ pages, rules and regulations, safety and fraud guides, technology explainers), URL + date + source type in each file's header |
| `data/raw/` | Drop extra PDFs/.txt here (e.g. full TRAI regulations); they are indexed automatically |
| `rag/ingest.py` | Load docs, split by heading, chunk (800 chars, 150 overlap) |
| `rag/embeddings.py` | all-MiniLM-L6-v2 embeddings (fastembed/ONNX) |
| `rag/vectorstore.py` | FAISS exact cosine search, saved to `index/` |
| `rag/prompts.py` | Prompt v1 -> v2 -> final (the iteration to show) |
| `rag/llm.py` | Groq / Gemini / OpenAI client (Groq first, automatic fallback) |
| `rag/pipeline.py` | retrieve -> decline gate -> generate -> citation + number checks |
| `app.py` | Streamlit UI |
| `eval/` | 75-question test set + metrics (also runnable from the app's Evaluation page) |

## Evaluate (these produce YOUR real numbers for the slides)

```bash
python -m eval.run_eval --scores                 # retrieval accuracy + best decline threshold
python -m eval.run_eval --ablate                 # chunk size / overlap / top-k comparison
python -m eval.run_eval --llm --prompt v1 --sleep 4
python -m eval.run_eval --llm --prompt v2 --sleep 4
python -m eval.run_eval --llm --prompt final --sleep 4
```
Results are saved in `eval/results/`. If `--scores` recommends a threshold, put `MIN_SCORE=0.xx` in `.env`.
