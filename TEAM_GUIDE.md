# Team guide: understand it, present it, defend it

Live app: https://telecom-rights-assistant.streamlit.app · Code: https://github.com/N0097/telecom-rights-assistant

## 1. RAG in two minutes
A language model alone can invent facts. RAG = **R**etrieve relevant text from YOUR documents first, then make the model **G**enerate an answer using only that text.

OFFLINE (once): 25 documents -> **chunk** (by heading, 800 chars, 150 overlap -> 145 chunks) -> **embed** (each chunk -> 384 numbers with all-MiniLM-L6-v2) -> **store** in a FAISS index.
ONLINE (each question): question (any language) -> **query step** (LLM: is it on-topic? + writes 3 English search queries in the documents' words) -> **retrieve** top-5 chunks by cosine similarity -> if best score < 0.30, **decline** -> else grounded **prompt** -> LLM answers with [1][2] citations, in the user's language, or says INSUFFICIENT_CONTEXT -> we **check** citations and numbers -> show answer + sources.

## 2. Problem and users
- Users: Indian mobile users (students, first-time SIM owners, people porting a number or blocking a stolen phone, elderly/rural users who only need calls and SMS).
- Problem: rules are scattered across TRAI press releases, FAQs and amendments, and they change (spam-report window 3 -> 7 days in Feb 2025; appeal window 30 -> 15 days in Nov 2026). TRAI's own FAQ pages still show the old numbers.
- The bot gives the current rule, cites the document, replies in the user's language, and says "I can't answer that" for anything else (today's prices, operator comparisons, phone troubleshooting).

## 3. Dataset
25 documents, 145 chunks. 14 are TRAI's official consumer FAQ pages (73 Q&As, kept in TRAI's own words); 11 are rule summaries (spam rules 2025/2026, complaint rules 2026, QoS 2024/2026, voice-only vouchers, Sanchar Saathi, CEIR, SIM limits, prepaid deactivation). 19 primary, 3 mixed, 3 secondary (news) - all labelled in each file's header with URL and date.
**Say honestly:** the 11 summaries were drafted with AI help and checked against the links; 3 rely on news reports. QoS penalty amounts and call-drop limits are deliberately NOT in the data, to test refusals.

## 4. Choices and WHY (expect these questions)
| Choice | Why (with our measured numbers) |
|---|---|
| 800 chars, 150 overlap | One rule + its number stay together. Measured: 400 chars missed 1 of 52 questions in the top 4; 800 and 1200 found all 52. |
| Title + section prefix on each chunk | "Rs six and forty-six paisa" means nothing alone; the heading says it is about porting. |
| all-MiniLM-L6-v2, dense only | Free, CPU, no key. Measured: right doc in top 5 for 52/52, MRR 0.921. Hybrid with keywords: 50/52, 0.897; keywords alone 49/52, 0.864. So we kept dense. |
| FAISS exact index | 145 chunks: exact search is instant. |
| Top-k = 5 | Covers two-part answers (old FAQ + new amendment). |
| Query step (LLM rewrite) | Users don't talk like regulations. v2 (no rewrite) wrongly declined "bank loan guys keep calling me" (score 0.26 < 0.30). Final answers it. It also translates Hindi/Tamil/etc. into English queries, which is how an English embedding model handles any language. |
| Score gate 0.30 | Cheap first gate; alone it stops only 3/10 off-topic questions, so the topic check and INSUFFICIENT_CONTEXT do the rest. |
| Temperature 0 | Repeatable answers. |
| Citation + number check | Every [n] must point to a real passage; every figure in the answer must appear in the retrieved text (or its title/date line). |
| Newer-rule-wins in prompt | FAQ says 3 days, 2025 amendment says 7 -> bot gives 7 and names both. |

## 5. Prompt iteration (real runs, Evaluation page, 5 Dec 2026)
| | v1 baseline | v2 grounded | final |
|---|---|---|---|
| Correct (52 answerable) | 50 | 47 | 49 |
| Off-topic declined (10) | 0 | 10 | 10 |
| Wrongly declined | 0 | 2 | 0 |
| Grounded answers | 12/66 | 46/49 | 52/53 |
| API errors (free limit) | 0 | 3 | 2 |
- v1 "looks accurate" but answers everything (wrote a poem when asked) and cites almost nothing.
- v2 refuses off-topic and cites, but turns away 2 real users who wrote in slang.
- final keeps the refusals and fixes the slang. Its 3 misses: 2 API rate-limit errors + 1 DND answer that left out 1909.

## 6. Error analysis (what to say)
1. Slang vs regulatory words -> fixed by the query rewrite.
2. "How do I turn off mobile data?" was declined by the topic check in run 1 -> we named on/off requests as in scope -> answered in run 2.
3. Our own answer key was wrong: TRAI writes "six and forty-six paisa", our key wanted "6.46" (also "seven days"). Fixed the key.
4. Our checker flagged correct answers (ignored the date line; "ten-digit" vs "10-digit"). Fixed the checker.
5. Still open: DND answer left out 1909.
Known limits: test questions written by us; free Gemini model with daily limits (answers came from gemini-flash-lite-latest); snapshot as of 5 Dec 2026; information only, not legal advice.

## 7. 5-minute presentation plan
| Time | Content |
|---|---|
| 0:00-0:40 | Problem + users (3 -> 7 days example) |
| 0:40-1:10 | Dataset: 25 docs, 145 chunks, sources labelled |
| 1:10-2:00 | Pipeline + 2 choices (dense beat hybrid; query rewrite) |
| 2:00-3:20 | LIVE demo: port my number · days to report spam (conflict) · cheapest Jio plan (decline) · a Hindi question |
| 3:20-4:30 | Results table (v1/v2/final) + error analysis |
| 4:30-5:00 | Recommendation + limits |
Open the app 10 minutes early (free apps sleep). Keep a screen recording as backup. An answer takes about 5-15 seconds.

## 8. Viva questions
1. What is an embedding? (a vector of numbers; similar meaning -> nearby vectors)
2. What is cosine similarity? What does 0.6 mean? (angle between vectors; higher = more similar; our gate is 0.30)
3. Why chunk, and why 800/150? (see table; we measured 400/800/1200)
4. Answer spans two chunks? (top-5 retrieves both; overlap helps)
5. How do you stop hallucination? (grounded prompt, topic check, score gate, INSUFFICIENT_CONTEXT, citation + number checks, temperature 0)
6. How does it handle Hindi? (the LLM rewrites the question into English search queries; the answer is written back in the user's language)
7. Why not hybrid search? (we tested it: it scored lower on our data)
8. Why FAISS, not Chroma? (small corpus, exact search, simple install)
9. What would you improve? (more official PDFs, monthly refresh, re-ranker, 50 questions from real users, a paid model without rate limits)
10. Where can the data be wrong? (AI-assisted summaries, 3 news sources, rules after 5 Dec 2026)
