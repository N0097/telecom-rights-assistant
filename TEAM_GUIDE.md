# Team guide: understand it, present it, defend it

Live app: https://telecom-rights-assistant.streamlit.app · Code: https://github.com/N0097/telecom-rights-assistant

## 1. RAG in two minutes
A language model alone can invent facts. RAG = **R**etrieve relevant text from YOUR documents first, then make the model **G**enerate an answer using only that text.

OFFLINE (once): 52 documents -> **chunk** (by heading, 800 chars, 150 overlap -> 286 chunks) -> **embed** (each chunk -> 384 numbers with all-MiniLM-L6-v2) -> **store** in a FAISS index.
ONLINE (each question): question (any language) -> **query step** (LLM: is it on-topic? + writes 3 English search queries in the documents' words) -> **retrieve** top-5 chunks by cosine similarity -> if best score < 0.30, **decline** -> else grounded **prompt** -> LLM answers with [1][2] citations, in the user's language, or says INSUFFICIENT_CONTEXT -> we **check** citations and numbers -> show answer + sources.

## 2. Problem and users
- Users: Indian mobile users (students, first-time SIM owners, people porting a number or blocking a stolen phone, elderly/rural users who only need calls and SMS).
- Problem: rules are scattered across TRAI press releases, FAQs and amendments, and they change (spam-report window 3 -> 7 days in Feb 2025; appeal window 30 -> 15 days in Nov 2026). TRAI's own FAQ pages still show the old numbers.
- The bot gives the current rule, cites the document, replies in the user's language, and says "I can't answer that" for anything else (today's prices, operator comparisons, phone troubleshooting).

## 3. Dataset
52 documents, 286 chunks. 14 are TRAI's official consumer FAQ pages (73 Q&As, kept in TRAI's own words); 14 are rules and regulations; 8 cover safety, fraud and devices; 16 explain how the technology works (5G, Wi-Fi, VPN, satellite internet, speed terms, fixing No Service). 26 official, 3 operator or device-maker pages, 23 secondary summaries - all labelled in each file's header with URL and date.
**Say honestly:** the 11 summaries were drafted with AI help and checked against the links; 3 rely on news reports. QoS penalty amounts and call-drop limits are deliberately NOT in the data, to test refusals.

## 4. Choices and WHY (expect these questions)
| Choice | Why (with our measured numbers) |
|---|---|
| 800 chars, 150 overlap | One rule + its number stay together. Measured: 400 chars missed 1 of 52 questions in the top 4; 800 and 1200 found all 52. |
| Title + section prefix on each chunk | "Rs six and forty-six paisa" means nothing alone; the heading says it is about porting. |
| all-MiniLM-L6-v2, dense only | Free, CPU, no key. Measured on 60 questions: first for 48, top 5 for 55, MRR 0.856. Hybrid with keywords: first for 46, top 5 for 57, MRR 0.844; keywords alone 53 in top 5, MRR 0.794. So we kept dense. |
| FAISS exact index | 286 chunks: exact search is instant. |
| Top-k = 5 | Covers two-part answers (old FAQ + new amendment). |
| Query step (LLM rewrite) | Users don't talk like regulations. v2 (no rewrite) wrongly declined "bank loan guys keep calling me" (score 0.26 < 0.30). Final answers it. It also translates Hindi/Tamil/etc. into English queries, which is how an English embedding model handles any language. |
| Score gate 0.30 | Cheap first gate; alone it stops only 3/10 off-topic questions, so the topic check and INSUFFICIENT_CONTEXT do the rest. |
| Temperature 0 | Repeatable answers. |
| Citation + number check | Every [n] must point to a real passage; every figure in the answer must appear in the retrieved text (or its title/date line). |
| Newer-rule-wins in prompt | FAQ says 3 days, 2025 amendment says 7 -> bot gives 7 and names both. |

## 5. Prompt iteration (real runs, Evaluation page, 5 Dec 2026, 75 questions, answers by Groq)
| | v1 baseline | v2 grounded | final |
|---|---|---|---|
| Correct (60 answerable) | 52 | 48 of 59 | 50 |
| Off-topic declined (10) | 0 | 9 of 9 | 10 |
| Wrongly declined | 0 | 7 | 2 |
| Grounded answers | 1/75 | 51/54 | 58/59 |
| API errors (free limit) | 0 | 0 | 0 |
- v1 "looks accurate" but answers everything (even off-topic questions) and cites almost nothing.
- v2 refuses off-topic and cites, but turns away 7 real users (slang, Hinglish).
- final keeps the refusals and cuts wrong refusals to 2. (v2's run stopped at 73 of 75 rows when the app restarted.)
- Retrieval: dense first for 48/60, top 5 for 55/60, MRR 0.856; hybrid top 5 57/60 but MRR 0.844; keywords only 53/60, 0.794. Score gate alone stops 2/10 off-topic.

## 6. Error analysis (what to say)
1. Final misses (10 of 60): 2 wrongly declined ("What is a docket number" - topic check; "Is roaming on by default" - passages do not say), 1 wrong channel (Aadhaar SIM check), 6 answers that read correctly but miss a phrase our keyword key requires.
2. Porting charge (Rs 6.46) flagged ungrounded: TRAI writes the amount in words, our checker looks for digits.
3. An earlier run at 4 s pacing hit the free Groq rate limit (15 HTTP 429 errors). Fix: the app now rotates between Groq models on a limit; re-run at 10 s pacing had 0 errors.
4. Slang vs regulatory words -> fixed by the query rewrite. "Mbps vs MB/s" was wrongly declined by the topic check -> added a strong-match override (score >= 0.58).
5. Do not click "Chunk-size ablation" on the free tier: it crashed the app once (memory). Reboot fixes it.
Known limits: test questions written by us; keyword-based answer key; free API tiers with rate limits; snapshot as of 5 Dec 2026; information only, not legal advice.
