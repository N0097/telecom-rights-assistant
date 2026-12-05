# Team guide: understand it, present it, defend it

## 1. RAG in two minutes
A language model alone can invent facts. RAG = **R**etrieve relevant text from YOUR documents first, then make the model **G**enerate an answer using only that text.

OFFLINE (once): documents -> **chunk** (small pieces) -> **embed** (each chunk -> 384 numbers capturing meaning) -> **store** in a vector index (FAISS).
ONLINE (each question): question -> **query gate** (LLM says if it's on-topic and rewrites Hindi/Hinglish into an English search query) -> embed -> **retrieve** top-4 most similar chunks (cosine similarity) -> if best score < threshold, **decline** -> else put chunks in a **prompt** -> LLM writes answer with [1][2] citations -> we **check** citations and numbers -> show answer + sources.

## 2. Problem and users (slide 1)
- Users: Indian mobile subscribers (students, first-time SIM users) who don't know their rights.
- Problem: rules are scattered across TRAI press releases, FAQs and amendments, and they change (e.g. spam-complaint window 3 days -> 7 days in Feb 2025; appeal window 30 -> 15 days in Nov 2026). Old FAQ pages still show old numbers.
- Chatbot: gives the current rule, cites the document, and says "I don't know" for anything else (prices today, operator comparisons, etc.).
- Evidence: TRAI's own FAQ (complaint_faq) says TRAI does not handle individual complaints, so users must know the two-tier route themselves.

## 3. Dataset (slide 2)
15 documents, ~100 chunks, all from TRAI / DoT pages; each file records source URL, date, and whether the source is primary (official) or secondary (news). We paraphrased into notes (AI-assisted) and left out anything the sources did not state (e.g. QoS penalty amounts are NOT in the data, on purpose, to test refusal). **Say honestly:** notes were AI-assisted and must be checked against the links; 4 documents are secondary sources (news) and are labelled.
Preprocessing: split by headings, chunk, prefix each chunk with title + section.

## 4. Pipeline choices and WHY (slide 3) - expect these questions
| Choice | Why |
|---|---|
| Chunk 800 chars, overlap 150 | One idea per chunk (a rule + its number stay together); overlap keeps sentences cut at a boundary retrievable. Compared 400/800/1200 with `--ablate`. |
| Title + section prefix on each chunk | Short chunks like "Rs 6.46" are meaningless alone. |
| all-MiniLM-L6-v2 | Free, small, runs on CPU, no API key, good general semantic search. Weakness: English only, so Hindi/Hinglish queries do poorly. |
| FAISS flat index | ~100 chunks: exact search is instant; approximate indexes add complexity for no gain. |
| Cosine similarity, top-k = 4 | Normalised vectors; 4 passages cover multi-part answers without flooding the prompt. |
| Decline threshold on best score | Cheap first gate: no relevant chunk -> no LLM call -> no chance to hallucinate. |
| Second gate in prompt (INSUFFICIENT_CONTEXT) | Catches questions that are on-topic-sounding but unanswerable (e.g. "cheapest Jio plan"). |
| Temperature 0 | Repeatable answers. |
| Citation + number check | We verify [n] points to a real passage and that every figure in the answer appears in the retrieved text; otherwise show a warning. |
| Newer-source rule in prompt | Conflicting rules (FAQ vs amendment) -> prefer the later one and say so. |

## 5. Prompt iteration (slide 4) - use YOUR real runs
Run `python -m eval.run_eval --llm --prompt v1 --sleep 4`, then `v2`, then `final`. Screenshot/record the summary of each.
- v1: "Answer using the context." Expect it to answer out-of-scope questions (hallucinates).
- v2: adds "only from context, cite, say INSUFFICIENT_CONTEXT". Expect refusals to work but conflicts handled badly.
- final: adds conflict rule, partial-coverage rule, injection guard, length/format.
Write what ACTUALLY changed between your runs. Do not paste numbers you did not get.

## 6. Testing and error analysis (slide 5)
Test set: 44 questions = 30 in-scope (2 with conflicting sources), 10 out-of-scope (incl. a prompt-injection try), 4 partial-coverage (incl. 1 Hinglish).
Metrics: Hit@k and MRR (right document retrieved), answer correctness (required facts present), groundedness (cited + no unverified numbers), correct-decline rate, false-refusal rate.
**Known limits to state yourselves (graders reward this):**
1. I wrote the test questions knowing the documents, so retrieval scores are optimistic. Add 10 questions in your own words (ask classmates).
2. Retrieval metric is document-level, not chunk-level.
3. Hindi/Hinglish queries are not supported well by the English embedding model.
4. The dataset is a point-in-time snapshot (5 Dec 2026); the Nov 2026 TCCCPR fourth amendment and some effective dates are not covered.
5. Some documents are secondary sources.
Then look at your own failures in `eval/results/*.csv` and write 2-3 specific ones: what failed, why (retrieval? threshold? prompt?), what fix you'd make (hybrid keyword+vector search, re-ranker, multilingual embeddings, more documents, threshold tuning on a held-out split).

## 7. 5-minute presentation plan (strict!)
| Time | Content |
|---|---|
| 0:00-0:40 | Problem, users, why RAG (old vs new rules example) |
| 0:40-1:20 | Dataset: 15 TRAI/DoT docs, sources, preprocessing, secondary-source honesty |
| 1:20-2:10 | Pipeline diagram + 3 key choices (chunking, embeddings, threshold) |
| 2:10-3:40 | LIVE demo: (1) "How do I port my number?" (2) "How many days to report spam?" (conflict -> newer rule) (3) "Cheapest Jio plan today?" (declines) |
| 3:40-4:40 | Test results table + 2 failure cases + fixes |
| 4:40-5:00 | Recommendation + limits |
Rehearse with a timer. Keep a screen recording + screenshots as backup (required by guidelines). Open the app 10 minutes early to wake it.

## 8. Viva questions (everyone should answer the first 6)
1. What is an embedding? (vector of numbers; similar meaning -> nearby vectors)
2. What is cosine similarity and what does a score of 0.6 mean?
3. Why chunk, and why 800/150?
4. What happens if the answer spans two chunks? (top-k retrieves both; overlap)
5. How do you stop hallucination? (grounded prompt, threshold gate, refusal marker, citation and number checks, temperature 0)
6. What does the app do on an out-of-scope question? (best score < threshold -> decline; else model returns INSUFFICIENT_CONTEXT -> decline)
7. Why FAISS? Why not Chroma? (small corpus, exact search, fewer install problems)
8. How did you choose the threshold? (`--scores` shows in-scope vs out-of-scope score ranges; trade-off between false refusals and false answers)
9. What would you improve? (hybrid BM25+vector, reranker, multilingual model, held-out test set, auto-refresh of documents)
10. Where can the data be wrong? (AI-assisted notes, secondary sources, rules change after 5 Dec 2026)
11. Is this legal advice? No; informational, cites TRAI/DoT.
12. What does top-k do? What happens if k is too big/small?
