"""Telecom Rights Assistant (India) - Streamlit UI.   Run:  streamlit run app.py
Pages: Chat | How it works | Evaluation (runs the test set live inside the app)."""
import html
import json
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import config
from rag.pipeline import RAGPipeline

st.set_page_config(page_title="Telecom Rights Assistant", page_icon="📶", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- look
st.markdown("""
<style>
:root{--blue:#1d4ed8;--soft:#e8efff;--green:#0b7a4b;--gsoft:#e5f6ee;--red:#c42b1c;--rsoft:#fdeceb;--mute:#5b6b80;--line:#e1e7ef}
.block-container{padding-top:1.6rem;max-width:1100px}
h1,h2,h3{letter-spacing:-.01em}
.hero h1{font-size:2.5rem;line-height:1.1;margin:0 0 .4rem}
.hero p{color:var(--mute);font-size:1.05rem;max-width:62ch;margin:0}
.trust{display:flex;flex-wrap:wrap;gap:.4rem 1.2rem;color:var(--mute);font-size:.9rem;margin:.6rem 0 1rem}
.trust span::before{content:"✓ ";color:var(--green);font-weight:700}
.tag{display:inline-block;font-size:.78rem;font-weight:600;border-radius:999px;padding:.15rem .65rem;margin-bottom:.4rem}
.tag.ok{background:var(--gsoft);color:var(--green)}
.tag.no{background:var(--rsoft);color:var(--red)}
.tag.info{background:var(--soft);color:var(--blue)}
.src-meta{color:var(--mute);font-size:.8rem}
.bar{height:6px;border-radius:4px;background:#eef1f5;overflow:hidden;margin:.2rem 0 .5rem}
.bar i{display:block;height:100%;background:var(--blue)}
.kpi{border:1px solid var(--line);border-radius:14px;padding:.8rem 1rem}
.kpi b{display:block;font-size:1.7rem;line-height:1.1}
.kpi span{color:var(--mute);font-size:.85rem}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.6rem}
.flow div{border:1px solid var(--line);border-radius:12px;padding:.8rem;font-size:.9rem;color:var(--mute)}
.flow div b{display:block;color:inherit;font-size:1rem;margin-bottom:.2rem}
.flow .g{border:2px solid var(--blue)}
section[data-testid="stSidebar"] .stButton button{justify-content:flex-start;text-align:left;border:0;background:transparent}
section[data-testid="stSidebar"] .stButton button:hover{background:var(--soft);color:var(--blue)}
</style>""", unsafe_allow_html=True)

TOPICS = {
    "Switch operator, keep number": ["How do I port my number to another operator?", "How long is my porting code (UPC) valid?", "Can I cancel a port request after submitting it?"],
    "Spam calls and DND": ["How do I stop promotional calls and SMS?", "How many days do I have to report a spam call?", "What do 140 and 1600 numbers mean?"],
    "Complaints and appeals": ["My operator ignored my complaint. What can I do?", "How many days do I have to file an appeal?", "How soon must a billing complaint be resolved?"],
    "Lost or stolen phone": ["How do I block my stolen phone?", "What documents do I need to report a lost phone?", "How do I unblock my phone after I find it?"],
    "SIM cards in your name": ["How many SIM cards can one person have?", "How do I check which SIMs are registered on my ID?", "What is the fine for having extra SIM cards?"],
    "Plans, recharges and roaming": ["Is there a recharge with only calls and SMS, no data?", "Can my operator raise my plan price right after I join?", "Is international roaming switched on by default?"],
    "Data, network and outages": ["How do I turn off mobile data on my connection?", "What happens if the network is down in my district for a day?", "Do operators have to publish coverage maps?"],
    "Bills, prepaid and caller tunes": ["Meri SIM kitne din bina recharge ke chalegi?", "A caller tune was activated without my consent. What can I do?", "How long does the operator take to close my connection?"],
    "Fraud, scams and safety": ["I got a call saying my SIM will be blocked. Is it real?", "Where do I report a fraud call or WhatsApp message?", "I lost money to an online scam. What should I do?"],
    "5G, eSIM and calling": ["What is 5G and do I need a new phone for it?", "How do I get an eSIM?", "What is Wi-Fi calling and how do I turn it on?"],
}

SMALL_TALK = [
    (r"(hi+|hello|hey+|hii+|namaste|namaskar|hola|good (morning|afternoon|evening)|yo)\b", "hello"),
    (r"(thanks|thank you|thank u|thx|ty|shukriya|dhanyavaad|dhanyavad|ok|okay|cool|nice|great|got it)\b", "thanks"),
    (r"(bye|goodbye|see you|tata)\b", "bye"),
    (r"(help|what can you do|what do you do|who are you|what are you|what do you know|kya kar sakte ho|tum kaun ho|how does this work)\b", "help"),
]


def small_talk(text):
    """Greetings, thanks and 'what can you do' get a friendly reply instead of a search."""
    t = re.sub(r"[^\w\s']", " ", text.lower()).strip()
    if not t or len(t) > 60:
        return None
    for pattern, kind in SMALL_TALK:
        filler = r"(\s+(there|bot|bro|buddy|sir|ji|everyone|all|a lot|so much|very much|again|man|dude|bhai|yaar|claude))*"
        hit = re.fullmatch(pattern + filler, t)
        if hit:
            topics = ", ".join(k.lower() for k in TOPICS)
            if kind == "thanks":
                return "You're welcome! Ask me anything else about your mobile connection, in any language."
            if kind == "bye":
                return "Bye! Come back any time you have a question about your mobile connection."
            intro = "Hi! 👋 " if kind == "hello" else ""
            return (f"{intro}I'm the Telecom Rights Assistant. I answer questions about mobile and internet services in India "
                    f"from official TRAI and DoT documents, and I show you the source for every answer.\n\n"
                    f"I can help with: {topics}.\n\nAsk in any language, for example *“How do I port my number?”*, "
                    f"*“Spam calls kaise band karun?”* or *“What is 5G?”*")
    return None


def suggestions(question, k=3):
    """Questions the bot can answer that are closest in wording to what was asked."""
    words = set(re.findall(r"[a-z0-9]+", question.lower())) - {"the", "a", "is", "my", "i", "to", "how", "do", "what", "can", "of", "in", "and", "for", "it"}
    pool = [q for qs in TOPICS.values() for q in qs]
    scored = sorted(pool, key=lambda q: -len(words & set(re.findall(r"[a-z0-9]+", q.lower()))))
    return scored[:k]


# ----------------------------------------------------------------------------- pipeline (loading + error state)
@st.cache_resource(show_spinner="Loading the knowledge base and embedding model (first start takes about a minute)...")
def get_pipeline(kb_version="kb34"):
    return RAGPipeline.load_or_build()


try:
    pipe = get_pipeline("kb34")
except Exception as e:
    st.error("The knowledge base could not be loaded, so the assistant can't answer right now.")
    st.code(f"{type(e).__name__}: {e}")
    st.info("Try reloading the page. If this keeps happening, the embedding model download may have failed.")
    st.stop()

if pipe.llm is None:                      # key added in Secrets after the app started: pick it up without a reboot
    from rag.llm import LLMClient
    pipe.llm = LLMClient.from_env()

if "messages" not in st.session_state:
    st.session_state.messages = []


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 📶 Telecom Rights Assistant")
    st.caption("TRAI & DoT rules for Indian mobile users, with sources.")
    page = st.radio("Page", ["💬 Chat", "⚙️ How it works", "🧪 Evaluation"], label_visibility="collapsed")
    if page == "💬 Chat":
        if st.button("＋ New conversation"):
            st.session_state.messages = []
            st.rerun()
        st.markdown("**Browse by topic**")
        for t in TOPICS:
            if st.button(t, key=f"topic-{t}"):
                st.session_state.topic = t
                st.session_state.messages = []
                st.rerun()
        with st.expander("Settings"):
            pipe.prompt_version = st.selectbox("Prompt version", ["final", "v2", "v1"],
                                               format_func={"final": "Final (grounded + gates)", "v2": "v2 (grounded)", "v1": "v1 (naive baseline)"}.get)
            pipe.mode = st.selectbox("Retrieval", ["dense", "hybrid", "sparse"],
                                     format_func={"hybrid": "Hybrid (MiniLM + keywords)", "dense": "Dense only (MiniLM)", "sparse": "Keywords only (TF-IDF)"}.get)
            pipe.top_k = st.slider("Passages to retrieve (top-k)", 2, 8, config.TOP_K)
            pipe.query_gate = st.toggle("Query understanding (topic check + rewrites)", value=True)
            st.session_state.show_scores = st.toggle("Show relevance scores", value=True)
            st.caption(f"Decline threshold: best cosine < {pipe.min_score:.2f}")
    st.divider()
    st.caption(f"{pipe.meta['n_docs']} official documents · {pipe.meta['n_chunks']} chunks · as of 5 Dec 2026")
    st.caption("Generator: " + (pipe.llm.label if pipe.llm else "not configured (sources-only mode)"))
    if pipe.meta["embedder_kind"] == "tfidf":
        st.warning("Semantic embeddings failed to load; keyword search only.")


# ----------------------------------------------------------------------------- rendering helpers
def source_cards(sources, show_scores=True):
    for s in sources:
        label = f"[{s['n']}] {s['title'].replace('TRAI FAQ - ', '')} · {s['section']}"
        with st.expander(label):
            if show_scores:
                st.markdown(f"<div class='src-meta'>relevance {s['score']:.2f}</div>"
                            f"<div class='bar'><i style='width:{max(4, min(100, int(s['score'] * 140)))}%'></i></div>",
                            unsafe_allow_html=True)
            st.markdown(s["text"])
            link = f"[Open the official source ↗]({s['url']})" if str(s["url"]).startswith("http") else s["url"]
            st.caption(f"{s['source_type']} · {s['date']} · {link}")


def render_answer(a, key="new"):
    show = st.session_state.get("show_scores", True)
    if a.status == "empty":
        st.warning(a.reason)
        return
    if a.status == "declined":
        st.markdown("<span class='tag no'>Not covered by my sources</span>", unsafe_allow_html=True)
        st.markdown(a.text)
        st.caption(f"Why: {a.reason}")
        st.markdown("**Questions I can answer:**")
        for i, q in enumerate(suggestions(a.question)):
            if st.button(q, key=f"sug-{key}-{i}"):
                st.session_state.pending = q
                st.rerun()
        if a.sources:
            with st.expander("Closest passages I found (not used to answer)"):
                for s in a.sources[:3]:
                    st.markdown(f"**[{s['n']}] {s['title']}** · {s['section']}  \n<span class='src-meta'>relevance {s['score']:.2f}</span>", unsafe_allow_html=True)
        return
    if a.status == "error":
        st.error(a.reason or "Something went wrong.")
        st.markdown(a.text)
        source_cards(a.sources, show)
        return
    if a.status == "retrieval_only":
        st.markdown("<span class='tag info'>Sources only (no AI writer configured)</span>", unsafe_allow_html=True)
        st.markdown(a.text)
        source_cards(a.sources, show)
        return
    st.markdown("<span class='tag ok'>✓ Answered from official sources</span>", unsafe_allow_html=True)
    st.markdown(a.text)
    for w in a.warnings:
        st.warning(w)
    cited = [s for s in a.sources if s["cited"]] or a.sources
    st.markdown("**Sources**")
    source_cards(cited, show)
    rest = [s for s in a.sources if not s["cited"]] if any(s["cited"] for s in a.sources) else []
    if rest:
        with st.expander(f"{len(rest)} more retrieved passages (not cited)"):
            for s in rest:
                st.markdown(f"[{s['n']}] {s['title']} · {s['section']} · relevance {s['score']:.2f}")
    bits = []
    if a.rewrite:
        bits.append(f"searched: {a.rewrite}")
    bits.append(f"retrieval {a.retrieval_ms} ms")
    if a.llm_ms:
        bits.append(f"answer {a.llm_ms} ms · {a.model}")
    st.caption(" · ".join(bits))


# ----------------------------------------------------------------------------- page: chat
def chat_page():
    welcome = st.empty()                  # empty state; cleared as soon as a question arrives
    if not st.session_state.messages:
        with welcome.container():
            topic = st.session_state.get("topic")
            title = topic or "What’s your mobile problem?"
            st.markdown(f"<div class='hero'><h1>{html.escape(title)}</h1><p>Ask anything in your own words, in any language (English, हिंदी, Hinglish, தமிழ், বাংলা…). "
                        "I answer only from official TRAI and Department of Telecommunications documents and show you exactly where each answer comes from.</p></div>",
                        unsafe_allow_html=True)
            if not topic:
                st.markdown("<div class='trust'><span>Answers cite official sources</span><span>Says so when it doesn’t know</span>"
                            "<span>Replies in your language</span><span>Newer rules beat outdated FAQs</span></div>", unsafe_allow_html=True)
            items = [(topic, TOPICS[topic])] if topic else list(TOPICS.items())
            cols = st.columns(2 if topic else 5)
            for i, (name, qs) in enumerate(items):
                with cols[i % len(cols)].container(border=True):
                    st.markdown(f"**{name}**")
                    for q in (qs if topic else qs[:2]):
                        if st.button(q, key=f"ex-{name}-{q}"):
                            st.session_state.pending = q
                            st.rerun()
            if pipe.llm is None:
                st.info("No AI key is configured, so I'll show the matching official passages instead of a written answer.")

    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "📶"):
            if m["role"] == "user":
                st.markdown(m["content"])
            elif "chat" in m:
                st.markdown(m["chat"])
            else:
                render_answer(m["answer"], key=str(i))

    prompt = st.chat_input("Ask any telecom question, in any language…")
    if not prompt and st.session_state.get("pending"):
        prompt = st.session_state.pop("pending")
    if prompt is not None:
        welcome.empty()
        st.session_state.topic = None
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)
        reply = small_talk(prompt)
        if reply:
            with st.chat_message("assistant", avatar="📶"):
                st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "chat": reply})
            st.caption("Information from TRAI and DoT documents as of 5 Dec 2026. Not legal advice.")
            return
        with st.chat_message("assistant", avatar="📶"):
            with st.spinner("Reading the official documents and writing your answer…"):
                try:
                    history = []
                    for m in st.session_state.messages[:-1][-6:]:
                        if m["role"] == "user":
                            history.append(("user", m["content"]))
                        elif "answer" in m and m["answer"].status == "answered":
                            history.append(("assistant", m["answer"].text))
                    answer = pipe.ask(prompt, history=history)
                except Exception as e:               # never crash the page
                    from rag.pipeline import Answer
                    answer = Answer(question=prompt, status="error", reason=f"Unexpected error: {e}")
            render_answer(answer)
        st.session_state.messages.append({"role": "assistant", "answer": answer})
    st.caption("Information from TRAI and DoT documents as of 5 Dec 2026. Not legal advice.")


# ----------------------------------------------------------------------------- page: how it works
def how_page():
    st.title("How it works")
    p1, p2, p3 = st.columns(3)
    p1.markdown("**The problem**  \nIndian mobile users face spam and scam calls, stuck number porting, lost phones, "
                "surprise charges and unanswered complaints. The rules that protect them are spread across TRAI and DoT "
                "documents, they keep changing, and they are written in legal English.")
    p2.markdown("**Who it is for**  \nAnyone with a phone in India: students, first-time SIM users, elderly and rural "
                "users, people who are more comfortable in Hindi or another Indian language.")
    p3.markdown("**What the bot does**  \nYou ask in your own words and language. It finds the current official rule, "
                "answers in your language in a few lines, shows the exact source, and says so when it does not know, "
                "instead of guessing.")
    st.divider()
    st.markdown("Retrieval-Augmented Generation: first **find** the most relevant passages in our official documents, "
                "then let the language model **write** an answer using only those passages, with citations. "
                "Three checks (blue) let it say *“I can’t answer that”* instead of guessing.")
    st.markdown(f"""<div class='flow'>
<div><b>1 · Documents</b>{pipe.meta['n_docs']} TRAI / DoT documents with URL, date and source type</div>
<div><b>2 · Chunk</b>Split by heading (one FAQ = one chunk), {pipe.meta['chunk_size']} chars, {pipe.meta['overlap']} overlap → {pipe.meta['n_chunks']} chunks</div>
<div><b>3 · Embed + store</b>{html.escape(pipe.meta['embedder'])} in {pipe.meta['backend']}, plus a TF-IDF keyword index</div>
<div class='g'><b>4 · Understand</b>LLM checks the topic and writes 3 search queries in the documents’ words (translates any language)</div>
<div><b>5 · Retrieve</b>MiniLM nearest neighbours for the question and its 3 rewrites, top-{pipe.top_k} (hybrid and keyword modes kept for comparison)</div>
<div class='g'><b>6 · Score check</b>Best cosine below {pipe.min_score:.2f} → decline without calling the LLM</div>
<div><b>7 · Generate</b>{html.escape(pipe.llm.label if pipe.llm else 'no LLM configured')}, temperature 0, must cite [n] or reply INSUFFICIENT_CONTEXT</div>
<div class='g'><b>8 · Verify</b>Citations must exist; every figure in the answer must appear in the sources</div>
</div>""", unsafe_allow_html=True)
    st.subheader("Why these choices")
    st.table(pd.DataFrame([
        ["Chunk by heading, 800 chars / 150 overlap", "One FAQ or one rule per chunk keeps a deadline next to its condition; overlap rescues sentences cut at a boundary. Tested 400/800/1200 on the Evaluation page: 400 chars missed 1 of 52 questions in the top 4; 800 and 1200 found all 52."],
        ["all-MiniLM-L6-v2 (384-d)", "Free, fast on CPU, no API key; the LLM rewrites non-English questions into English first."],
        ["FAISS exact inner-product index", f"{pipe.meta['n_chunks']} chunks: exact search is instant; vectors are normalised so inner product = cosine."],
        ["Dense retrieval (tested against hybrid and keywords)", "On our 52 answerable test questions, dense put the right document in the top 5 for 52/52 (MRR 0.921); hybrid with TF-IDF got 50/52 (0.897), keywords alone 49/52 (0.864). So dense is the default; the others stay in Settings."],
        ["LLM query rewriting", "Our tests showed real users’ words rarely match regulatory words; 3 rewrites close that gap."],
        ["Three decline gates", "Topic check, score threshold and INSUFFICIENT_CONTEXT, plus a figure check, keep answers grounded."],
    ], columns=["Choice", "Why"]))
    st.subheader("Dataset")
    seen = {}
    for c in pipe.store.chunks:
        d = seen.setdefault(c["doc_id"], {"Document": c["title"], "Type": c["source_type"], "Date": c["date"], "Source": c["url"], "Chunks": 0})
        d["Chunks"] += 1
    st.dataframe(pd.DataFrame(seen.values()), hide_index=True,
                 column_config={"Source": st.column_config.LinkColumn("Source")})


# ----------------------------------------------------------------------------- background full-pipeline tests
@st.cache_resource
def eval_jobs():
    """Server-wide registry: config -> job. Survives page reloads and dropped connections."""
    return {}


def start_eval_job(cfg, tests, pace):
    import copy
    import threading
    from eval import run_eval as ev
    jobs = eval_jobs()
    if cfg in jobs and not jobs[cfg]["done"]:
        return                                   # already running
    job = {"rows": [], "n": len(tests), "done": False, "error": None, "line": "Starting…", "started": time.time()}
    jobs[cfg] = job
    p2 = copy.copy(pipe)                         # own settings; shares the index and the model
    p2.prompt_version, p2.query_gate = cfg, cfg == "final"
    if cfg == "v1":
        p2.min_score = -1.0                      # baseline: no score gate

    def work():
        try:
            for t in tests:
                job["rows"] += ev.llm_rows(p2, [t], pace, progress=lambda i, n, line: job.__setitem__("line", line.strip()))
        except Exception as e:
            job["error"] = f"{type(e).__name__}: {e}"
        finally:
            job["done"] = True
            job["secs"] = int(time.time() - job["started"])

    threading.Thread(target=work, daemon=True).start()


@st.fragment(run_every=5)
def show_eval_jobs():
    from eval import run_eval as ev
    names = {"final": "Final: final prompt + all gates", "v2": "Iteration 2: v2 prompt + score gate", "v1": "Baseline: v1 prompt, no gates"}
    for cfg_name, job in list(eval_jobs().items()):
        rows = list(job["rows"])
        st.subheader(f"Full pipeline · {names.get(cfg_name, cfg_name)}")
        if not job["done"]:
            st.progress(len(rows) / job["n"], text=f"{len(rows)}/{job['n']} · {job['line']}")
        elif job["error"]:
            st.error(f"Stopped after {len(rows)} questions: {job['error']}")
        if not rows:
            continue
        s = ev.llm_summary(rows)
        a, b, c, d = st.columns(4)
        a.markdown(f"<div class='kpi'><b>{s['answer_correct']}</b><span>answers correct (answerable)</span></div>", unsafe_allow_html=True)
        b.markdown(f"<div class='kpi'><b>{s['oos_declined']}</b><span>off-topic declined</span></div>", unsafe_allow_html=True)
        c.markdown(f"<div class='kpi'><b>{s['answered_and_grounded']}</b><span>answers grounded</span></div>", unsafe_allow_html=True)
        d.markdown(f"<div class='kpi'><b>{s['false_refusals']}</b><span>wrongly declined</span></div>", unsafe_allow_html=True)
        df = pd.DataFrame(rows)[["id", "category", "question", "status", "correct", "grounded", "top_score", "reason", "warnings", "answer"]]
        st.dataframe(df, hide_index=True)
        bad = [r for r in rows if r["status"] == "error" or r["correct"] is False or r["grounded"] is False
               or (r["category"] == "out_of_scope" and r["status"] != "declined")]
        with st.expander(f"Error analysis: {len(bad)} rows that failed a check"):
            for r in bad:
                st.markdown(f"**{r['id']}** ({r['category']}) {r['question']}  \n"
                            f"status: `{r['status']}` · correct: `{r['correct']}` · grounded: `{r['grounded']}` · top score {r['top_score']}  \n"
                            f"{(r['reason'] or '') + ' ' + (r['warnings'] or '')}  \n> {r['answer'][:400]}")
        if job["done"]:
            st.download_button(f"Download {cfg_name} results (CSV)", df.to_csv(index=False), f"full_{cfg_name}_results.csv", key=f"dl-{cfg_name}")
            st.code(json.dumps({**s, "seconds": job.get("secs")}, indent=2), language="json")


# ----------------------------------------------------------------------------- page: evaluation
def eval_page():
    from eval import run_eval as ev
    st.title("Evaluation")
    tests = ev.load_tests()
    cats = pd.Series([t["category"] for t in tests]).value_counts()
    st.markdown(f"**{len(tests)} test questions:** " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in cats.items())
                + ". Out-of-scope includes a prompt-injection attempt; paraphrase = written the way real users talk (incl. Hinglish).")
    k = st.slider("top-k for retrieval tests", 1, 8, pipe.top_k)
    c1, c2, c3 = st.columns(3)
    if c1.button("1 · Retrieval test (fast, no AI)"):
        with st.spinner("Retrieving for every test question…"):
            rows = ev.retrieval_rows(pipe, tests, k)
            st.session_state.ev_ret = (rows, ev.retrieval_summary(rows, pipe.min_score), ev.best_threshold(rows),
                                       ev.mode_comparison(pipe, tests, k))
    if c2.button("2 · Chunk-size ablation (about 1 min)"):
        with st.spinner("Re-chunking and re-embedding at 400 / 800 / 1200 characters…"):
            st.session_state.ev_abl = ev.ablate(tests, embedder=None if pipe.meta["embedder_kind"] == "tfidf" else pipe.embedder, verbose=False)
    cfg = c3.selectbox("Full-pipeline configuration", ["final", "v2", "v1"],
                       format_func={"final": "Final: final prompt + all gates", "v2": "Iteration 2: v2 prompt + score gate", "v1": "Baseline: v1 prompt, no gates"}.get)
    pace = c3.slider("Seconds between questions (free API pacing)", 0, 10, 4)
    if c3.button("3 · Run full test with the AI", disabled=pipe.llm is None):
        start_eval_job(cfg, tests, pace)
    st.caption("Full tests run on the server in the background, so they keep going if this page reloads; "
               "results stay here for everyone until the app restarts.")

    if "ev_ret" in st.session_state:
        rows, s, (th, bal), modes = st.session_state.ev_ret
        st.subheader("Retrieval")
        a, b, c, d = st.columns(4)
        a.markdown(f"<div class='kpi'><b>{s['hit_at_k']}/{s['n_in_scope']}</b><span>right document in top {k}</span></div>", unsafe_allow_html=True)
        b.markdown(f"<div class='kpi'><b>{s['hit_at_1']}/{s['n_in_scope']}</b><span>right document ranked 1st</span></div>", unsafe_allow_html=True)
        c.markdown(f"<div class='kpi'><b>{s['mrr']}</b><span>mean reciprocal rank</span></div>", unsafe_allow_html=True)
        d.markdown(f"<div class='kpi'><b>{s['oos_rejected_by_threshold']}/{s['n_oos']}</b><span>off-topic stopped by score gate alone</span></div>", unsafe_allow_html=True)
        st.markdown(f"Best single threshold on this set: **{th:.2f}** (balanced accuracy {bal:.2f}); current threshold {pipe.min_score:.2f}.")
        st.markdown("**Dense vs keyword vs hybrid**")
        st.dataframe(pd.DataFrame(modes), hide_index=True)
        df = pd.DataFrame(rows)[["id", "category", "question", "rank", "top_score", "top_doc", "top_section"]]
        st.dataframe(df, hide_index=True)
        st.download_button("Download retrieval results (CSV)", df.to_csv(index=False), "retrieval_results.csv")
    if "ev_abl" in st.session_state:
        st.subheader("Chunk-size ablation")
        st.dataframe(pd.DataFrame(st.session_state.ev_abl).drop(columns=["_line"]), hide_index=True)
    show_eval_jobs()

if page.startswith("💬"):
    chat_page()
elif page.startswith("⚙️"):
    how_page()
else:
    eval_page()
