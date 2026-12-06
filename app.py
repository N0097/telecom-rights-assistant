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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--cy:#22d3ee;--vi:#8b5cf6;--bl:#60a5fa;--green:#4ade80;--red:#f87171;--mute:#9aa6bf;--line:rgba(255,255,255,.09);--card:rgba(255,255,255,.045);--ink:#f1f5ff}
html,body,[class*="css"],.stApp{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif}
.stApp{background:radial-gradient(900px 420px at 12% -80px,rgba(139,92,246,.28) 0,transparent 60%),radial-gradient(800px 420px at 92% -60px,rgba(34,211,238,.20) 0,transparent 60%),#0a0e1a;color:var(--ink)}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.6rem;max-width:1120px}
h1,h2,h3{letter-spacing:-.02em;color:var(--ink)}
/* top navigation as pills */
div[role="radiogroup"]{gap:.4rem;flex-wrap:wrap}
div[role="radiogroup"] label{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:.4rem 1rem;margin:0;cursor:pointer;transition:all .15s ease}
div[role="radiogroup"] label>*:not(:has(p)):not(input){display:none!important}
div[role="radiogroup"] label:hover{border-color:var(--cy);background:rgba(34,211,238,.08)}
div[role="radiogroup"] label:has(input:checked){background:linear-gradient(100deg,var(--vi),var(--cy));border-color:transparent;box-shadow:0 6px 22px -8px rgba(139,92,246,.8)}
div[role="radiogroup"] label:has(input:checked) p{color:#fff;font-weight:700}
div[role="radiogroup"] label p{font-size:.9rem;font-weight:500}
.brand{display:flex;align-items:center;gap:.5rem;font-weight:800;font-size:1.15rem;letter-spacing:-.01em;padding-top:.3rem}.brand .tx{background:linear-gradient(100deg,#fff,var(--cy));-webkit-background-clip:text;background-clip:text;color:transparent}
/* hero */
.hero{padding:1.6rem 0 .2rem}
.hero .badge{display:inline-flex;align-items:center;gap:.45rem;font-size:.78rem;font-weight:600;color:var(--cy);background:rgba(34,211,238,.08);border:1px solid rgba(34,211,238,.35);border-radius:999px;padding:.28rem .85rem;margin-bottom:1rem}
.hero .badge::before{content:"";width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green)}
.hero h1{font-size:3.1rem;font-weight:800;line-height:1.06;margin:0 0 .8rem;background:linear-gradient(100deg,#fff 0,#a5b4fc 45%,var(--cy) 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero p{color:var(--mute);font-size:1.06rem;line-height:1.6;max-width:66ch;margin:0}
.trust{display:flex;flex-wrap:wrap;gap:.5rem;margin:1.1rem 0 1.5rem}
.trust span{font-size:.84rem;color:#cbd5ee;background:var(--card);border:1px solid var(--line);border-radius:999px;padding:.32rem .9rem}
.trust span::before{content:"✓ ";color:var(--green);font-weight:700}
/* topic cards */
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px!important;border:1px solid var(--line)!important;background:var(--card);backdrop-filter:blur(6px);transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease}
[data-testid="stVerticalBlockBorderWrapper"]:hover{transform:translateY(-3px);border-color:rgba(34,211,238,.5)!important;box-shadow:0 18px 40px -18px rgba(34,211,238,.45)}
[data-testid="stMain"] .stButton button,.main .stButton button{width:100%;justify-content:flex-start;text-align:left;border:1px solid var(--line);background:rgba(255,255,255,.035);color:#d7def0;border-radius:12px;font-size:.88rem;font-weight:500;line-height:1.35;padding:.55rem .75rem;transition:all .12s ease}
[data-testid="stMain"] .stButton button:hover,.main .stButton button:hover{border-color:var(--cy);background:rgba(34,211,238,.10);color:#fff;transform:translateX(3px)}
/* chat */
[data-testid="stChatMessage"]{border:1px solid var(--line);border-radius:18px;background:var(--card);padding:1rem 1.15rem;margin-bottom:.8rem}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){background:linear-gradient(135deg,rgba(139,92,246,.22),rgba(34,211,238,.10));border-color:rgba(139,92,246,.4)}
[data-testid="stChatMessage"] p{line-height:1.65;color:#e6ebf8}
[data-testid="stChatInput"]{border-radius:18px;border:1px solid rgba(139,92,246,.5);box-shadow:0 0 0 1px rgba(34,211,238,.08),0 12px 36px -14px rgba(139,92,246,.6)}
[data-testid="stBottom"]>div{background:transparent}
[data-testid="stExpander"]{border-radius:14px;border:1px solid var(--line);background:rgba(255,255,255,.03)}
/* tags */
.tag{display:inline-block;font-size:.76rem;font-weight:700;border-radius:999px;padding:.22rem .75rem;margin-bottom:.55rem;letter-spacing:.01em;border:1px solid transparent}
.tag.ok{background:rgba(74,222,128,.12);color:var(--green);border-color:rgba(74,222,128,.35)}
.tag.no{background:rgba(248,113,113,.12);color:var(--red);border-color:rgba(248,113,113,.35)}
.tag.info{background:rgba(96,165,250,.12);color:var(--bl);border-color:rgba(96,165,250,.35)}
.src-meta{color:var(--mute);font-size:.8rem}
.bar{height:6px;border-radius:4px;background:rgba(255,255,255,.08);overflow:hidden;margin:.2rem 0 .5rem}
.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--vi),var(--cy))}
.kpi{border:1px solid var(--line);border-radius:16px;padding:.9rem 1.1rem;background:var(--card)}
.kpi b{display:block;font-size:1.8rem;line-height:1.1;color:var(--cy)}
.kpi span{color:var(--mute);font-size:.85rem}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.7rem}
.flow div{border:1px solid var(--line);border-radius:14px;padding:.9rem;font-size:.9rem;color:var(--mute);background:var(--card)}
.flow div b{display:block;color:var(--ink);font-size:1rem;margin-bottom:.2rem}
.flow .g{border:1px solid var(--cy);box-shadow:0 0 24px -10px var(--cy)}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:.8rem 1rem}
/* sidebar */
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f1426 0,#0a0e1a 100%);border-right:1px solid var(--line)}
section[data-testid="stSidebar"] .stButton button{justify-content:flex-start;text-align:left;border:0;background:transparent;color:#cdd6ec;font-size:.88rem;padding:.35rem .5rem;border-radius:10px}
section[data-testid="stSidebar"] .stButton button:hover{background:rgba(34,211,238,.10);color:#fff;transform:none}
section[data-testid="stSidebar"] h3{font-weight:800}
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
    "Wi-Fi, speed and phone fixes": ["Why is my internet slow and what do Mbps and ping mean?", "My phone shows No Service. What should I try?", "How do I share my phone's internet as a hotspot?"],
    "Numbers, safety and rules": ["What is the emergency number in India?", "Are mobile tower radiation levels safe in India?", "What is the SIM KYC process for a new connection?"],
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
            topics = ", ".join(TOPICS)
            if kind == "thanks":
                return "You're welcome! Ask me anything else about your mobile connection, in any language."
            if kind == "bye":
                return "Bye! Come back any time you have a question about your mobile connection."
            intro = "Hi! 👋 " if kind == "hello" else ""
            return (f"{intro}I'm the Telecom Rights Assistant. I answer questions about mobile and internet services in India "
                    f"from TRAI, DoT and trusted reference documents, and I show you the source for every answer.\n\n"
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
def get_pipeline(kb_version="kb52"):
    return RAGPipeline.load_or_build()


try:
    pipe = get_pipeline("kb52")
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


# ----------------------------------------------------------------------------- top navigation
_b, _n = st.columns([1.1, 2.2])
_b.markdown("<div class='brand'><span>📶</span><span class='tx'>Telecom Rights Assistant</span></div>", unsafe_allow_html=True)
with _n:
    page = st.radio("Page", ["💬 Chat", "⚙️ How it works", "🧪 Evaluation"], horizontal=True, label_visibility="collapsed")

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 📶 Telecom Rights Assistant")
    st.caption("TRAI & DoT rules for Indian mobile users, with sources.")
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
    st.caption(f"{pipe.meta['n_docs']} documents · {pipe.meta['n_chunks']} chunks · as of 5 Dec 2026")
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
    st.markdown("<span class='tag ok'>✓ Answered from sources</span>", unsafe_allow_html=True)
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
            st.markdown(f"<div class='hero'><div class='badge'>📶 Official TRAI &amp; DoT sources · {pipe.meta['n_docs']} documents</div><h1>{html.escape(title)}</h1><p>Ask anything in your own words, in any language (English, हिंदी, Hinglish, தமிழ், বাংলা…). "
                        "I answer only from TRAI, Department of Telecommunications and trusted reference documents (52 sources) and show you exactly where each answer comes from.</p></div>",
                        unsafe_allow_html=True)
            if not topic:
                st.markdown("<div class='trust'><span>Every answer cites its source</span><span>Says so when it doesn’t know</span>"
                            "<span>Replies in your language</span><span>Newer rules beat outdated FAQs</span></div>", unsafe_allow_html=True)
            items = [(topic, TOPICS[topic])] if topic else list(TOPICS.items())
            cols = st.columns(2 if topic else 4)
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
        ["Dense retrieval (tested against hybrid and keywords)", "On our 60 answerable test questions, dense put the right document first for 48 and in the top 5 for 55 (MRR 0.856); hybrid with TF-IDF got 46 and 57 (0.844), keywords alone 45 and 53 (0.794). Dense also won on first-hit accuracy, so it is the default; the others stay in Settings."],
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


@st.cache_resource
def ablation_job():
    return {}


def start_ablation_job(tests):
    """Runs in the background in small batches, so the page and the free-tier server stay responsive."""
    import threading
    from eval import run_eval as ev
    job = ablation_job()
    if job and not job.get("done"):
        return
    job.clear()
    job.update({"rows": None, "done": False, "error": None, "line": "Starting…", "started": time.time()})
    emb = None if pipe.meta["embedder_kind"] == "tfidf" else pipe.embedder

    def work():
        try:
            job["rows"] = ev.ablate(tests, embedder=emb, verbose=False,
                                    progress=lambda i, n, line: job.__setitem__("line", f"{i}/{n} · {line}"))
        except Exception as e:
            job["error"] = f"{type(e).__name__}: {e}"
        finally:
            job["done"] = True
            job["secs"] = int(time.time() - job["started"])

    threading.Thread(target=work, daemon=True).start()


@st.fragment(run_every=3)
def show_ablation():
    job = ablation_job()
    if not job:
        return
    st.subheader("Chunk-size ablation")
    if job.get("error"):
        st.error(f"The ablation stopped: {job['error']}")
    elif not job["done"]:
        st.info(f"Running… {job['line']} (keeps going if you leave this page)")
    else:
        st.dataframe(pd.DataFrame(job["rows"]).drop(columns=["_line"]), hide_index=True)
        st.caption(f"Finished in {job.get('secs')} s. Same 60 answerable questions for every row; "
                   "hit@k = the right document is in the top k chunks.")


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
        start_ablation_job(tests)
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
    show_ablation()
    show_eval_jobs()

if page.startswith("💬"):
    chat_page()
elif page.startswith("⚙️"):
    how_page()
else:
    eval_page()
