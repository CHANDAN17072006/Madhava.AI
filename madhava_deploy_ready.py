# madhava_deploy_ready.py
"""
Madhava AI — Streamlit deploy-ready app
- Ready to push to GitHub and deploy on Streamlit Cloud (no Ngrok/Colab code)
- Enter API keys in the sidebar after deployment (OpenAI required for best answers)
- Features: local project knowledge (Tejasyaan & DBIMS), file upload, chunking,
  persistent vector store (vector_store.json), optional web search (SerpAPI/Bing),
  multilingual, academic mode, optional TTS.
"""

import streamlit as st
import os
import json
import time
import tempfile
from pathlib import Path
from typing import List, Dict, Any
import numpy as np

# Optional libs
try:
    import PyPDF2
except Exception:
    PyPDF2 = None

try:
    import docx
except Exception:
    docx = None

try:
    from gtts import gTTS
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False

# LLM + web libraries imported when API key is provided
import requests

# UI / page setup
st.set_page_config(page_title="Madhava AI", layout="wide")
st.title("🌸 Madhava AI — Study & Project Companion")

# ----------------------------
# Sidebar: configuration
# ----------------------------
with st.sidebar:
    st.header("Configuration & Keys")
    OPENAI_API_KEY = st.text_input("OpenAI API Key", type="password", placeholder="sk-...", help="Required for best AI answers.")
    SERPAPI_API_KEY = st.text_input("SerpAPI API Key (optional)", type="password", placeholder="serp-... (optional)")
    BING_API_KEY = st.text_input("Bing Search Key (optional)", type="password", placeholder="bing-... (optional)")
    st.markdown("---")
    st.header("Behaviour & Modes")
    academic_mode = st.checkbox("Academic Mode (concise & formula-focused)", value=True)
    multilingual = st.checkbox("Multilingual support (Telugu/Kannada/English)", value=True)
    enter_lang = st.selectbox("If multilingual, prefer answers in:", options=["auto","english","telugu","kannada"], index=0)
    save_history = st.checkbox("Save chat history to server (vector_store.json & chats.json)", value=False)
    st.markdown("---")
    st.header("Local Project Knowledge (Trusted)")
    tejas_text = st.text_area("Tejasyaan (editable trusted notes)", height=180, value=(
        "Tejasyaan — project notes:\n"
        "- Project: Tejasyaan\n"
        "- Domain: Electric Vehicle subsystem (aerodynamics, battery integration)\n"
        "- Team: Chandan & team\n"
        "- Status: Prototype / Research\n"
        "- Key facts: dual DC motors, 50kW battery, DBIMS integration, MATLAB simulations\n"
    ))
    dbims_text = st.text_area("DBIMS (editable trusted notes)", height=180, value=(
        "DBIMS — Dual Battery Integrated Management System:\n"
        "- Goal: Balanced SOC management, fast swap compatibility\n"
        "- Components: Dual packs, switching relays, balancing circuit, CAN bus\n"
        "- Constraints: switching transients, thermal limits\n"
    ))
    st.markdown("---")
    st.markdown("Deploy notes: After deploying to Streamlit Cloud, paste your OpenAI API key above to enable LLM features.")
    st.caption("Made with devotion — Madhava AI. Keep API keys private.")

# ----------------------------
# Paths, simple persistent store
# ----------------------------
VECTOR_STORE_PATH = Path("vector_store.json")
CHAT_HISTORY_PATH = Path("chats.json")
WEB_CACHE_PATH = Path("web_cache.json")

def load_json_file(p: Path, default):
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default

def save_json_file(p: Path, data):
    try:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        st.warning(f"Could not save {p.name}: {e}")

VECTOR_STORE = load_json_file(VECTOR_STORE_PATH, {"entries": []})
WEB_CACHE = load_json_file(WEB_CACHE_PATH, {})
CHAT_HISTORY = load_json_file(CHAT_HISTORY_PATH, []) if save_history else []

# ----------------------------
# Utilities: file extraction
# ----------------------------
def extract_text_from_pdf(uploaded_file) -> str:
    if PyPDF2 is None:
        return ""
    try:
        reader = PyPDF2.PdfReader(uploaded_file)
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    except Exception:
        return ""

def extract_text_from_docx(path) -> str:
    if docx is None:
        return ""
    try:
        d = docx.Document(path)
        return "\n".join([p.text for p in d.paragraphs])
    except Exception:
        return ""

def extract_text_from_upload(uploaded) -> str:
    name = uploaded.name.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded)
    elif name.endswith(".txt"):
        try:
            return uploaded.getvalue().decode("utf-8", errors="ignore")
        except:
            return str(uploaded.getvalue())
    elif name.endswith(".docx"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".docx")
        tmp.write(uploaded.getvalue())
        tmp.close()
        try:
            return extract_text_from_docx(tmp.name)
        finally:
            try:
                os.unlink(tmp.name)
            except:
                pass
    else:
        try:
            return uploaded.getvalue().decode("utf-8", errors="ignore")
        except:
            return ""

# ----------------------------
# Embeddings & vector helpers
# ----------------------------
EMBED_CACHE = {}  # in-memory cache

def get_embedding(openai_api_key: str, text: str) -> List[float]:
    if not openai_api_key:
        return []
    # simple cache key
    key = text[:2000]
    if key in EMBED_CACHE:
        return EMBED_CACHE[key]
    try:
        import openai
        openai.api_key = openai_api_key
        resp = openai.Embedding.create(model="text-embedding-3-small", input=text)
        emb = resp["data"][0]["embedding"]
        EMBED_CACHE[key] = emb
        return emb
    except Exception as e:
        st.warning(f"Embedding error: {e}")
        return []

def add_to_vector_store(text: str, meta: Dict[str, str], openai_api_key: str):
    emb = get_embedding(openai_api_key, text)
    entry = {"id": str(len(VECTOR_STORE["entries"])), "text": text, "meta": meta, "emb": emb}
    VECTOR_STORE["entries"].append(entry)
    if save_history:
        save_json_file(VECTOR_STORE_PATH, VECTOR_STORE)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

def query_vector_store(query: str, openai_api_key: str, top_k:int=5):
    q_emb = get_embedding(openai_api_key, query)
    if not q_emb:
        return []
    qv = np.array(q_emb, dtype=np.float32)
    scored = []
    for e in VECTOR_STORE["entries"]:
        if not e.get("emb"):
            continue
        ev = np.array(e["emb"], dtype=np.float32)
        sim = cosine_sim(qv, ev)
        scored.append((sim, e))
    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for s,e in scored[:top_k]:
        results.append({"score": float(s), "text": e["text"], "meta": e["meta"]})
    return results

# ----------------------------
# Chunking util
# ----------------------------
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 160) -> List[str]:
    text = text.replace("\r\n", "\n")
    chunks = []
    start = 0
    N = len(text)
    while start < N:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
    return [c for c in chunks if len(c.strip())>50]

# ----------------------------
# Web search helpers (SerpAPI/Bing) with cache
# ----------------------------
def serpapi_search_cached(query: str, api_key: str, num:int=5):
    if not api_key:
        return []
    if query in WEB_CACHE:
        return WEB_CACHE[query]
    params = {"q": query, "api_key": api_key, "engine": "google", "num": num}
    try:
        r = requests.get("https://serpapi.com/search.json", params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        results = []
        for item in data.get("organic_results", [])[:num]:
            results.append({"title": item.get("title"), "link": item.get("link"), "snippet": item.get("snippet")})
        WEB_CACHE[query] = results
        save_json_file(WEB_CACHE_PATH, WEB_CACHE)
        return results
    except Exception as e:
        st.warning(f"SerpAPI error: {e}")
        return []

def bing_search_cached(query: str, api_key: str, num:int=5):
    if not api_key:
        return []
    if query in WEB_CACHE:
        return WEB_CACHE[query]
    headers = {"Ocp-Apim-Subscription-Key": api_key}
    params = {"q": query, "count": num}
    try:
        r = requests.get("https://api.bing.microsoft.com/v7.0/search", headers=headers, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        results = []
        for item in data.get("webPages", {}).get("value", [])[:num]:
            results.append({"title": item.get("name"), "link": item.get("url"), "snippet": item.get("snippet")})
        WEB_CACHE[query] = results
        save_json_file(WEB_CACHE_PATH, WEB_CACHE)
        return results
    except Exception as e:
        st.warning(f"Bing error: {e}")
        return []

# ----------------------------
# Ingest default trusted project texts (if vector store empty)
# ----------------------------
if not VECTOR_STORE["entries"]:
    # add initial Tejasyaan & DBIMS small chunks (will be embedded if key provided)
    for txt, src in [(tejas_text, "Tejasyaan"), (dbims_text, "DBIMS")]:
        chunks = chunk_text(txt, chunk_size=800, overlap=160)
        for i,ch in enumerate(chunks):
            add_to_vector_store(ch, {"source": src, "chunk_index": str(i)}, OPENAI_API_KEY)

# ----------------------------
# App UI: uploads, ingest, controls
# ----------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Ingest files (optional)")
uploaded_files = st.sidebar.file_uploader("Upload .pdf, .txt, .docx (will be chunked)", accept_multiple_files=True)
if uploaded_files:
    ingested = 0
    for up in uploaded_files:
        txt = extract_text_from_upload(up)
        if not txt or len(txt.strip()) < 40:
            st.sidebar.warning(f"Could not extract text from {up.name}")
            continue
        chunks = chunk_text(txt, chunk_size=900, overlap=180)
        for i,ch in enumerate(chunks):
            add_to_vector_store(ch, {"source": f"Uploaded:{up.name}", "chunk_index": str(i)}, OPENAI_API_KEY)
        ingested += len(chunks)
    st.sidebar.success(f"Ingested {ingested} chunks.")
    if save_history:
        save_json_file(VECTOR_STORE_PATH, VECTOR_STORE)

if st.sidebar.button("Reindex (clear & re-add local projects)"):
    VECTOR_STORE = {"entries": []}
    EMBED_CACHE.clear()
    # re-add project texts only
    for txt, src in [(tejas_text, "Tejasyaan"), (dbims_text, "DBIMS")]:
        chunks = chunk_text(txt, chunk_size=800, overlap=160)
        for i,ch in enumerate(chunks):
            add_to_vector_store(ch, {"source": src, "chunk_index": str(i)}, OPENAI_API_KEY)
    save_json_file(VECTOR_STORE_PATH, VECTOR_STORE)
    st.sidebar.success("Reindexed local projects.")

if st.sidebar.button("Clear web cache"):
    WEB_CACHE.clear()
    save_json_file(WEB_CACHE_PATH, WEB_CACHE)
    st.sidebar.success("Cleared web cache.")

# ----------------------------
# Chat area
# ----------------------------
st.subheader("Ask Madhava AI (academics, GATE, Tejasyaan, DBIMS or general web knowledge)")
query = st.text_area("Your question:", height=120)

col1, col2 = st.columns([1,4])
with col1:
    search_count = st.number_input("Web results to fetch", min_value=0, max_value=8, value=3)
    use_local_only = st.checkbox("Local knowledge only (no web)", value=False)
    top_k = st.number_input("Local hits to use", min_value=1, max_value=8, value=4)
with col2:
    if st.button("Ask Madhava") and query.strip():
        # 1) get local hits
        local_hits = query_vector_store(query, OPENAI_API_KEY, top_k=top_k) if OPENAI_API_KEY else []
        # 2) web search
        web_results = []
        if (not use_local_only) and search_count > 0:
            if SERPAPI_API_KEY:
                web_results = serpapi_search_cached(query, SERPAPI_API_KEY, num=search_count)
            elif BING_API_KEY:
                web_results = bing_search_cached(query, BING_API_KEY, num=search_count)
            else:
                # no web API provided — do a lightweight duckduckgo search via HTML scraping API is not included.
                st.info("No SerpAPI/Bing key provided — web search disabled.")
                web_results = []

        # 3) build prompt/context
        local_context = ""
        for hit in local_hits:
            local_context += f"[LOCAL source: {hit['meta'].get('source')} | score:{hit['score']:.3f}]\n{hit['text']}\n\n"

        web_context = ""
        for r in web_results:
            web_context += f"{r.get('title')}\n{r.get('snippet')}\n{r.get('link')}\n\n"

        # LLM system prompt (devotional tone)
        system_prompt = (
            "You are Madhava — a calm, devotional, and precise study assistant. "
            "When using local trusted knowledge, mark lines with [LOCAL]. "
            "When using web sources, include a 'Sources' list with URLs. "
            "Be concise in Academic Mode and show formulas / steps clearly. "
            "Be gentle and encouraging in tone."
        )

        user_prompt = (
            f"QUESTION: {query}\n\n"
            f"LOCAL CONTEXT (trusted chunks):\n{local_context or 'None'}\n\n"
            f"WEB SNIPPETS:\n{web_context or 'None'}\n\n"
            "INSTRUCTIONS:\n"
            "- Start with a 1-2 line concise summary.\n- Then provide steps or explanation.\n- Mark [LOCAL] text where applicable.\n- End with Sources: numbered list with URLs (if any) and list local sources used.\n"
        )
        if academic_mode:
            user_prompt += "- Keep answers concise, show formulas and final summary.\n"
        if multilingual and enter_lang != "auto":
            user_prompt += f"- Provide the answer in {enter_lang}.\n"

        # Call OpenAI (chat completion)
        assistant_text = ""
        if not OPENAI_API_KEY:
            st.error("Please enter your OpenAI API key in the sidebar to enable LLM responses.")
            assistant_text = "OpenAI API key missing."
        else:
            try:
                import openai
                openai.api_key = OPENAI_API_KEY
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
                # Use a chat-capable model name you have access to; fallback to gpt-4o-mini here
                model_name = "gpt-4o-mini"
                resp = openai.ChatCompletion.create(model=model_name, messages=messages, temperature=0.12, max_tokens=1200)
                assistant_text = resp["choices"][0]["message"]["content"]
            except Exception as e:
                st.error(f"LLM error: {e}")
                assistant_text = "I couldn't generate an answer due to an LLM error."

        # Save chat history optionally
        if save_history:
            CHAT_HISTORY.append({"time": time.time(), "query": query, "answer": assistant_text})
            save_json_file(CHAT_HISTORY_PATH, CHAT_HISTORY)

        # Display
        st.markdown("### 🙏 Madhava's Answer")
        st.markdown(assistant_text)

        if web_results:
            st.markdown("**Web results used:**")
            for r in web_results:
                st.markdown(f"- [{r.get('title')}]({r.get('link')}) — {r.get('snippet')}")

        if local_hits:
            st.markdown("**Local trusted chunks used:**")
            for h in local_hits:
                st.markdown(f"- [LOCAL] {h['meta'].get('source')} (score: {h['score']:.3f}) — preview: {h['text'][:250].replace(chr(10),' ')}...")

        # Optional TTS
        if TTS_AVAILABLE:
            try:
                if st.checkbox("Play audio reply (gTTS)"):
                    lang = "en"
                    if multilingual and enter_lang == "telugu":
                        lang = "te"
                    elif multilingual and enter_lang == "kannada":
                        lang = "kn"
                    tts = gTTS(text=assistant_text, lang=lang)
                    tmpf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
                    tts.save(tmpf.name)
                    st.audio(tmpf.name)
            except Exception as e:
                st.warning(f"TTS error: {e}")

# ----------------------------
# Show recent history
# ----------------------------
if save_history and CHAT_HISTORY:
    st.markdown("---")
    st.markdown("### Recent conversation (saved)")
    for turn in CHAT_HISTORY[::-1][:8]:
        st.markdown(f"**You:** {turn['query']}")
        st.markdown(f"**Madhava:** {turn['answer'][:1000]}")

st.markdown("---")
st.markdown("Tips:\n- Edit Tejasyaan & DBIMS in the sidebar to keep trusted local knowledge current.\n- Upload PDFs/DOCX to index them for better local answers.\n- If you deploy to Streamlit Cloud, paste your OpenAI API key in the sidebar to enable full LLM features.")
st.caption("Built with devotion — Madhava AI. Keep API keys private.")
