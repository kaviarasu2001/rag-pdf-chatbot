import os
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

MODEL = "gemini-3.5-flash-lite"
THRESHOLD = 0.30

st.set_page_config(page_title="Chat with your PDF")
st.title("Chat with your PDF")

@st.cache_resource
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def chunk(text, size=120, overlap=30):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]

def build_index(file):
    pages = PdfReader(file).pages
    chunks = [{"page": i + 1, "text": c}
              for i, p in enumerate(pages) for c in chunk(p.extract_text() or "")]
    emb = get_model().encode([c["text"] for c in chunks], normalize_embeddings=True)
    return chunks, emb

def search(q, chunks, emb, k=3):
    scores = emb @ get_model().encode([q], normalize_embeddings=True)[0]
    return [(chunks[i], float(scores[i])) for i in scores.argsort()[::-1][:k]]

def llm_answer(question, hits):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    from google import genai
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c, _ in hits)
    prompt = ("Answer the question using ONLY the context below. Cite page numbers like (page 3). "
              "If the answer is not in the context, say you don't know.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    try:
        return genai.Client(api_key=key).models.generate_content(
            model=MODEL, contents=prompt).text
    except Exception as e:
        return f"The language model is unavailable right now ({type(e).__name__}). Showing sources only."

uploaded = st.file_uploader("Upload a PDF", type="pdf")
if uploaded:
    if st.session_state.get("name") != uploaded.name:
        with st.spinner("Reading and indexing the PDF..."):
            st.session_state["index"] = build_index(uploaded)
            st.session_state["name"] = uploaded.name
    chunks, emb = st.session_state["index"]
    question = st.text_input("Ask a question about the document")
    if question:
        hits = search(question, chunks, emb)
        if hits[0][1] < THRESHOLD:
            st.warning("I could not find this in the document.")
        else:
            reply = llm_answer(question, hits)
            if reply:
                st.write(reply)
            with st.expander("Sources", expanded=reply is None):
                for c, s in hits:
                    st.markdown(f"**Page {c['page']}** (score {s:.2f})")
                    st.write(c["text"])
