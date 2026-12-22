# RAG PDF Chatbot

Upload a PDF and ask questions about it. The app retrieves the most relevant passages, generates an answer with page citations, and refuses questions the document does not cover.

**Live demo:** https://rag-pdf-chatbot-5snm3uzh6ahegnnc6muv4b.streamlit.app/

## How it works
1. Each PDF page is split into chunks of about 120 words with a 30-word overlap.
2. Chunks are embedded with `all-MiniLM-L6-v2` (sentence-transformers) and searched by cosine similarity.
3. If the best match scores below 0.30, the app says it could not find the answer.
4. Otherwise the top 3 chunks are sent to Gemini (`gemini-3.5-flash-lite`) with the instruction to answer only from the context and cite page numbers.
5. The retrieved sources are shown under the answer.

## Evaluation
Tested on the paper "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" with 13 questions, each paired with a keyword that must appear in the retrieved passage.

| Method | Hit@1 | Hit@3 |
|---|---|---|
| Sentence embeddings | 38.5% (5/13) | 69.2% (9/13) |
| TF-IDF baseline | 15.4% (2/13) | 53.8% (7/13) |

Out-of-scope questions: 4 of 5 were refused correctly at a threshold of 0.30. The one miss scored 0.309, just above the threshold.

## Limitations
- Only 13 test questions, so one question moves the score by about 8 points.
- Hit@k is keyword-based, a rough proxy for answer correctness.
- The threshold was tuned on a small set and may not transfer to other documents.
- Scanned PDFs without a text layer are not supported.

## Run locally
```
pip install -r requirements.txt
export GEMINI_API_KEY=your-key
streamlit run app.py
```
Without a key, the app still shows the retrieved passages.

## Tech
Python, sentence-transformers, pypdf, scikit-learn (baseline), Streamlit, Google Gemini API
