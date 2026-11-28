# RAG Pipeline: Question Answering over Research Papers

A Retrieval-Augmented Generation (RAG) pipeline built from scratch. It loads PDF research papers, splits them into chunks, embeds them with Sentence Transformers, stores the vectors in ChromaDB, and answers questions with Google Gemini using the retrieved chunks as context.

## How it works

```
PDFs ──► Load (PyMuPDF) ──► Chunk (1000 chars, 200 overlap) ──► Embed (all-MiniLM-L6-v2, 384-d)
                                                                         │
                                                                         ▼
Answer ◄── Gemini LLM ◄── Prompt (question + top-k chunks) ◄── ChromaDB (cosine similarity)
```

1. **Ingestion:** every PDF in `data/pdf/` is loaded page by page. The file name, file type and paper title are added to each page's metadata.
2. **Chunking:** `RecursiveCharacterTextSplitter` splits pages into overlapping chunks so that no single passage is cut off without context.
3. **Embedding:** each chunk gets its paper title as a header (`Paper: <title>`) and is encoded into a 384-dimensional vector with `sentence-transformers/all-MiniLM-L6-v2`.
4. **Vector store:** vectors, chunk text and metadata are saved in a persistent ChromaDB collection that uses cosine distance.
5. **Retrieval:** the question is embedded with the same model, and the `top_k` most similar chunks are returned with similarity scores.
6. **Generation:** the retrieved chunks are passed to Gemini as context. The answer comes back with its source files, page numbers and a confidence score.


## Tech stack

| Component | Tool |
|---|---|
| PDF loading | LangChain `PyMuPDFLoader` |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB (persistent, cosine distance) |
| LLM | Google Gemini via `langchain-google-genai` |

## Challenges and solutions

### 1. Retrieval returned the wrong paper

**Problem:** The question *"What is attention is all you need"* returned 5 chunks from the ViT paper and none from *Attention Is All You Need*.

**Cause:** Each chunk is embedded on its own, and most chunks never mention the name of the paper they come from. The title of *Attention Is All You Need* appears only once, in the first chunk, and that chunk is mostly author names and emails. The embedding model read the question as "something about attention". ViT's chunks use the word "attention" heavily (for example its "Attention Distance" and "Attention Maps" sections), so they scored slightly higher.

**Solution:** I added a title header to every chunk before embedding it (a technique known as *contextual chunk headers*):

**Result:**

| | Top 5 retrieved chunks |
|---|---|
| Before | ViT, ViT, ViT, ViT, ViT |
| After | attention, attention, attention, attention, attention |

### 2. Every query returned 0 documents

**Problem:** Retrieval always reported *"Retrieved 0 documents above the score threshold of 0.5"*.

**Cause:** By default, ChromaDB measures **squared L2 distance**, which ranges from 0 to 4 for normalized embeddings. The code converted distance to similarity with `1 - distance`, a formula that is only correct for cosine distance. Every score came out negative (for example `1 - 1.08 = -0.08`), so the threshold filtered out every result.

**Solution:** I created the collection with `"hnsw:space": "cosine"`, so `1 - distance` gives the real cosine similarity. I also lowered the default threshold, because good matches with `all-MiniLM-L6-v2` usually score around 0.3–0.6. ChromaDB doesn't change the distance metric of a collection that already exists, so the vector store had to be rebuilt.

## Next steps

- [ ] Re-rank results with a cross-encoder
- [ ] Hybrid search (BM25 + vector)
- [ ] Skip re-ingesting documents that are already in the vector store
- [ ] Command-line interface or Streamlit UI for asking questions
