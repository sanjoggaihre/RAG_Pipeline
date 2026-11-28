# RAG Pipeline: Question Answering over Research Papers

A Retrieval-Augmented Generation (RAG) pipeline built from scratch. It loads PDF research papers, splits them into chunks, embeds them with Sentence Transformers, stores the vectors in ChromaDB, and answers questions with Google Gemini using the retrieved chunks as context.

## How it works

```
PDFs ──► Load (PyMuPDF) ──► Chunk (1000 chars, 200 overlap) ──► Embed (all-MiniLM-L6-v2, 384-d)
                                                                         │
                                                                         ▼
Answer ◄── Gemini LLM ◄── Prompt (question + top-k chunks) ◄── ChromaDB (cosine similarity)
```

1. **Ingestion:** every PDF in `data/pdf/` is loaded page by page. The file name and type are added to each page's metadata.
2. **Chunking:** `RecursiveCharacterTextSplitter` splits pages into overlapping chunks so that no single passage is cut off without context.
3. **Embedding:** each chunk is encoded into a 384-dimensional vector with `sentence-transformers/all-MiniLM-L6-v2`.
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

## Next steps

- [ ] Add a title header to each chunk before embedding to improve retrieval by paper
- [ ] Re-rank results with a cross-encoder
- [ ] Hybrid search (BM25 + vector)
- [ ] Skip re-ingesting documents that are already in the vector store
- [ ] Command-line interface or Streamlit UI for asking questions
