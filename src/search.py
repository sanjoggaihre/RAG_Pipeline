### Simple RAG Retrieval Pipeline with Gemini API

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from embedding import EmbeddingManager
from vector_store import VectorStore
from retrieval import RAGRetrieval

load_dotenv()  # Load environment variables from .env file

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
                                    api_key = GEMINI_API_KEY,
                                    model = "gemini-3.5-flash-lite",
                                    temperature = 0.1, 
                                    max_tokens = 1024
                                    )


## Simple RAG Function: Retrieve context + Generate answer using Gemini API
def rag_simple(query, retriever, llm, top_k = 5):
    #retireve the context
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join([f"Context {i+1}:\n{res['content']}" for i, res in enumerate(results)])
    if not context:
        return "No relevant context found for the query."
    
    # Generate answer using Gemini API
    prompt = f"""Answer the following question based on the provided context:
        \n Context: {context}
        \n Question: {query}
        \n Answer:
    """

    answer = llm.invoke([prompt.format(query=query, context=context)])
    return answer.content

def rag_enhanced(query, retriever, llm, top_k = 5, score_threshold = 0.0, return_context = False):
    # Retrieve the context
    results = retriever.retrieve(query, top_k=top_k, score_threshold=score_threshold)

    if not results:
        return "No relevant context found for the query."
    
    context = "\n\n".join([f"Context {i+1}:\n{res['content']}" for i, res in enumerate(results)])
    
    sources = [{
        'source': res['metadata'].get('source_file', 'Unknown'),
        'page': res['metadata'].get('page', 'Unknown'),
        'similarity_score': res['similarity_score'],
        'preview': res['content'][:200] + '....'  # First 200 characters of the content
    } for res in results]

    confidence = max(res['similarity_score'] for res in results) if results else 0.0

    # Generate answer using Gemini API
    prompt = f"""Answer the following question based on the provided context:
    \n{context}
    \nQuestion: {query}
    \nAnswer:
    """

    answer = llm.invoke([prompt.format(query=query, context=context)])

    output = {
        'answer': answer.content,
        'confidence': confidence,
        'sources': sources
    }

    if return_context:
        output['context'] = context
        
    return output



if __name__ == "__main__":
    embedding_manager = EmbeddingManager()
    vector_store = VectorStore()
    rag_retrieval = RAGRetrieval(embedding_manager, vector_store)
    result = rag_enhanced("What is attention mechanism", rag_retrieval, llm)
    print('Answer: ', result['answer'][0]['text'])
    print('Confidence: ', result['confidence'])
    print('Sources: ')
    for source in result['sources']:
        print(f" - {source['source']} (Page: {source['page']}, Similarity: {source['similarity_score']})")
    if 'context' in result:
        print('Context: ', result['context'])