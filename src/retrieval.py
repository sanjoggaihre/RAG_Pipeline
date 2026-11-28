from typing import List, Dict, Any, Tuple
from data_loader import process_all_pdfs_in_directory
from embedding import EmbeddingManager
from vector_store import VectorStore

class RAGRetrieval:
    '''
    Handles query-based retrieval from the vector store using embeddings and cosine similarity.
    Args:
        embedding_manager (EmbeddingManager): An instance of the EmbeddingManager class for generating embeddings.
        vector_store (VectorStore): Vector store containing document embeddings for retrieval.
    '''
    def __init__(self, embedding_manager: EmbeddingManager, vector_store: VectorStore):
        self.embedding_manager = embedding_manager
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Retrieve the most relevant documents from the vector store based on the query.
        Args:
            query (str): The input query string for retrieval.
            top_k (int): The number of top relevant documents to retrieve.
            score_threshold (float): The minimum score threshold for a document to be considered relevant.
        """

        print(f"Retrieving documents for query: '{query}' \n top_k={top_k} and score_threshold={score_threshold}")

        # Generate embeddings for the query
        query_embedding = self.embedding_manager.generate_query_embedding(query)

        try:
            # Retrieve documents from the vector store
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )

            #Process results to filter based on score_threshold
            retrieved_docs = []
            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]  # Assuming distances are returned as a list
                ids = results['ids'][0]

                for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
                    # Convert distance to similarity score (assuming distance is in [0, 1])
                    similarity_score = 1 - distance  # Convert distance to similarity score

                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            "id": doc_id,
                            "content": document,
                            "metadata": metadata,
                            "similarity_score": similarity_score,
                            'distance': distance,
                            'rank': i + 1  # Rank based on order of retrieval
                        })

                print(f"Retrieved {len(retrieved_docs)} documents above the score threshold of {score_threshold}.")
            else:
                print("No documents retrieved from the vector store.")

            return retrieved_docs
        
        except Exception as e:
            print(f"Error retrieving documents: {e}")
            return []
        
if __name__ == "__main__":
    embedding_manager = EmbeddingManager()
    vector_store = VectorStore()
    rag_retrieval = RAGRetrieval(embedding_manager, vector_store)
    print(rag_retrieval.retrieve("What is attention is all you need"))