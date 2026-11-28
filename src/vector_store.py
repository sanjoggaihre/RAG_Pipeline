import numpy as np
import chromadb
import os
import uuid # any entry on the vector database will have a unique id, so we can use uuid to generate unique ids for each chunk
from typing import List, Dict, Any, Tuple
from data_loader import process_all_pdfs_in_directory
from embedding import EmbeddingManager

class VectorStore:
    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "../data/vector_store"):

        """
        Initialize the vector store with a specified collection name (pdf_documents) and persistence directory.
        If the collection does not exist, it will be created. If it exists, it will be used.
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory #saving the vector store to a directory for persistence
        self.client = None # ChromaDB client
        self.collection = None # ChromaDB collection
        self._initialize_store() # Initialize the vector store

    def _initialize_store(self):
        """
        Initialize the ChromaDB client and collection. If the collection does not exist, create it.
        """
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            #Get or create the collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={
                    "description": "Collection of PDF document embeddings for RAG pipeline.",
                    "hnsw:space": "cosine",  # Use cosine similarity for nearest neighbor search
                    }                
                )
            
            print(f"Vector store initialized with collection: {self.collection_name} at {self.persist_directory}")
            print(f"Collection metadata: {self.collection.metadata}")
            print(f"Existing document in the collection: {self.collection.count()} entries")

        except Exception as e:
            print(f"Error initializing vector store: {e}")
            raise

    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray):
        """
        Add documents and their corresponding embeddings to the vector store.
        Each document should be a dictionary containing 'id', 'content', and 'metadata'.
        """
        try:
            if not self.collection:
                raise ValueError("Vector store is not initialized.")
            
            if len(documents) != embeddings.shape[0]:
                raise ValueError("Number of documents and embeddings must match.")
            
            print(f"Adding {len(documents)} documents to the vector store.")

            ids = []
            metadatas = []
            documents_text = []
            embedding_list = []
            for i, (doc, emb) in enumerate(zip(documents, embeddings)):
                doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"  # Generate a unique ID for each document
                ids.append(doc_id)

                # Prepare metadata 
                metadata = dict(doc.metadata)  # Copy metadata from the document
                metadata['doc_index'] = i  # Add index for reference
                metadata['content_length'] = len(doc.page_content)  # Add content length for reference
                metadatas.append(metadata)

                # Prepare document text
                documents_text.append(doc.page_content)

                # Prepare embeddings
                embedding_list.append(emb.tolist())  # Convert numpy array to list for ChromaDB

            # Add to the collection
            self.collection.add(
                ids=ids,
                metadatas=metadatas,
                documents=documents_text,
                embeddings=embedding_list
            )
            print(f"Added {len(documents)} documents to the vector store.")
            print(f"Total documents in the collection after addition: {self.collection.count()} entries")
        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise

#Example usage
if __name__ == "__main__":
    docs = process_all_pdfs_in_directory("data/pdf")
    vector_store = VectorStore()
    embedding_manager = EmbeddingManager()
    chunks = embedding_manager.split_documents(docs) #perform chunking
    embeddings = embedding_manager.generate_embeddings(chunks)
    vector_store.add_documents(chunks, embeddings)


