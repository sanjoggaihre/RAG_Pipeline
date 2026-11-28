from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from data_loader import process_all_pdfs_in_directory

class EmbeddingManager:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        print(f"Loaded embedding model: {self.model_name}")
        print(f"Embedding dimension: {self.model.get_embedding_dimension()}")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    ## Performing chunking on the loaded documents
    def split_documents(self, documents):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size = self.chunk_size,
            chunk_overlap = self.chunk_overlap,
            length_function = len,
            separators=["\n\n", "\n", " ", ""]
        )

        split_docs = text_splitter.split_documents(documents)
        print(f'Split {len(documents)} documents into {len(split_docs)} chunks.')

        return split_docs

    def generate_embeddings(self, chunks: list[str]) -> np.ndarray:
        '''
        Generate embeddings for a list of texts using the loaded model.
        Returns a numpy array of embeddings.
        '''
        texts = [
            f"Paper: {chunk.metadata.get('paper_title', '')}\n\n{chunk.page_content}"
            for chunk in chunks
        ]
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        print(f"Generated embeddings for {len(texts)} texts. Embedding shape: {embeddings.shape}")
        return embeddings
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        embedding = self.model.encode(
            query,
            convert_to_numpy=True
        )
        return embedding
    

#Example usage
if __name__ == "__main__":
    docs = process_all_pdfs_in_directory("data/pdf")
    embedding_manager = EmbeddingManager()
    chunks = embedding_manager.split_documents(docs) #perform chunking
    embeddings = embedding_manager.generate_embeddings(chunks)
    print("Example embedding:", embeddings[0] if len(embeddings) > 0 else None)



    