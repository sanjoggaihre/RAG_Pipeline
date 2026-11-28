# Reading the data.

import os
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader


# Fallback titles for PDFs whose metadata has no title
PAPER_TITLES = {
    "ViT.pdf": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
    "embedding.pdf": "Word Embeddings: A Survey",
}

# Read all pdf inside the directory
def process_all_pdfs_in_directory(directory_path):
    pdf_documents = []
    pdf_file_count = len([filename for filename in os.listdir(directory_path) if filename.endswith(".pdf")])
    print(f'Total PDF files found: {pdf_file_count}')
    for filename in os.listdir(directory_path):
        if filename.endswith(".pdf"):
            print(f'Processing file: {filename}')
            file_path = os.path.join(directory_path, filename)
            loader = PyMuPDFLoader(file_path)
            documents = loader.load()
            pdf_title = documents[0].metadata.get("title", "").strip() if documents else ""
            title = pdf_title or PAPER_TITLES.get(filename) or filename.removesuffix(".pdf") #Title will look for paper tile, if its not found then it looks for PAPER_TITLES.get(filename). It it didn't found anything on PAPER_TITLES dict, then it will place the filename as the title by removing .pdf
            # Add source information to metadata
            for doc in documents:
                doc.metadata["source_file"] = filename
                doc.metadata["file_type"] = "pdf"
                doc.metadata["paper_title"] = title
            pdf_documents.extend(documents)
            print(f'Loaded {len(documents)} pages from {filename}')
    print(f'Total PDF documents loaded: {len(pdf_documents)}')
    return pdf_documents


#Example usage
if __name__ == "__main__":
    directory_path = "data/pdf"  # Change this to your directory containing PDF files
    pdf_documents = process_all_pdfs_in_directory(directory_path)
    print(f'Final count of documents: {len(pdf_documents)}')
    seen = {}
    for d in pdf_documents:
        seen[d.metadata["source_file"]] = d.metadata["paper_title"]
    print(seen)
