# Reading the data.

import os
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader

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

            # Add source information to metadata
            for doc in documents:
                doc.metadata["source_file"] = filename
                doc.metadata["file_type"] = "pdf"
            pdf_documents.extend(documents)
            print(f'Loaded {len(documents)} pages from {filename}')
    print(f'Total PDF documents loaded: {len(pdf_documents)}')
    return pdf_documents


#Example usage
if __name__ == "__main__":
    directory_path = "data/pdf"  # Change this to your directory containing PDF files
    pdf_documents = process_all_pdfs_in_directory(directory_path)
    print(f'Final count of documents: {len(pdf_documents)}')
