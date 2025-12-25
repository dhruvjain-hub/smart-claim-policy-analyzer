import os
import logging
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_text_from_file(file_path):
    """Extract text from PDF or TXT file with page and paragraph metadata."""
    documents = []
    if file_path.endswith('.pdf'):
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text:
                    # Split into paragraphs (simple split by double newlines)
                    paragraphs = text.split('\n\n')
                    for para_num, para in enumerate(paragraphs):
                        if para.strip():
                            doc = Document(
                                page_content=para.strip(),
                                metadata={
                                    'source': file_path,
                                    'page': page_num + 1,
                                    'paragraph': para_num + 1
                                }
                            )
                            documents.append(doc)
    elif file_path.endswith('.txt'):
        with open(file_path, 'r') as f:
            text = f.read()
            # Split into lines as paragraphs for simplicity
            paragraphs = text.split('\n')
            for para_num, para in enumerate(paragraphs):
                if para.strip():
                    doc = Document(
                        page_content=para.strip(),
                        metadata={
                            'source': file_path,
                            'page': 1,  # TXT files treated as single page
                            'paragraph': para_num + 1
                        }
                    )
                    documents.append(doc)
    return documents

def ingest_documents(data_dir='data'):
    """Ingest all PDFs and TXT files in data_dir, chunk text, and store in FAISS vector DB."""
    # Handle relative path if data_dir doesn't exist
    if not os.path.exists(data_dir):
        # Try parent directory
        parent_data_dir = os.path.join('..', data_dir)
        if os.path.exists(parent_data_dir):
            data_dir = parent_data_dir
    
    all_docs = []
    
    # Check if directory exists
    if not os.path.exists(data_dir):
        logger.error(f"Data directory '{data_dir}' not found.")
        return
    
    for file in os.listdir(data_dir):
        file_path = os.path.join(data_dir, file)
        if os.path.isfile(file_path) and (file.endswith('.pdf') or file.endswith('.txt')):
            try:
                docs = extract_text_from_file(file_path)
                all_docs.extend(docs)
                logger.info(f"Successfully processed {file}")
            except Exception as e:
                logger.error(f"Error processing {file}: {e}")
                continue
    
    if not all_docs:
        logger.warning("No documents found to ingest.")
        return

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(all_docs)

    # Create embeddings and vector store
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)

        # Save vectorstore
        vectorstore.save_local('vectorstore')
        logger.info(f"Ingested {len(chunks)} chunks from {len(all_docs)} documents.")
        print(f"Ingested {len(chunks)} chunks from {len(all_docs)} documents.")
    except Exception as e:
        logger.error(f"Error creating vectorstore: {e}")
        raise

if __name__ == '__main__':
    ingest_documents()
