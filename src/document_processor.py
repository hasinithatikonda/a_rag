import os
import shutil
import time
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.logger import get_logger

logger = get_logger(__name__)

TEMP_DIR = os.path.join(os.getcwd(), "temp_uploads")

def clean_temp_dir():
    """Wipes the temporary upload folder inside the workspace."""
    if os.path.exists(TEMP_DIR):
        try:
            shutil.rmtree(TEMP_DIR)
            logger.info("Temporary uploads directory cleaned successfully.")
        except Exception as e:
            logger.warning(f"Could not clean temporary uploads directory: {e}")

def process_uploaded_file(
    file_name: str, 
    file_bytes: bytes, 
    chunk_size: int = 1000, 
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Saves an uploaded file to a local temp folder, loads it using standard LangChain loaders,
    splits it into chunks, appends metadata, and deletes the temporary file.
    
    Args:
        file_name: The original name of the file.
        file_bytes: The binary content of the file.
        chunk_size: Characters per text chunk.
        chunk_overlap: Overlapping characters between adjacent chunks.
        
    Returns:
        List[Document]: List of split document chunks with metadata.
    """
    if not os.path.exists(TEMP_DIR):
        os.makedirs(TEMP_DIR)
        
    temp_file_path = os.path.join(TEMP_DIR, file_name)
    
    # Save the file locally in the temp directory
    try:
        with open(temp_file_path, "wb") as f:
            f.write(file_bytes)
    except Exception as e:
        logger.error(f"Error saving temp file {file_name}: {e}")
        raise IOError(f"Could not save file {file_name}: {e}")

    # Determine file type and load
    file_ext = os.path.splitext(file_name)[1].lower()
    documents: List[Document] = []
    
    try:
        if file_ext == ".pdf":
            loader = PyPDFLoader(temp_file_path)
            documents = loader.load()
        elif file_ext == ".docx":
            loader = Docx2txtLoader(temp_file_path)
            documents = loader.load()
        elif file_ext == ".txt":
            loader = TextLoader(temp_file_path, encoding="utf-8")
            documents = loader.load()
        else:
            raise ValueError(f"Unsupported file format: {file_ext}")
            
        logger.info(f"Loaded {len(documents)} pages/sections from {file_name}")
    except Exception as e:
        logger.error(f"Error reading file {file_name}: {str(e)}")
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        raise e

    # Clean up the file immediately after loading
    if os.path.exists(temp_file_path):
        try:
            os.remove(temp_file_path)
        except Exception as e:
            logger.warning(f"Could not remove temp file {temp_file_path}: {e}")

    if not documents:
        return []

    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True
    )
    
    raw_chunks = text_splitter.split_documents(documents)
    
    # Enrich metadata
    processed_chunks = []
    for idx, chunk in enumerate(raw_chunks):
        # We preserve existing metadata (like page number from PDF loader)
        # and add additional tracking metadata
        metadata = chunk.metadata.copy()
        metadata.update({
            "source": file_name,
            "file_type": file_ext.replace(".", ""),
            "chunk_index": idx,
            "upload_timestamp": time.time(),
            "char_count": len(chunk.page_content)
        })
        
        processed_chunks.append(
            Document(
                page_content=chunk.page_content,
                metadata=metadata
            )
        )
        
    logger.info(f"Split {file_name} into {len(processed_chunks)} chunks (size={chunk_size}, overlap={chunk_overlap}).")
    return processed_chunks
