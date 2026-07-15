from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import warnings

# Silence cosmetic warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) 

def build_vector_db():
    print("Loading PDFs from the 'documents' folder...")
    loader = PyPDFDirectoryLoader("documents")
    documents = loader.load()
    
    if not documents:
        print("Error: No PDFs found!")
        return

    print(f"Successfully loaded {len(documents)} pages.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)

    # ==========================================
    # THE NUKE: Extract, force UTF-8, and rebuild
    # ==========================================
    clean_texts = []
    clean_metadatas = []
    
    for chunk in chunks:
        # 1. Extract raw string
        raw_text = str(chunk.page_content)
        
        # 2. Encode to UTF-8 and decode to ignore/destroy any corrupted characters
        safe_text = raw_text.encode('utf-8', 'ignore').decode('utf-8').strip()
        
        # 3. Only keep chunks with actual substance
        if len(safe_text) > 15:
            clean_texts.append(safe_text)
            clean_metadatas.append(chunk.metadata)

    print(f"Stripped corrupted formatting. Generated {len(clean_texts)} pure text chunks.")
    print("Creating vector embeddings (this may take a moment)...")
    
    # Initialize the embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Use from_texts to bypass Document object bugs entirely
    Chroma.from_texts(
        texts=clean_texts,
        embedding=embeddings,
        metadatas=clean_metadatas,
        persist_directory="./chroma_db"
    )
    print("✅ Vector database created successfully in the 'chroma_db' folder!")

if __name__ == "__main__":
    build_vector_db()