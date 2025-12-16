from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import FAISS
import os

# List of Sanskrit text files
files = [
    "data/murkh_bhrityasya.txt",
    "data/kalidasa.txt",
    "data/ghantakarna_and_bhakta.txt"
]

documents = []

# Load all text files
for file in files:
    loader = TextLoader(file, encoding="utf-8")
    documents.extend(loader.load())

# Split text into small chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# Create embeddings (CPU friendly, multilingual)
embeddings = SentenceTransformerEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Store in FAISS vector database
vector_db = FAISS.from_documents(chunks, embeddings)

# Save database locally
vector_db.save_local("faiss_index")

print("Sanskrit documents processed and stored successfully!")
