from transformers import pipeline
from langchain.vectorstores import FAISS
from langchain.embeddings import SentenceTransformerEmbeddings

# Load embeddings
embeddings = SentenceTransformerEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Load vector database
vector_db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)


# Load CPU-based LLM
llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-small",
    device=-1
)

def answer_question(question):
    docs = vector_db.similarity_search(question, k=2)

    if not docs:
        return "उत्तरं न प्राप्तम्।"

    # Directly return relevant Sanskrit text
    answer = docs[0].page_content
    return answer
