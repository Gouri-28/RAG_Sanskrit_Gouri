from rag_pipeline import answer_question

print("📘 Sanskrit RAG System Ready")
print("Type your question in Sanskrit (type 'exit' to stop)\n")

while True:
    question = input("❓ प्रश्नः: ")
    if question.lower() == "exit":
        break

    answer = answer_question(question)
    print("✅ उत्तरः:", answer)
    print("-" * 50)
