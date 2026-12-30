from src.retriever import HybridRetriever

QUESTIONS = [
    "What is confabulation in generative AI?",
    "What are the core elements of a safety and health program?",
    "How long should I keep business records?",
    "What is an EIN?",
]

if __name__ == "__main__":
    retriever = HybridRetriever()
    for question in QUESTIONS:
        print("\nQUESTION:", question)
        for doc in retriever.search(question, k=2):
            snippet = " ".join(doc.page_content.split())[:140]
            print(f" - {doc.metadata['source']} | page {doc.metadata['page']} | {snippet}")
    print("\nRETRIEVER TEST DONE")
