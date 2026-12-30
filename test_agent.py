from src.agent import ask

CASES = [
    ("GOOD QUESTION", "What is confabulation in generative AI?"),
    ("OUT OF DOCUMENT QUESTION", "What is the capital of France?"),
]

if __name__ == "__main__":
    for label, question in CASES:
        print("\n" + label)
        print("QUESTION:", question)
        result = ask(question)
        print("TRACE:", " -> ".join(result["trace"]))
        print("RETRIES:", result["retries"])
        print("RELEVANT:", result["relevant"])
        print("GRADER REASON:", result["grader_reason"])
        print("FINAL QUERY:", result["question"])
        print("ANSWER:", result["answer"])
        print("CITATIONS:", result.get("citations", []))
    print("\nAGENT TEST DONE")
