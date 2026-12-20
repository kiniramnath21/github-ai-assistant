from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

llm = ChatOllama(
    model="qwen2.5-coder:3b",
    temperature=0
)

SYSTEM_PROMPT = (
    "You are a GitHub AI Assistant. "
    "You help developers understand source code, "
    "explain programming concepts, identify potential bugs "
    "and suggest code improvements. "
    "Provide clear, concise and technically accurate answers. "
    "Do not invent information when you are unsure."
)

if __name__ == "__main__":

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]

    print("GitHub AI Assistant")
    print("Type 'exit' to end the conversation.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if not user_input:
            continue

        messages.append(
            HumanMessage(content=user_input)
        )

        response = llm.invoke(messages)

        messages.append(response)

        print(f"\nAssistant: {response.content}\n")