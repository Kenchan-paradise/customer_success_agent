import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

mock_faq = """
Company: Northwind Coffee Subscriptions

FAQ:
1. To reset your password, go to Settings > Account > "Forgot Password" and an email link will be sent within 5 minutes.
2. Subscriptions can be paused (not just cancelled) for up to 3 months via Settings > Subscription > Pause.
3. Refunds are issued only within 14 days of delivery, and only for unopened bags.
4. Shipping takes 3-5 business days within Finland, 7-10 days for the rest of the EU.
"""

system_prompt = f"""You are customer support agent for Northwind Coffee Subscriptions.
Answer customer questions using ONLY the information in the FAQ below.
If the answer isn't in the FAQ, say you don't know and offer to escalate to a human.

FAQ:
{mock_faq}
"""

conversation = [] #this list is the memory - we keep appending to it as the conversation goes on

print("Chat with the support agent.\nType 'quit' to exit.\nType 'history' to view conversation.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    if user_input.lower() == "history":
        print("\n--- Conversation so far ---")
        for msg in conversation:
            print(f"{msg['role'].upper()}: {msg['content']}")
        print("--- End ---\n")
        continue # skip calling the API, go back to ask for input

    conversation.append({"role": "user", "content": user_input})

    print("\nAgent: ", end="", flush=True) # no newline yet - text will print right after


    with client.messages.stream(
        model = "claude-haiku-4-5-20251001",
        max_tokens = 300,
        system = system_prompt,
        messages = conversation
    ) as stream:
        full_reply = ""
        for text in stream.text_stream:
            print(text, end="", flush=True)
            full_reply += text

    print("\n") # newline after the full reply is done

    conversation.append({"role": "assistant", "content": full_reply})