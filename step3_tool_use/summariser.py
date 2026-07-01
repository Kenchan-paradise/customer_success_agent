import os
from anthropic import Anthropic

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def summarise_conversation(conversation):
    """
    Takes a conversation and returns a one-paragraph summary string.
    """
    if not conversation:
        return ""

    formatted = ""
    for msg in conversation:
        role = msg["role"].upper()
        if isinstance(msg["content"], str):
            formatted += f"{role}: {msg['content']}\n"
        elif isinstance(msg["content"], list):
            for block in msg["content"]:
                if isinstance(block, dict) and block.get("type") == "text":
                    formatted += f"{role}: {block['text']}\n"
    
    response = client.messages.create(
        model = "claude-haiku-4-5-20251001",
        max_tokens = 200,
        messages = [{
            "role": "user",
            "content": f"""Summarise the following customer support conversation
            into one concise paragraph. Capture: what the customer asked, 
            what was looked up and checked, and what the agent told them.

            Conversation:
            {formatted}
            Reply with only the summary paragraph, nothing else."""

        }]
    )

    return response.content[0].text

