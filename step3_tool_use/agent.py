import os
import json
from dotenv import load_dotenv
from anthropic import Anthropic

#----Load environment
load_dotenv("--/.env") # .env is one level up, in agent-learning/
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

#____Load mock database from JSON file
current_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(current_dir, "orders.json")) as f:
    mock_orders = json.load(f)

#____Tool definition
tools = [
    {
        "name": "get_order_status",
        "description": "Look up the current status of a customer order by order ID. Use this whenever a customer asks about their order, delivery, or shipment.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": " The order ID number, e.g. '101'"
                }
            },
            "required": ["order_id"]
        }
    }
]

#____Tool executor
def get_order_status(order_id):
    order = mock_orders.get(order_id)
    if order:
        return f"Order {order_id}: {order['item']} - Status: {order['status']} - ETA: {order['eta']}"
    else:
        return f"No order found with ID {order_id}."

#____System prompt
system_prompt = """You are a customer support agent for Northwind Coffee Subscriptions.
When a customer asks about an order, use the get_order_status tool to look it up.
Always be friendly and specific in your final reply."""

#____Agent loop
conversation = []

print("Northwind Coffee Support. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "quit":
        break

    conversation.append({"role": "user", "content": user_input})

    response = client.messages.create(
        model = "claude-haiku-4-5-20251001",
        max_tokens = 300,
        system = system_prompt,
        tools = tools,
        messages = conversation
    )

    while response.stop_reason == "tool_use":
        tool_use_block = next(b for b in response.content if b.type == "tool_use")
        tool_name = tool_use_block.tool.name
        tool_args = tool_use_block.input

        print(f"\n[Model requested tool: {tool_name}({tool_args})]")

        if tool_name == "get_order_status":
            tool_result = get_order_status(tool_args["order_id"])
        else:
            tool_result = "Tool not found."
        
        print(f"[Tool returned: {tool_result}]\n")

        conversation.append({"role": "assistant", "content": response.content})
        conversation.append({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": tool_use_block.id,
                "content": tool_result
            }]
        })

        response = client.messages.create(
            model = "claude-haiku-4-5-20251001",
            max_tokens = 300,
            system = system_prompt,
            tools = tools,
            messages = conversation
        )
    #Final text answer
    final_reply = next(b.text for b in response.content if b.type == "text")
    print(f"Agent: {final_reply}\n")
    conversation.append({"role": "assistant", "content": response.content})