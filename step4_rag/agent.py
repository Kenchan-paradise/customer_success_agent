import os
import json
from dotenv import load_dotenv
from anthropic import Anthropic
from summariser import summarise_conversation
from retriever import retrieve_context

#----Load environment
load_dotenv("../.env") # .env is one level up, in agent-learning/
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
    },
    {
        "name": "save_session_summary",
        "description": "Save a summary of the current support session to a file. Call this when the customer says goodbye or ends the conversation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "A one_paragraph summary of the entire conversation: what the customer asked, what was looked up, and what the agent told them."
                }
            },
            "required": ["summary"]
        }
    }
]

#____Tool executor
def get_order_status(order_id):
    order = mock_orders.get(order_id)
    if order:
        return f"Order {order_id}: {order['items']} - Status: {order['status']} - ETA: {order['eta']}"
    else:
        return f"No order found with ID {order_id}."

def save_session_summary(summary):
    from datetime import datetime
    sessions_dir = os.path.join(current_dir, "sessions")
    os.makedirs(sessions_dir, exist_ok = True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"session_{timestamp}.json"
    filepath = os.path.join(sessions_dir, filename)

    data = {
        "timestamp": datetime.now().isoformat(),
        "summary": summary
    }

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)
    
    return f"Session summary saved to {filename}."

#____System prompt prompt (now built per-turn using retrieved context)
def build_system_prompt(user_question):
    context = retrieve_context(user_question)
    return f"""You are a customer support agent for Northwind Coffee Subscriptions.
When a customer asks about an order, use the get_order_status tool to look it up.
When the customer says goodbye or ends the conversation, call save_session_summary
with a one-paragraph summary of what was discussed before giving your farewell reply.
Always be friendly and specific in your final reply.
If a conversation summary is provided at the start, treat it as accurate context.

Use the following retrieved documentation to answer general questions about products, policies, or shipping.
If the documentation doesn't contain the answer, say you don't know and offer to excalate to a human.

Retrieved documentation:
{context}
"""

#____Agent loop
conversation = []
turn_count = 0
summary = ""

SUMMARISE_AFTER = 2 #start Summarising from turn 2 onwards

print("Northwind Coffee Support. Type 'quit' to exit.\n")

while True:
    user_input = input("You: ")
    
    if user_input.lower() == "quit":
        #Let the model say goodbye and trigger the save tool
        conversation.append({"role": "user", "content": "I'm done goodbye. (System: you Must call save_session_summary now before replying.)"})
        system_prompt = build_system_prompt("goodbye session summary") 
        response = client.messages.create(
            model = "claude-haiku-4-5-20251001",
            max_tokens = 300,
            system = system_prompt,
            tools = tools,
            messages = conversation
        )
        # debug line - print(f"[DEBUG stop_reason: {response.stop_reason}]")
        # debug line - print(f"[DEBUG content types: {[b.type for b in response.content]}]")
        
        #Run tool use loop one last time (handles save_session_summary)
        while response.stop_reason == "tool_use":
            tool_use_block = next(b for b in response.content if b.type == "tool_use")
            tool_name = tool_use_block.name
            tool_args = tool_use_block.input

            if tool_name == "get_order_status":
                tool_result = get_order_status(tool_args["order_id"])
            elif tool_name == "save_session_summary":
                tool_result = save_session_summary(tool_args["summary"])
            else:
                tool_result = "Tool not found."
            
            conversation.append({"role": "assistant", "content": response.content})
            conversation.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id" : tool_use_block.id,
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
        
        final_reply = next(b.text for b in response.content if b.type == "text")
        print(f"Agent: {final_reply}\n")
        break

    turn_count += 1

    #____Build messages to send
    if turn_count > SUMMARISE_AFTER and conversation:
        #debug line - print("\n[Summarising conversation history...]\n")
        summary = summarise_conversation(conversation, client)
        #debug line -print(f"[Summary: {summary}]\n")

        #replace full history with summary + latest message
        messages_to_send = [
            {
                "role": "user",
                "content": f"[Conversation so far]: {summary}\n\n[New message]: {user_input}"
            }
        ]
    else:
        #Turn 1 and 2: send full history as normal
        conversation.append({"role": "user", "content": user_input})
        messages_to_send = conversation

    system_prompt = build_system_prompt(user_input)

    # ____First API Call
    response = client.messages.create(
        model = "claude-haiku-4-5-20251001",
        max_tokens = 300,
        system = system_prompt,
        tools = tools,
        messages = messages_to_send
    )

    #____Tool use loop
    while response.stop_reason == "tool_use":
        tool_use_block = next(b for b in response.content if b.type == "tool_use")
        tool_name = tool_use_block.name
        tool_args = tool_use_block.input

        #debug line - print(f"\n[Model requested tool: {tool_name}({tool_args})]")

        if tool_name == "get_order_status":
            tool_result = get_order_status(tool_args["order_id"])
        elif tool_name == "save_session_summary":
            tool_result = save_session_summary(tool_args["summary"])
        else:
            tool_result = "Tool not found."
        
        #debug line - print(f"[Tool returned: {tool_result}]\n")

        messages_to_send.append({"role": "assistant", "content": response.content})
        messages_to_send.append({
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
            messages = messages_to_send
        )
    #____Final text answer
    final_reply = next(b.text for b in response.content if b.type == "text")
    print(f"Agent: {final_reply}\n")

    #____Update full conversation history
    if turn_count <= SUMMARISE_AFTER:
        conversation.append({"role": "assistant", "content": final_reply})
    else:
        #After summarisation kicks in, store the summarised turn
        conversation = [
            {"role": "user", "content": f"[Summary so far]: {summary}\n\n[Latest]: {user_input}"},
            {"role": "assistant", "content": final_reply}
        ]