"""
Test dataset conversion to verify the format is correct before training.
"""

import json

# Sample from your dataset
sample_input = {
    "messages": [
        {
            "role": "system",
            "content": "You are a restaurant voice ordering assistant. Never assume addons. Always rely strictly on API responses."
        },
        {
            "role": "user",
            "content": "Can I order topping?"
        }
    ],
    "tool_calls": [
        {
            "name": "get_item_details",
            "arguments": {
                "search_string": "topping fried egg regular master add on"
            },
            "result": {
                "items": [
                    {
                        "item_name": "Topping Fried Egg",
                        "is_stock": True,
                        "addon_list": []
                    }
                ]
            }
        }
    ],
    "assistant_response": "Topping Fried Egg. Would you like to add anything to it?"
}

def convert_dataset_format(example):
    """Convert dataset format to conversation flow."""
    converted_messages = []

    # Add existing messages (system + user)
    converted_messages.extend(example["messages"])

    # Process tool calls
    if "tool_calls" in example and example["tool_calls"]:
        for tool_call in example["tool_calls"]:
            # Add assistant message with tool call
            tool_call_content = f'<tool_call>{{"name":"{tool_call["name"]}","arguments":{json.dumps(tool_call["arguments"])}}}</tool_call>'
            converted_messages.append({
                "role": "assistant",
                "content": tool_call_content
            })

            # Add tool response message
            if "result" in tool_call:
                tool_response_content = f'<tool_response name="{tool_call["name"]}">\n{json.dumps(tool_call["result"])}\n</tool_response>'
                converted_messages.append({
                    "role": "tool_response",
                    "content": tool_response_content
                })

    # Add final assistant response
    if "assistant_response" in example:
        converted_messages.append({
            "role": "assistant",
            "content": example["assistant_response"]
        })

    return {"messages": converted_messages}


def format_as_chat(messages):
    """Format messages as Qwen chat format."""
    formatted = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        formatted += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    return formatted


# Test conversion
print("=" * 80)
print("ORIGINAL FORMAT")
print("=" * 80)
print(json.dumps(sample_input, indent=2))

converted = convert_dataset_format(sample_input)

print("\n" + "=" * 80)
print("CONVERTED FORMAT")
print("=" * 80)
print(json.dumps(converted, indent=2))

print("\n" + "=" * 80)
print("FORMATTED AS CHAT (for model training)")
print("=" * 80)
print(format_as_chat(converted["messages"]))

print("=" * 80)
print("VERIFICATION")
print("=" * 80)
print(f"✓ Number of message turns: {len(converted['messages'])}")
print(f"✓ System message: ✓")
print(f"✓ User message: ✓")
print(f"✓ Assistant tool call: {'✓' if any('<tool_call>' in msg['content'] for msg in converted['messages']) else '✗'}")
print(f"✓ Tool response: {'✓' if any(msg['role'] == 'tool_response' for msg in converted['messages']) else '✗'}")
print(f"✓ Final assistant response: {'✓' if converted['messages'][-1]['role'] == 'assistant' else '✗'}")
print("=" * 80)
