"""
Test the BASE Qwen2.5-0.5B-Instruct model (WITHOUT fine-tuning).
Interactive restaurant voice ordering assistant.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = "You are a restaurant voice ordering assistant. Never assume addons. Always rely strictly on API responses."

TOOL_DEFINITION = {
    "name": "get_item_details",
    "description": "Search for menu items and get their details including stock status and available addons",
    "parameters": {
        "type": "object",
        "properties": {
            "search_string": {
                "type": "string",
                "description": "The search string to find menu items"
            }
        },
        "required": ["search_string"]
    }
}

# ============================================================================
# LOAD MODEL
# ============================================================================

def load_base_model():
    """Load the base model without any fine-tuning."""
    print("=" * 80)
    print("Testing BASE Model (No Fine-tuning)")
    print("Restaurant Voice Ordering Assistant")
    print("=" * 80)
    print(f"\n📦 Loading model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    print("✅ Model loaded successfully\n")
    return model, tokenizer


# ============================================================================
# CHAT FUNCTION
# ============================================================================

def format_chat_prompt(conversation_history):
    """Format conversation history into chat template."""
    formatted = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"

    for msg in conversation_history:
        role = msg["role"]
        content = msg["content"]
        formatted += f"<|im_start|>{role}\n{content}<|im_end|>\n"

    formatted += "<|im_start|>assistant\n"
    return formatted


def generate_response(model, tokenizer, conversation_history):
    """Generate assistant response."""
    prompt = format_chat_prompt(conversation_history)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.encode("<|im_end|>")[0] if "<|im_end|>" in tokenizer.get_vocab() else tokenizer.eos_token_id
        )

    # Decode only the new tokens
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=False)

    # Clean up response
    response = response.replace("<|im_end|>", "").strip()

    return response


# ============================================================================
# INTERACTIVE CHAT
# ============================================================================

def interactive_chat(model, tokenizer):
    """Run interactive chat session."""
    print("=" * 80)
    print("INTERACTIVE RESTAURANT ORDERING CHAT")
    print("=" * 80)
    print(f"\n🍽️  System: {SYSTEM_PROMPT}")
    print(f"\n🔧 Available Function: {TOOL_DEFINITION['name']}")
    print(f"   Description: {TOOL_DEFINITION['description']}")
    print(f"   Parameters: search_string (required)\n")
    print("=" * 80)
    print("\nType your order requests below. Type 'quit' to exit.\n")
    print("Example queries:")
    print("  - Can I order topping?")
    print("  - I want a pizza with extra cheese")
    print("  - Do you have fried egg topping?")
    print("\n" + "=" * 80 + "\n")

    conversation_history = []

    while True:
        # Get user input
        user_input = input("👤 You: ").strip()

        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        # Add user message to history
        conversation_history.append({"role": "user", "content": user_input})

        # Generate response
        print("🤖 Assistant: ", end="", flush=True)
        response = generate_response(model, tokenizer, conversation_history)
        print(response)

        # Add assistant response to history
        conversation_history.append({"role": "assistant", "content": response})

        print()  # Empty line for readability


# ============================================================================
# QUICK TEST MODE
# ============================================================================

def quick_test(model, tokenizer):
    """Run quick test with predefined queries."""
    print("=" * 80)
    print("QUICK TEST MODE")
    print("=" * 80)

    test_queries = [
        "Can I order topping?",
        "I want a fried egg topping",
        "Do you have any pizza toppings available?"
    ]

    for i, query in enumerate(test_queries, 1):
        print(f"\n[Test {i}/{len(test_queries)}]")
        print(f"👤 User: {query}")

        conversation = [{"role": "user", "content": query}]
        response = generate_response(model, tokenizer, conversation)

        print(f"🤖 Assistant: {response}")
        print("-" * 80)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import sys

    # Load model
    model, tokenizer = load_base_model()

    # Check if quick test mode
    if "--quick" in sys.argv:
        quick_test(model, tokenizer)
    else:
        interactive_chat(model, tokenizer)

    print("\n" + "=" * 80)
    print("💡 This is the BASE model (no fine-tuning)")
    print("   Compare with test_finetuned_model.py to see improvements!")
    print("=" * 80)
