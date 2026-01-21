"""
Test the FINE-TUNED Qwen2.5-0.5B model with LoRA adapters.
Interactive restaurant voice ordering assistant.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import json

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_ADAPTER_HF = "YOUR_HF_USERNAME/qwen2.5-0.5b-tool-calling-lora"  # Replace with your repo
LOCAL_ADAPTER_PATH = "./qwen_tool_calling_lora/final_adapters"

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

def load_finetuned_model(use_local=False):
    """
    Load the fine-tuned model with LoRA adapters.

    Args:
        use_local: If True, load from local path instead of Hugging Face
    """
    print("=" * 80)
    print("Testing FINE-TUNED Model (With LoRA)")
    print("Restaurant Voice Ordering Assistant")
    print("=" * 80)

    # Load base model
    print(f"\n[1/2] Loading base model: {BASE_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_NAME,
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    # Load LoRA adapters
    adapter_path = LOCAL_ADAPTER_PATH if use_local else LORA_ADAPTER_HF
    print(f"[2/2] Loading LoRA adapters from: {adapter_path}")

    model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        torch_dtype=torch.float16
    )

    print("✅ Fine-tuned model loaded successfully\n")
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

        # Check if response contains tool call
        if "<tool_call>" in response:
            print("\n📞 [Tool call detected - In production, this would execute get_item_details()]")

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

        # Check for tool calls
        if "<tool_call>" in response:
            print("📞 [Tool call detected]")

        print("-" * 80)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import sys
    import os

    # Determine if using local or HF adapters
    use_local = "--local" in sys.argv

    if use_local:
        if not os.path.exists(LOCAL_ADAPTER_PATH):
            print("=" * 80)
            print("❌ ERROR: Local adapters not found")
            print("=" * 80)
            print(f"\nPath not found: {LOCAL_ADAPTER_PATH}")
            print("\nMake sure training has completed successfully.")
            print("The training script saves adapters to this location.")
            print("=" * 80)
            sys.exit(1)

        print("📁 Using local adapters\n")
        model, tokenizer = load_finetuned_model(use_local=True)
    else:
        # Check if HF username is configured
        if LORA_ADAPTER_HF.startswith("YOUR_HF_USERNAME"):
            print("=" * 80)
            print("⚠️  CONFIGURATION REQUIRED")
            print("=" * 80)
            print("\nOption 1: Test with local adapters (RECOMMENDED)")
            print("  python test_finetuned_model.py --local")
            print("\nOption 2: Test from Hugging Face")
            print("  1. Edit this script and set:")
            print("     LORA_ADAPTER_HF = 'your_username/your_repo_name'")
            print("  2. Run: python test_finetuned_model.py")
            print("=" * 80)
            sys.exit(1)

        print("☁️  Using Hugging Face adapters\n")
        model, tokenizer = load_finetuned_model(use_local=False)

    # Check if quick test mode
    if "--quick" in sys.argv:
        quick_test(model, tokenizer)
    else:
        interactive_chat(model, tokenizer)

    print("\n" + "=" * 80)
    print("💡 This is the FINE-TUNED model")
    print("   Compare with test_base_model.py to see improvements!")
    print("   Look for proper <tool_call> formatting in responses!")
    print("=" * 80)
