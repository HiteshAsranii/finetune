"""
Upload fine-tuned LoRA adapters to Hugging Face Hub.

Requirements:
    pip install huggingface_hub
    huggingface-cli login
"""

from huggingface_hub import HfApi, create_repo
import os

# ============================================================================
# CONFIGURATION
# ============================================================================

LORA_ADAPTER_PATH = "./qwen_tool_calling_lora/final_adapters"  # Path to saved LoRA adapters
HF_USERNAME = "YOUR_HF_USERNAME"  # Replace with your Hugging Face username
REPO_NAME = "qwen2.5-0.5b-tool-calling-lora"  # Name for your model repo
PRIVATE = False  # Set to True if you want a private repo

# ============================================================================
# UPLOAD FUNCTION
# ============================================================================

def upload_to_hf():
    """
    Upload LoRA adapters to Hugging Face Hub.
    """
    # Create full repo ID
    repo_id = f"{HF_USERNAME}/{REPO_NAME}"

    print("=" * 80)
    print("Uploading LoRA Adapters to Hugging Face Hub")
    print("=" * 80)

    # Check if adapters exist
    if not os.path.exists(LORA_ADAPTER_PATH):
        print(f"\n❌ Error: LoRA adapters not found at {LORA_ADAPTER_PATH}")
        print("Make sure training has completed successfully.")
        return

    print(f"\n📁 Adapter path: {LORA_ADAPTER_PATH}")
    print(f"📦 Target repo: {repo_id}")
    print(f"🔒 Private: {PRIVATE}")

    try:
        # Create repository
        print("\n[1/2] Creating/accessing repository...")
        create_repo(
            repo_id=repo_id,
            private=PRIVATE,
            exist_ok=True,  # Don't error if repo already exists
            repo_type="model"
        )
        print(f"✅ Repository ready: https://huggingface.co/{repo_id}")

        # Upload files
        print("\n[2/2] Uploading files...")
        api = HfApi()
        api.upload_folder(
            folder_path=LORA_ADAPTER_PATH,
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload QLoRA fine-tuned adapters for tool calling"
        )

        print("\n" + "=" * 80)
        print("✅ Upload complete!")
        print("=" * 80)
        print(f"\n🔗 Model URL: https://huggingface.co/{repo_id}")
        print(f"\n📝 To use your fine-tuned model:")
        print(f"   from peft import PeftModel")
        print(f"   from transformers import AutoModelForCausalLM")
        print(f"   ")
        print(f"   base_model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')")
        print(f"   model = PeftModel.from_pretrained(base_model, '{repo_id}')")
        print("=" * 80)

    except Exception as e:
        print(f"\n❌ Error during upload: {e}")
        print("\nMake sure you're logged in:")
        print("  huggingface-cli login")


if __name__ == "__main__":
    # Check if user has configured their username
    if HF_USERNAME == "YOUR_HF_USERNAME":
        print("=" * 80)
        print("⚠️  CONFIGURATION REQUIRED")
        print("=" * 80)
        print("\nPlease edit this script and set:")
        print("  HF_USERNAME = 'your_actual_username'")
        print("\nThen make sure you're logged in:")
        print("  huggingface-cli login")
        print("=" * 80)
    else:
        upload_to_hf()
