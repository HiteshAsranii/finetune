"""
QLoRA Fine-tuning Script for Tool-Calling Behavior
Model: Qwen/Qwen2.5-1.5B-Instruct
Hardware: RTX 3060 (4GB VRAM)

This script trains ONLY on assistant outputs (tool calls + final responses)
and masks loss for system, user, and tool_response messages.
"""

import json
import torch
from typing import List, Dict, Any
from dataclasses import dataclass
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import os

# Set PyTorch memory allocation config to reduce fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # Smaller 500M model for 4GB GPU
DATASET_PATH = "./synthetic_finetune_dataset(1).jsonl"
OUTPUT_DIR = "./qwen_tool_calling_lora"
MAX_LENGTH = 384  # Further reduced for faster training
MAX_SAMPLES = 500 # Limit dataset size for faster training (set to None for full dataset)

# LoRA Configuration
LORA_R = 8  # Reduced for 4GB VRAM (was 16)
LORA_ALPHA = 16  # Reduced proportionally (was 32)
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]  # Attention layers only

# Training Configuration
BATCH_SIZE = 1  # Per device batch size (small for 4GB VRAM)
GRADIENT_ACCUMULATION_STEPS = 16  # Reduced for faster iterations
LEARNING_RATE = 2e-4
NUM_EPOCHS = 2  # Reduced from 3 for faster training
WARMUP_STEPS = 100
LOGGING_STEPS = 10
SAVE_STEPS = 500

# ============================================================================
# DATA LOADING AND PARSING
# ============================================================================

def load_jsonl_dataset(filepath: str, max_samples: int = None) -> List[Dict[str, Any]]:
    """
    Load JSONL dataset where each line contains a conversation with
    system, user, assistant (tool call), tool_response, and final assistant message.
    """
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            if line.strip():
                data.append(json.loads(line))
    print(f"Loaded {len(data)} examples from {filepath}")
    return data


def convert_dataset_format(example: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert dataset from {messages, tool_calls, assistant_response} format
    to a proper conversation flow with tool calls embedded.

    Input format:
    {
        "messages": [{"role": "system", ...}, {"role": "user", ...}],
        "tool_calls": [{"name": "...", "arguments": {...}, "result": {...}}],
        "assistant_response": "final response"
    }

    Output format:
    {
        "messages": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "<tool_call>...</tool_call>"},
            {"role": "tool_response", "content": "{...}"},
            {"role": "assistant", "content": "final response"}
        ]
    }
    """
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


def format_conversation_to_text(conversation: List[Dict[str, str]]) -> str:
    """
    Convert conversation list to formatted text following Qwen's chat template.

    Expected format:
    <|im_start|>system
    {system_message}<|im_end|>
    <|im_start|>user
    {user_message}<|im_end|>
    <|im_start|>assistant
    {assistant_response}<|im_end|>
    """
    formatted_text = ""
    for msg in conversation:
        role = msg["role"]
        content = msg["content"]
        formatted_text += f"<|im_start|>{role}\n{content}<|im_end|>\n"

    return formatted_text


# ============================================================================
# TOKENIZATION WITH LOSS MASKING
# ============================================================================

def tokenize_with_loss_masking(
    example: Dict[str, Any],
    tokenizer: AutoTokenizer,
    max_length: int = MAX_LENGTH
) -> Dict[str, Any]:
    """
    Tokenize conversation and create labels with proper masking.

    Loss is computed ONLY for:
    - Assistant tool calls
    - Assistant final responses

    Loss is MASKED (-100) for:
    - System messages
    - User messages
    - Tool responses
    """
    conversation = example["messages"]

    # Build full text and track which parts are assistant outputs
    full_text = ""
    label_segments = []  # List of (start_char, end_char, is_assistant)

    for msg in conversation:
        role = msg["role"]
        content = msg["content"]

        start_pos = len(full_text)
        segment = f"<|im_start|>{role}\n{content}<|im_end|>\n"
        full_text += segment
        end_pos = len(full_text)

        # Mark assistant segments for loss computation
        is_assistant = (role == "assistant")
        label_segments.append((start_pos, end_pos, is_assistant))

    # Tokenize the full conversation
    tokenized = tokenizer(
        full_text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    input_ids = tokenized["input_ids"].squeeze()
    attention_mask = tokenized["attention_mask"].squeeze()

    # Create labels: copy input_ids, then mask non-assistant parts
    labels = input_ids.clone()

    # Get character-to-token mapping using char_to_token
    # We need to iterate through and mask appropriately
    char_to_token_map = []
    for i in range(len(full_text)):
        token_idx = tokenized.char_to_token(0, i)  # 0 is batch index
        char_to_token_map.append(token_idx)

    # Mask all tokens initially
    labels[:] = -100

    # Unmask only assistant segments
    for start_char, end_char, is_assistant in label_segments:
        if is_assistant:
            # Find token range for this segment
            start_token = None
            end_token = None

            for char_idx in range(start_char, min(end_char, len(char_to_token_map))):
                token_idx = char_to_token_map[char_idx]
                if token_idx is not None:
                    if start_token is None:
                        start_token = token_idx
                    end_token = token_idx

            # Unmask tokens in assistant segment
            if start_token is not None and end_token is not None:
                # We want to train on the content part, not the role markers
                # Find where actual content starts (after "<|im_start|>assistant\n")
                role_prefix = f"<|im_start|>assistant\n"
                content_start_char = start_char + len(role_prefix)

                if content_start_char < len(char_to_token_map):
                    content_start_token = char_to_token_map[content_start_char]
                    if content_start_token is not None:
                        labels[content_start_token:end_token + 1] = input_ids[content_start_token:end_token + 1]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


# ============================================================================
# MODEL LOADING WITH 4-BIT QUANTIZATION
# ============================================================================

def load_model_and_tokenizer():
    """
    Load Qwen model with 4-bit quantization for QLoRA training.
    Model is automatically downloaded from Hugging Face Hub.
    """
    print(f"Loading tokenizer from {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        padding_side="right"  # Important for training
    )

    # Add padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"Loading model from {MODEL_NAME} with 4-bit quantization...")

    # Configure 4-bit quantization for QLoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",  # Normal Float 4-bit
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True  # Nested quantization for memory efficiency
    )

    # Load model from Hugging Face with quantization
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",  # Automatically distribute across available GPUs
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,  # Reduce CPU memory usage during loading
        max_memory={0: "3.5GB"}  # Limit GPU memory usage
    )

    # Prepare model for k-bit training (gradient checkpointing, etc.)
    model = prepare_model_for_kbit_training(model)

    print(f"Model loaded successfully with {model.num_parameters():,} parameters")

    return model, tokenizer


# ============================================================================
# LORA CONFIGURATION
# ============================================================================

def setup_lora(model):
    """
    Configure and apply LoRA to attention layers only.
    """
    print("Configuring LoRA...")

    lora_config = LoraConfig(
        r=LORA_R,  # Rank of LoRA matrices
        lora_alpha=LORA_ALPHA,  # Scaling factor
        target_modules=LORA_TARGET_MODULES,  # Apply only to attention layers
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_percent = 100 * trainable_params / total_params

    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({trainable_percent:.2f}%)")

    return model


# ============================================================================
# TRAINING SETUP
# ============================================================================

def create_training_args() -> TrainingArguments:
    """
    Configure training arguments optimized for 4GB VRAM.
    """
    return TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP_STEPS,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=2,  # Keep only 2 checkpoints to save disk space
        fp16=True,  # Mixed precision training
        optim="paged_adamw_8bit",  # Memory-efficient optimizer
        gradient_checkpointing=True,  # Trade computation for memory
        gradient_checkpointing_kwargs={"use_reentrant": False},  # More memory efficient
        logging_dir=f"{OUTPUT_DIR}/logs",
        report_to="none",  # Disable wandb/tensorboard by default
        remove_unused_columns=False,
        dataloader_pin_memory=False,  # Reduce memory overhead
        dataloader_num_workers=0,  # No parallel data loading to save memory
        max_grad_norm=0.3,  # Lower gradient clipping to prevent spikes
        ddp_find_unused_parameters=False,  # Memory optimization
    )


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def main():
    """
    Main training pipeline.
    """
    print("=" * 80)
    print("QLoRA Tool-Calling Fine-tuning Pipeline")
    print("=" * 80)

    # Clear GPU cache before starting
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"\nGPU: {torch.cuda.get_device_name(0)}")
        print(f"Initial GPU memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB allocated")

    # Step 1: Load raw dataset
    print("\n[1/7] Loading dataset...")
    if MAX_SAMPLES:
        print(f"Limiting to {MAX_SAMPLES} samples for faster training")
    raw_data = load_jsonl_dataset(DATASET_PATH, max_samples=MAX_SAMPLES)

    # Step 2: Load model and tokenizer
    print("\n[2/7] Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer()

    # Step 3: Setup LoRA
    print("\n[3/7] Setting up LoRA...")
    model = setup_lora(model)

    # Step 4: Convert dataset format
    print("\n[4/8] Converting dataset format...")
    print("Converting {messages, tool_calls, assistant_response} to full conversation format...")

    # Convert each example to proper format
    converted_data = [convert_dataset_format(example) for example in raw_data]
    print(f"Converted {len(converted_data)} examples")

    # Step 5: Tokenize dataset with loss masking
    print("\n[5/8] Tokenizing dataset with loss masking...")

    # Convert to HuggingFace Dataset
    dataset = Dataset.from_list(converted_data)

    # Apply tokenization
    tokenized_dataset = dataset.map(
        lambda x: tokenize_with_loss_masking(x, tokenizer, MAX_LENGTH),
        remove_columns=dataset.column_names,
        desc="Tokenizing"
    )

    print(f"Tokenized {len(tokenized_dataset)} examples")

    # Step 6: Create training arguments
    print("\n[6/8] Configuring training arguments...")
    training_args = create_training_args()

    # Step 7: Initialize trainer
    print("\n[7/8] Initializing trainer...")

    # Data collator (handles batching)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # We're doing causal LM, not masked LM
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # Step 8: Train!
    print("\n[8/8] Starting training...")
    print("=" * 80)

    trainer.train()

    # Save final LoRA adapters
    print("\n" + "=" * 80)
    print("Training complete! Saving LoRA adapters...")

    final_output_dir = f"{OUTPUT_DIR}/final_adapters"
    model.save_pretrained(final_output_dir)
    tokenizer.save_pretrained(final_output_dir)

    print(f"LoRA adapters saved to: {final_output_dir}")
    print("=" * 80)
    print("\nTo load the fine-tuned model:")
    print(f"  from peft import PeftModel")
    print(f"  base_model = AutoModelForCausalLM.from_pretrained('{MODEL_NAME}')")
    print(f"  model = PeftModel.from_pretrained(base_model, '{final_output_dir}')")
    print("=" * 80)


if __name__ == "__main__":
    # Verify CUDA is available
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available. Training will be extremely slow on CPU.")
        print("Press Ctrl+C to cancel, or wait 5 seconds to continue...")
        import time
        time.sleep(5)
    else:
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    main()
