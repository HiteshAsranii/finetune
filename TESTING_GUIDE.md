# Testing & Uploading Guide

This guide shows how to upload your fine-tuned model to Hugging Face and test both versions.

---

## Step 1: Train the Model

```bash
python train_qwen_tool_calling.py
```

Wait for training to complete. The LoRA adapters will be saved to:
- `./qwen_tool_calling_lora/final_adapters/`

---

## Step 2: Test the Base Model (Before Fine-tuning)

Test the original model WITHOUT your fine-tuning:

### Interactive Chat Mode (Default):
```bash
python test_base_model.py
```

This opens an interactive chat where you can type restaurant orders like:
- "Can I order topping?"
- "I want a fried egg topping"
- "Do you have any pizza toppings available?"

Type `quit` to exit.

### Quick Test Mode:
```bash
python test_base_model.py --quick
```

Runs 3 predefined test queries and shows results.

---

## Step 3: Test Fine-tuned Model Locally

Test your fine-tuned model from the local files:

### Interactive Chat Mode (Default):
```bash
python test_finetuned_model.py --local
```

This loads the LoRA adapters from `./qwen_tool_calling_lora/final_adapters/` and opens interactive chat.

The fine-tuned model should generate responses with proper `<tool_call>` formatting like:
```
<tool_call>{"name":"get_item_details","arguments":{"search_string":"topping fried egg"}}</tool_call>
```

### Quick Test Mode:
```bash
python test_finetuned_model.py --local --quick
```

Runs 3 predefined test queries with the fine-tuned model.

---

## Step 4: Upload to Hugging Face

### 4.1 Install Hugging Face CLI
```bash
pip install huggingface_hub
```

### 4.2 Login to Hugging Face
```bash
huggingface-cli login
```
Enter your Hugging Face token when prompted.

### 4.3 Configure Upload Script
Edit `upload_to_huggingface.py` and change:
```python
HF_USERNAME = "your_actual_username"  # Your HF username
REPO_NAME = "qwen2.5-0.5b-tool-calling-lora"  # Your model name
```

### 4.4 Upload
```bash
python upload_to_huggingface.py
```

Your model will be available at:
`https://huggingface.co/YOUR_USERNAME/qwen2.5-0.5b-tool-calling-lora`

---

## Step 5: Test Fine-tuned Model from Hugging Face

### 5.1 Configure Test Script
Edit `test_finetuned_model.py` and change:
```python
LORA_ADAPTER_HF = "YOUR_USERNAME/qwen2.5-0.5b-tool-calling-lora"
```

### 5.2 Run Test
```bash
python test_finetuned_model.py
```

This downloads and tests your model from Hugging Face.

---

## Comparison: Base vs Fine-tuned

### Quick Test Comparison:

**Base Model:**
```bash
python test_base_model.py --quick > base_output.txt
```

**Fine-tuned Model:**
```bash
python test_finetuned_model.py --local --quick > finetuned_output.txt
```

**Compare:**
```bash
diff base_output.txt finetuned_output.txt
```

Look for:
- ✅ Fine-tuned model should generate `<tool_call>` tags
- ✅ Properly formatted JSON with `get_item_details` function
- ✅ Correct `search_string` parameter extraction

---

## Quick Reference

| Command | Purpose | Source |
|---------|---------|--------|
| `python test_base_model.py` | Interactive chat - base model | Hugging Face |
| `python test_base_model.py --quick` | Quick test - base model | Hugging Face |
| `python test_finetuned_model.py --local` | Interactive chat - fine-tuned | Local files |
| `python test_finetuned_model.py --local --quick` | Quick test - fine-tuned | Local files |
| `python test_finetuned_model.py` | Interactive chat - from HF | Your HF repo |
| `python upload_to_huggingface.py` | Upload adapters | Upload to HF |

---

## Model Sizes

- **Base model**: Qwen/Qwen2.5-0.5B-Instruct (~1GB)
- **LoRA adapters**: ~10-50MB (only fine-tuned weights)

When you upload to Hugging Face, you only upload the small LoRA adapters, not the full base model!

---

## Using Your Model in Other Projects

Once uploaded to Hugging Face:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

# Load your fine-tuned adapters
model = PeftModel.from_pretrained(base_model, "YOUR_USERNAME/qwen2.5-0.5b-tool-calling-lora")

# Use it!
inputs = tokenizer("Your prompt here", return_tensors="pt")
outputs = model.generate(**inputs)
```

---

## Troubleshooting

**"Repository not found"**
- Make sure you've run `huggingface-cli login`
- Check your username is correct in the script

**"Out of memory" during testing**
- The test scripts use float16 to reduce memory
- Close other applications
- Reduce `max_new_tokens` in the test script

**"LoRA adapters not found"**
- Make sure training completed successfully
- Check the path: `./qwen_tool_calling_lora/final_adapters/`

---
