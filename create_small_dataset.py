"""
Create a smaller subset of the training dataset for faster experimentation.
"""

import json

INPUT_FILE = "synthetic_finetune_dataset(1).jsonl"
OUTPUT_FILE = "synthetic_finetune_dataset_small.jsonl"
NUM_EXAMPLES = 100  # Adjust this number as needed

def create_subset():
    with open(INPUT_FILE, 'r', encoding='utf-8') as infile:
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as outfile:
            for i, line in enumerate(infile):
                if i >= NUM_EXAMPLES:
                    break
                outfile.write(line)

    print(f"Created small dataset with {NUM_EXAMPLES} examples")
    print(f"Output: {OUTPUT_FILE}")

if __name__ == "__main__":
    create_subset()
