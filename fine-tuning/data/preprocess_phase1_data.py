#!/usr/bin/env python3
"""
Phase 1 Data Preprocessing Pipeline
Converts all 329K validated Vietnamese samples to ChatML format for Qwen3 training

Datasets processed:
- OpenOrca-Viet: 121K
- Vi-Alpaca (instructions): 50K
- Vi-Alpaca (input-output): 25K
- Tiki Multiturn Chat: 50K
- Vi Self-Chat ShareGPT: 30K
- 5CD Multi-turn Chat: 13K
- 5CD Math: 40K

Total: 329K samples
"""

import pandas as pd
import json
from pathlib import Path
from datasets import Dataset, DatasetDict, concatenate_datasets
from transformers import AutoTokenizer
from tqdm import tqdm
import random
import hashlib

# Configuration
DATA_DIR = Path("/workspace/vn-llm-datasets")
OUTPUT_DIR = Path("/workspace/training_data_phase1")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Load tokenizer for validation
print("Loading Qwen3 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")  # Use Qwen2.5 as proxy for Qwen3

print(f"Tokenizer vocab size: {len(tokenizer)}")
print(f"Chat template: {'Available' if tokenizer.chat_template else 'Not available'}")

# ============================================================================
# DATASET FORMATTERS
# ============================================================================

def format_openorca(df):
    """
    OpenOrca-Viet format:
    Columns: ['instruction', 'input', 'output']
    """
    print(f"\n{'='*80}")
    print("Processing OpenOrca-Viet (121K samples)")
    print(f"{'='*80}")

    conversations = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="OpenOrca"):
        instruction = str(row['instruction']).strip()
        input_text = str(row.get('input', '')).strip()
        output = str(row['output']).strip()

        # Combine instruction and input
        if input_text and input_text.lower() != 'nan':
            user_message = f"{instruction}\n\n{input_text}"
        else:
            user_message = instruction

        conversations.append({
            'messages': [
                {'role': 'user', 'content': user_message},
                {'role': 'assistant', 'content': output}
            ],
            'source': 'openorca_viet',
            'format': 'instruction'
        })

    print(f"✅ Converted {len(conversations):,} samples")
    return conversations


def format_alpaca_instructions(df):
    """
    Vi-Alpaca instructions format:
    Columns: ['instruction', 'input', 'output']
    """
    print(f"\n{'='*80}")
    print("Processing Vi-Alpaca Instructions (50K samples)")
    print(f"{'='*80}")

    conversations = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Alpaca-Inst"):
        instruction = str(row['instruction']).strip()
        input_text = str(row.get('input', '')).strip()
        output = str(row['output']).strip()

        if input_text and input_text.lower() != 'nan':
            user_message = f"{instruction}\n\n{input_text}"
        else:
            user_message = instruction

        conversations.append({
            'messages': [
                {'role': 'user', 'content': user_message},
                {'role': 'assistant', 'content': output}
            ],
            'source': 'alpaca_instructions',
            'format': 'instruction'
        })

    print(f"✅ Converted {len(conversations):,} samples")
    return conversations


def format_alpaca_input_output(df):
    """
    Vi-Alpaca input-output format:
    Columns: ['input', 'output']
    """
    print(f"\n{'='*80}")
    print("Processing Vi-Alpaca Input-Output (25K samples)")
    print(f"{'='*80}")

    conversations = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Alpaca-IO"):
        input_text = str(row['input']).strip()
        output = str(row['output']).strip()

        conversations.append({
            'messages': [
                {'role': 'user', 'content': input_text},
                {'role': 'assistant', 'content': output}
            ],
            'source': 'alpaca_input_output',
            'format': 'instruction'
        })

    print(f"✅ Converted {len(conversations):,} samples")
    return conversations


def format_tiki_multiturn(df):
    """
    Tiki multiturn chat format:
    Columns: ['questions'] - nested JSON with multi-turn conversations
    Format: {"lượt 1": {"người dùng": "...", "chatbot": "..."}, ...}
    """
    print(f"\n{'='*80}")
    print("Processing Tiki Multiturn Chat (50K samples)")
    print(f"{'='*80}")

    conversations = []
    errors = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Tiki"):
        try:
            questions_str = row['questions']

            # Parse JSON (handle both string and dict)
            if isinstance(questions_str, str):
                # Handle potential JSON parsing errors
                try:
                    questions_dict = json.loads(questions_str)
                except json.JSONDecodeError:
                    # Try to fix common issues
                    questions_str = questions_str.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
                    try:
                        questions_dict = json.loads(questions_str)
                    except:
                        errors += 1
                        continue
            else:
                questions_dict = questions_str

            # Extract conversation turns
            messages = []
            for turn_key in sorted(questions_dict.keys(), key=lambda x: int(x.split()[1]) if 'lượt' in x else 0):
                turn_data = questions_dict[turn_key]
                user_msg = turn_data.get('người dùng', '')
                bot_msg = turn_data.get('chatbot', '')

                if user_msg and bot_msg:
                    messages.append({'role': 'user', 'content': user_msg.strip()})
                    messages.append({'role': 'assistant', 'content': bot_msg.strip()})

            if messages:
                conversations.append({
                    'messages': messages,
                    'source': 'tiki_multiturn',
                    'format': 'multiturn'
                })

        except Exception as e:
            errors += 1
            continue

    print(f"✅ Converted {len(conversations):,} samples")
    print(f"⚠️  Errors (skipped): {errors}")
    return conversations


def format_sharegpt(df):
    """
    ShareGPT format:
    Columns: ['conversations'] - list of messages
    """
    print(f"\n{'='*80}")
    print("Processing Vi Self-Chat ShareGPT (30K samples)")
    print(f"{'='*80}")

    conversations = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="ShareGPT"):
        try:
            convs = row['conversations']

            # Handle different formats
            if isinstance(convs, str):
                convs = json.loads(convs)

            # Standardize roles
            messages = []
            for msg in convs:
                role = msg.get('from', msg.get('role', 'user'))
                content = msg.get('value', msg.get('content', ''))

                # Map roles
                if role in ['human', 'user']:
                    role = 'user'
                elif role in ['gpt', 'assistant', 'bot']:
                    role = 'assistant'

                if content.strip():
                    messages.append({'role': role, 'content': content.strip()})

            if messages:
                conversations.append({
                    'messages': messages,
                    'source': 'sharegpt',
                    'format': 'conversation'
                })

        except Exception as e:
            continue

    print(f"✅ Converted {len(conversations):,} samples")
    return conversations


def format_5cd_multiturn(df):
    """
    5CD Multi-turn Chat format:
    Columns: ['conversations'] - similar to ShareGPT
    """
    print(f"\n{'='*80}")
    print("Processing 5CD Multi-turn Chat (13K samples)")
    print(f"{'='*80}")

    conversations = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="5CD-Multi"):
        try:
            convs = row['conversations']

            if isinstance(convs, str):
                convs = json.loads(convs)

            messages = []
            for msg in convs:
                role = msg.get('from', msg.get('role', 'user'))
                content = msg.get('value', msg.get('content', ''))

                if role in ['human', 'user']:
                    role = 'user'
                elif role in ['gpt', 'assistant', 'bot']:
                    role = 'assistant'

                if content.strip():
                    messages.append({'role': role, 'content': content.strip()})

            if messages:
                conversations.append({
                    'messages': messages,
                    'source': '5cd_multiturn',
                    'format': 'conversation'
                })

        except Exception as e:
            continue

    print(f"✅ Converted {len(conversations):,} samples")
    return conversations


def format_5cd_math(df):
    """
    5CD Math format:
    Columns: ['query_vi', 'response_vi']
    """
    print(f"\n{'='*80}")
    print("Processing 5CD Math (40K samples)")
    print(f"{'='*80}")

    conversations = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="5CD-Math"):
        query = str(row['query_vi']).strip()
        response = str(row['response_vi']).strip()

        if query and response:
            conversations.append({
                'messages': [
                    {'role': 'user', 'content': query},
                    {'role': 'assistant', 'content': response}
                ],
                'source': '5cd_math',
                'format': 'instruction'
            })

    print(f"✅ Converted {len(conversations):,} samples")
    return conversations


# ============================================================================
# MAIN PROCESSING
# ============================================================================

def apply_chat_template(conversations):
    """Apply Qwen3 chat template to conversations"""
    print(f"\n{'='*80}")
    print("Applying Qwen3 Chat Template")
    print(f"{'='*80}")

    formatted_data = []
    errors = 0

    for conv in tqdm(conversations, desc="Formatting"):
        try:
            # Apply chat template
            text = tokenizer.apply_chat_template(
                conv['messages'],
                tokenize=False,
                add_generation_prompt=False
            )

            formatted_data.append({
                'text': text,
                'messages': conv['messages'],
                'source': conv['source'],
                'format': conv['format']
            })

        except Exception as e:
            errors += 1
            continue

    print(f"✅ Formatted {len(formatted_data):,} samples")
    print(f"⚠️  Errors: {errors}")

    return formatted_data


def validate_data(data):
    """Run validation checks on processed data"""
    print(f"\n{'='*80}")
    print("Validating Processed Data")
    print(f"{'='*80}")

    # Sample for validation
    sample_size = min(1000, len(data))
    sample_indices = random.sample(range(len(data)), sample_size)

    # Check token lengths
    token_lengths = []
    over_limit = 0

    for idx in tqdm(sample_indices, desc="Tokenizing"):
        try:
            tokens = tokenizer(data[idx]['text'], return_tensors='pt')
            length = tokens['input_ids'].shape[1]
            token_lengths.append(length)
            if length > 4096:
                over_limit += 1
        except:
            continue

    avg_length = sum(token_lengths) / len(token_lengths) if token_lengths else 0
    max_length = max(token_lengths) if token_lengths else 0

    print(f"\nToken Statistics (sample of {len(token_lengths)}):")
    print(f"  Average: {avg_length:.0f} tokens")
    print(f"  Max: {max_length} tokens")
    print(f"  Over 4096: {over_limit} samples ({over_limit/len(token_lengths)*100:.1f}%)")

    # Check Vietnamese content
    vietnamese_chars = set('áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ')
    vietnamese_count = 0

    for idx in random.sample(range(len(data)), min(100, len(data))):
        text = data[idx]['text']
        if any(c in vietnamese_chars for c in text):
            vietnamese_count += 1

    print(f"\nVietnamese Content Check:")
    print(f"  Samples with Vietnamese: {vietnamese_count}/100")

    # Source distribution
    source_counts = {}
    for item in data:
        source = item['source']
        source_counts[source] = source_counts.get(source, 0) + 1

    print(f"\nSource Distribution:")
    for source, count in sorted(source_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {source}: {count:,} ({count/len(data)*100:.1f}%)")

    return avg_length, max_length, over_limit


def main():
    """Main preprocessing pipeline"""
    print(f"\n{'='*80}")
    print("🇻🇳 PHASE 1 DATA PREPROCESSING PIPELINE")
    print(f"{'='*80}")
    print(f"Target: 329K Vietnamese samples for Qwen3 training")
    print(f"Output: {OUTPUT_DIR}")
    print()

    all_conversations = []

    # 1. OpenOrca-Viet (121K)
    df = pd.read_parquet(DATA_DIR / "openorca_viet_121k.parquet")
    all_conversations.extend(format_openorca(df))

    # 2. Vi-Alpaca Instructions (50K)
    df = pd.read_parquet(DATA_DIR / "vi_alpaca_instructions.parquet")
    all_conversations.extend(format_alpaca_instructions(df))

    # 3. Vi-Alpaca Input-Output (25K)
    df = pd.read_parquet(DATA_DIR / "vi_alpaca_input_output_50k.parquet")
    all_conversations.extend(format_alpaca_input_output(df))

    # 4. Tiki Multiturn (50K)
    df = pd.read_parquet(DATA_DIR / "tiki_multiturn_chat_50k.parquet")
    all_conversations.extend(format_tiki_multiturn(df))

    # 5. Vi Self-Chat ShareGPT (30K)
    df = pd.read_parquet(DATA_DIR / "vi_self_chat_sharegpt.parquet")
    all_conversations.extend(format_sharegpt(df))

    # 6. 5CD Multi-turn Chat (13K)
    df = pd.read_parquet(DATA_DIR / "5cd_multiturn_chat_12k.parquet")
    all_conversations.extend(format_5cd_multiturn(df))

    # 7. 5CD Math (40K)
    df = pd.read_parquet(DATA_DIR / "5cd_vn_math_40k.parquet")
    all_conversations.extend(format_5cd_math(df))

    print(f"\n{'='*80}")
    print(f"📊 TOTAL CONVERSATIONS COLLECTED: {len(all_conversations):,}")
    print(f"{'='*80}")

    # Apply chat template
    formatted_data = apply_chat_template(all_conversations)

    # Validate
    validate_data(formatted_data)

    # Shuffle
    print(f"\n{'='*80}")
    print("Shuffling data...")
    print(f"{'='*80}")
    random.seed(42)
    random.shuffle(formatted_data)

    # Create HuggingFace Dataset
    print(f"\nCreating HuggingFace Dataset...")
    dataset = Dataset.from_list(formatted_data)

    # Train/val split (98/2)
    print(f"\nCreating train/val split (98/2)...")
    split_dataset = dataset.train_test_split(test_size=0.02, seed=42)
    train_dataset = split_dataset['train']
    val_dataset = split_dataset['test']

    print(f"\nTrain samples: {len(train_dataset):,}")
    print(f"Val samples: {len(val_dataset):,}")

    # Save
    print(f"\n{'='*80}")
    print("Saving datasets...")
    print(f"{'='*80}")

    train_dataset.save_to_disk(OUTPUT_DIR / "train")
    val_dataset.save_to_disk(OUTPUT_DIR / "val")

    # Save metadata
    metadata = {
        'total_samples': len(formatted_data),
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'sources': {
            'openorca_viet': 121178,
            'alpaca_instructions': 50006,
            'alpaca_input_output': 25000,
            'tiki_multiturn': '~49000',
            'sharegpt': 30399,
            '5cd_multiturn': 12697,
            '5cd_math': 40000
        },
        'target_total': 329279,
        'preprocessing_date': '2025-11-03'
    }

    with open(OUTPUT_DIR / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'='*80}")
    print("✅ PREPROCESSING COMPLETE!")
    print(f"{'='*80}")
    print(f"Train dataset: {OUTPUT_DIR / 'train'}")
    print(f"Val dataset: {OUTPUT_DIR / 'val'}")
    print(f"Metadata: {OUTPUT_DIR / 'metadata.json'}")
    print()

    # Show sample
    print(f"{'='*80}")
    print("📝 SAMPLE DATA:")
    print(f"{'='*80}")
    print(train_dataset[0]['text'][:500] + "...")
    print()


if __name__ == "__main__":
    main()
