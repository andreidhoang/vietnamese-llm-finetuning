#!/usr/bin/env python3
"""
Fixed validation evaluation with proper label masking

This script correctly computes validation loss by masking out system/user tokens,
matching the training behavior where loss is only computed on assistant responses.
"""

import torch
import argparse
import json
from datetime import datetime
from tqdm import tqdm
from datasets import load_from_disk
from unsloth import FastLanguageModel


def mask_labels_for_chat_template(input_ids, tokenizer):
    """
    Mask labels to only compute loss on assistant responses.

    For ChatML format:
    - Mask: <|im_start|>system...<|im_end|>
    - Mask: <|im_start|>user...<|im_end|>
    - Keep: <|im_start|>assistant...<|im_end|> (compute loss here)

    Returns labels tensor with -100 for masked positions
    """
    labels = input_ids.clone()

    # Convert tokenizer special tokens to IDs
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant_str = "assistant"

    # Process each sequence in the batch
    for seq_idx in range(labels.shape[0]):
        # Decode the sequence to find assistant sections
        tokens = tokenizer.convert_ids_to_tokens(input_ids[seq_idx])

        # Start by masking everything
        labels[seq_idx] = -100

        i = 0
        while i < len(tokens):
            # Look for <|im_start|>assistant pattern
            if tokens[i] == "<|im_start|>" and i + 1 < len(tokens):
                # Check if next tokens spell "assistant"
                role_start = i + 1
                role_text = ""
                role_end = role_start

                # Collect tokens until we hit newline or another special token
                while role_end < len(tokens) and tokens[role_end] not in ["<|im_end|>", "<|im_start|>", "\n"]:
                    role_text += tokens[role_end].replace("▁", "").replace("Ġ", "")
                    role_end += 1

                # If this is an assistant section, unmask it
                if "assistant" in role_text.lower():
                    # Find the corresponding <|im_end|>
                    content_start = role_end
                    if content_start < len(tokens) and tokens[content_start] in ["\n", "Ċ"]:
                        content_start += 1

                    # Find end of assistant response
                    content_end = content_start
                    while content_end < len(tokens) and tokens[content_end] != "<|im_end|>":
                        content_end += 1

                    # Unmask assistant response tokens (including <|im_end|>)
                    if content_end <= len(tokens):
                        labels[seq_idx, content_start:content_end + 1] = input_ids[seq_idx, content_start:content_end + 1]

                    i = content_end + 1
                else:
                    i += 1
            else:
                i += 1

    return labels


def evaluate_validation_corrected(model, tokenizer, val_dataset_path, batch_size=4, max_samples=None):
    """
    Evaluate perplexity/loss on validation set with proper label masking

    This matches training behavior: loss only on assistant responses
    """
    print("\n" + "="*70)
    print("EVALUATING ON VALIDATION SET (CORRECTED)")
    print("="*70)
    print(f"Dataset: {val_dataset_path}")
    print("Label masking: ENABLED (assistant responses only)")

    # Load validation dataset
    val_dataset = load_from_disk(val_dataset_path)
    print(f"Total samples: {len(val_dataset):,}")

    if max_samples:
        val_dataset = val_dataset.select(range(min(max_samples, len(val_dataset))))
        print(f"Using subset: {len(val_dataset):,} samples")

    device = next(model.parameters()).device
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    num_batches = 0

    print(f"\nEvaluating with batch_size={batch_size}...")

    log_interval = 100  # Log every 100 batches
    batch_idx = 0

    with torch.no_grad():
        for i in tqdm(range(0, len(val_dataset), batch_size)):
            batch = val_dataset[i:min(i + batch_size, len(val_dataset))]
            texts = batch['text']

            # Tokenize
            inputs = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=3072,
            ).to(device)

            # Apply label masking (only compute loss on assistant responses)
            labels = mask_labels_for_chat_template(inputs.input_ids, tokenizer)

            # Forward pass with masked labels
            outputs = model(**inputs, labels=labels)

            # Accumulate loss (averaged over non-masked tokens)
            loss = outputs.loss
            if not torch.isnan(loss) and not torch.isinf(loss):
                # Count non-masked tokens
                non_masked = (labels != -100).sum().item()
                total_loss += loss.item() * len(texts)
                total_tokens += non_masked
                num_batches += 1

            batch_idx += 1

            # Log periodic updates
            if batch_idx % log_interval == 0:
                samples_processed = min(i + batch_size, len(val_dataset))
                running_avg_loss = total_loss / samples_processed if samples_processed > 0 else 0
                running_perplexity = torch.exp(torch.tensor(running_avg_loss)).item()
                print(f"\n[Batch {batch_idx}/{(len(val_dataset) + batch_size - 1) // batch_size}] "
                      f"Samples: {samples_processed}/{len(val_dataset)} | "
                      f"Running Avg Loss: {running_avg_loss:.4f} | "
                      f"Perplexity: {running_perplexity:.2f} | "
                      f"Tokens: {total_tokens:,}")

    avg_loss = total_loss / len(val_dataset)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()

    results = {
        'dataset': 'validation_set',
        'num_samples': len(val_dataset),
        'average_loss': avg_loss,
        'perplexity': perplexity,
        'total_tokens': total_tokens,
        'total_tokens_computed': total_tokens,  # Only assistant tokens
        'label_masking': 'assistant_only',
    }

    print("\n" + "="*70)
    print("VALIDATION RESULTS (CORRECTED)")
    print("="*70)
    print(f"Average loss: {avg_loss:.4f}")
    print(f"Perplexity: {perplexity:.2f}")
    print(f"Total tokens (assistant only): {total_tokens:,}")
    print("="*70)

    return results


def load_model_and_tokenizer(checkpoint_path, max_seq_length=3072, load_in_4bit=True):
    """Load model with LoRA adapters"""
    print("\n" + "="*70)
    print("LOADING MODEL + LORA CHECKPOINT")
    print("="*70)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Max sequence length: {max_seq_length}")
    print(f"4-bit quantization: {load_in_4bit}")

    # Load model with Unsloth
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=checkpoint_path,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=load_in_4bit,
    )

    # Enable inference mode
    FastLanguageModel.for_inference(model)

    # Fix dtype mismatch: Ensure LoRA adapters match base model dtype
    if hasattr(model, 'base_model'):
        for name, param in model.named_parameters():
            if 'lora' in name.lower() and param.dtype != torch.bfloat16:
                param.data = param.data.to(torch.bfloat16)

    print(f"✅ Model loaded: {model.__class__.__name__}")
    print(f"Device: {next(model.parameters()).device}")
    print(f"Dtype: {next(model.parameters()).dtype}")

    # Print memory usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Evaluate validation set with corrected loss")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint directory")
    parser.add_argument("--val_data", required=True, help="Path to validation dataset")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to evaluate")
    parser.add_argument("--output", required=True, help="Output JSON file")
    parser.add_argument("--load_in_4bit", action="store_true", default=True, help="Use 4-bit quantization")

    args = parser.parse_args()

    print("="*70)
    print("CHECKPOINT EVALUATION (CORRECTED VALIDATION LOSS)")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output: {args.output}")
    print(f"Batch size: {args.batch_size}")
    print(f"4-bit quantization: {args.load_in_4bit}")
    print("="*70)

    # Load model
    model, tokenizer = load_model_and_tokenizer(
        args.checkpoint,
        load_in_4bit=args.load_in_4bit
    )

    # Run validation
    val_results = evaluate_validation_corrected(
        model,
        tokenizer,
        args.val_data,
        batch_size=args.batch_size,
        max_samples=args.max_samples
    )

    # Save results
    output_data = {
        'checkpoint': args.checkpoint,
        'checkpoint_name': args.checkpoint.split('/')[-1],
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'batch_size': args.batch_size,
        'load_in_4bit': args.load_in_4bit,
        'validation_set_corrected': val_results,
    }

    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✅ Results saved to: {args.output}")


if __name__ == "__main__":
    main()
