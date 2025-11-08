#!/usr/bin/env python3
"""
Efficient Checkpoint Evaluation using Unsloth
Evaluates a LoRA checkpoint on both validation set and VMLU benchmark
"""

import os
import sys
import json
import torch
import argparse
from pathlib import Path
from datasets import load_from_disk, load_dataset
from unsloth import FastLanguageModel
from tqdm import tqdm
import time

# Disable Unsloth telemetry
os.environ["UNSLOTH_TELEMETRY"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def load_model_and_tokenizer(checkpoint_path, max_seq_length=3072, load_in_4bit=True):
    """
    Load model with LoRA checkpoint using Unsloth (memory-efficient)

    Args:
        checkpoint_path: Path to checkpoint directory (contains adapter_model.safetensors)
        max_seq_length: Maximum sequence length
        load_in_4bit: Use 4-bit quantization to save VRAM
    """
    print("\n" + "="*70)
    print("LOADING MODEL + LORA CHECKPOINT")
    print("="*70)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Max sequence length: {max_seq_length}")
    print(f"4-bit quantization: {load_in_4bit}")

    # Load model with Unsloth (automatically loads base + LoRA adapters)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=checkpoint_path,  # Path to checkpoint with adapters
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,  # Explicit dtype to match LoRA adapters
        load_in_4bit=load_in_4bit,
    )

    # Configure tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # For batch inference

    # Enable inference mode (disables gradient computation)
    FastLanguageModel.for_inference(model)

    # Fix dtype mismatch: Ensure LoRA adapters match base model dtype
    if hasattr(model, 'base_model'):
        for name, param in model.named_parameters():
            if 'lora' in name.lower() and param.dtype != torch.bfloat16:
                param.data = param.data.to(torch.bfloat16)

    print(f"✅ Model loaded: {model.__class__.__name__}")
    print(f"Device: {next(model.parameters()).device}")
    print(f"Dtype: {next(model.parameters()).dtype}")

    # Print GPU memory usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        print(f"GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

    return model, tokenizer


def evaluate_loss_on_val_set(model, tokenizer, val_dataset_path, batch_size=4, max_samples=None):
    """
    Evaluate perplexity/loss on validation set from training

    This uses the same data format as training (pre-tokenized ChatML)
    """
    print("\n" + "="*70)
    print("EVALUATING ON VALIDATION SET")
    print("="*70)
    print(f"Dataset: {val_dataset_path}")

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

            # Forward pass
            outputs = model(**inputs, labels=inputs.input_ids)

            # Accumulate loss
            loss = outputs.loss
            total_loss += loss.item() * len(texts)
            total_tokens += inputs.input_ids.numel()
            num_batches += 1

    avg_loss = total_loss / len(val_dataset)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()

    results = {
        'dataset': 'validation_set',
        'num_samples': len(val_dataset),
        'average_loss': avg_loss,
        'perplexity': perplexity,
        'total_tokens': total_tokens,
    }

    print("\n" + "="*70)
    print("VALIDATION SET RESULTS")
    print("="*70)
    print(f"Samples evaluated: {len(val_dataset):,}")
    print(f"Average loss: {avg_loss:.4f}")
    print(f"Perplexity: {perplexity:.2f}")
    print("="*70)

    return results


def format_vmlu_prompt(example, tokenizer):
    """Format VMLU question with ChatML template (same as training)"""
    # Prepare choices
    if 'choices' in example:
        choices_text = "\n".join(example['choices'])
    else:
        choices_text = f"""A. {example['option_a']}
B. {example['option_b']}
C. {example['option_c']}
D. {example['option_d']}"""

    base_prompt = f"""Câu hỏi: {example['question']}
{choices_text}

Đáp án đúng là:"""

    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": base_prompt}
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    return formatted_prompt


def evaluate_vmlu_logit_based(model, tokenizer, batch_size=4, max_samples=None):
    """
    Evaluate on VMLU benchmark using logit-based scoring

    This is the proper way to evaluate multiple-choice questions:
    - Check which option token (A/B/C/D) has highest probability
    - No need for text generation or parsing
    """
    print("\n" + "="*70)
    print("EVALUATING ON VMLU BENCHMARK")
    print("="*70)

    # Load VMLU dataset
    print("Loading VMLU dataset...")
    dataset = load_dataset("tridm/VMLU", split="validation")
    print(f"Total questions: {len(dataset):,}")

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"Using subset: {len(dataset):,} questions")

    device = next(model.parameters()).device
    model.eval()

    # Get token IDs for A, B, C, D
    option_tokens = {}
    for opt in ['A', 'B', 'C', 'D']:
        # Try with space prefix (most common in tokenizers)
        tokens_space = tokenizer.encode(f" {opt}", add_special_tokens=False)
        tokens_no_space = tokenizer.encode(opt, add_special_tokens=False)

        # Use single-token encoding
        if len(tokens_space) == 1:
            option_tokens[opt] = tokens_space[0]
        elif len(tokens_no_space) == 1:
            option_tokens[opt] = tokens_no_space[0]
        else:
            option_tokens[opt] = tokens_space[0] if tokens_space else tokens_no_space[0]

    print(f"\nOption token IDs: {option_tokens}")
    print(f"Decoded: {json.dumps({k: repr(tokenizer.decode([v])) for k, v in option_tokens.items()}, ensure_ascii=False)}")

    # Track results by category and subject
    correct_total = 0
    total = 0

    category_stats = {}
    subject_stats = {}

    print(f"\nEvaluating with logit-based scoring (batch_size={batch_size})...")

    with torch.no_grad():
        for i in tqdm(range(0, len(dataset), batch_size)):
            batch_examples = [dataset[j] for j in range(i, min(i + batch_size, len(dataset)))]

            # Format prompts
            prompts = [format_vmlu_prompt(example, tokenizer) for example in batch_examples]

            # Tokenize
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(device)

            # Get model outputs (logits)
            outputs = model(**inputs)
            logits = outputs.logits

            # Process each example in batch
            for j, example in enumerate(batch_examples):
                correct_answer = example['answer']
                category = example.get('category', 'unknown')
                subject = example.get('subject', 'unknown')

                # Get logits for next token (after prompt)
                next_token_logits = logits[j, -1, :]

                # Get probabilities for A, B, C, D tokens
                option_logits = {
                    opt: next_token_logits[token_id].item()
                    for opt, token_id in option_tokens.items()
                }

                # Predict option with highest logit
                predicted_answer = max(option_logits, key=option_logits.get)

                # Check correctness
                is_correct = (predicted_answer == correct_answer)
                if is_correct:
                    correct_total += 1
                total += 1

                # Track by category
                if category not in category_stats:
                    category_stats[category] = {'correct': 0, 'total': 0}
                category_stats[category]['correct'] += int(is_correct)
                category_stats[category]['total'] += 1

                # Track by subject
                if subject not in subject_stats:
                    subject_stats[subject] = {'correct': 0, 'total': 0}
                subject_stats[subject]['correct'] += int(is_correct)
                subject_stats[subject]['total'] += 1

                # Debug: print first few examples
                if total <= 3:
                    print(f"\n[Example {total}]")
                    print(f"  Category: {category} | Subject: {subject}")
                    print(f"  Question: {example['question'][:80]}...")
                    print(f"  Correct: {correct_answer}")
                    print(f"  Logits: {json.dumps({k: f'{v:.2f}' for k, v in option_logits.items()})}")
                    print(f"  Predicted: {predicted_answer} {'✓' if is_correct else '✗'}")

    # Calculate overall accuracy
    overall_accuracy = 100 * correct_total / total

    # Calculate category accuracies
    category_accuracies = {
        cat: 100 * stats['correct'] / stats['total']
        for cat, stats in category_stats.items()
    }

    # Calculate subject accuracies (top/bottom performers)
    subject_accuracies = {
        subj: 100 * stats['correct'] / stats['total']
        for subj, stats in subject_stats.items()
    }

    results = {
        'dataset': 'VMLU',
        'method': 'logit-based',
        'overall_accuracy': overall_accuracy,
        'correct': correct_total,
        'total': total,
        'category_stats': category_stats,
        'category_accuracies': category_accuracies,
        'subject_stats': subject_stats,
        'subject_accuracies': subject_accuracies,
        'option_tokens': option_tokens,
    }

    # Print results
    print("\n" + "="*70)
    print("VMLU RESULTS")
    print("="*70)
    print(f"Overall Accuracy: {overall_accuracy:.2f}%")
    print(f"Correct: {correct_total:,} / {total:,}")
    print()
    print("Category Breakdown:")
    for cat in sorted(category_accuracies.keys()):
        acc = category_accuracies[cat]
        stats = category_stats[cat]
        print(f"  {cat:20s}: {acc:5.2f}% ({stats['correct']:4d}/{stats['total']:4d})")
    print("="*70)

    # Print top 5 and bottom 5 subjects
    sorted_subjects = sorted(subject_accuracies.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 5 Subjects:")
    for subj, acc in sorted_subjects[:5]:
        stats = subject_stats[subj]
        print(f"  {subj:40s}: {acc:5.2f}% ({stats['correct']:3d}/{stats['total']:3d})")

    print("\nBottom 5 Subjects:")
    for subj, acc in sorted_subjects[-5:]:
        stats = subject_stats[subj]
        print(f"  {subj:40s}: {acc:5.2f}% ({stats['correct']:3d}/{stats['total']:3d})")
    print("="*70)

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoint on validation set and VMLU benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test (100 VMLU samples)
  python evaluate_checkpoint.py \\
    --checkpoint /workspace/outputs/qwen3-30b-vietnamese-BALANCED-MAX/checkpoint-5000 \\
    --max_vmlu_samples 100

  # Full evaluation (validation set + full VMLU)
  python evaluate_checkpoint.py \\
    --checkpoint /workspace/outputs/qwen3-30b-vietnamese-BALANCED-MAX/checkpoint-5000 \\
    --val_data /workspace/training_data_phase1/val \\
    --output /workspace/outputs/eval_checkpoint_5000.json

  # VMLU only (skip validation set)
  python evaluate_checkpoint.py \\
    --checkpoint /workspace/outputs/qwen3-30b-vietnamese-BALANCED-MAX/checkpoint-5000 \\
    --skip_val
        """
    )

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint directory")
    parser.add_argument("--val_data", type=str,
                        default="/workspace/training_data_phase1/val",
                        help="Path to validation dataset")
    parser.add_argument("--skip_val", action="store_true",
                        help="Skip validation set evaluation")
    parser.add_argument("--skip_vmlu", action="store_true",
                        help="Skip VMLU evaluation")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for evaluation")
    parser.add_argument("--max_val_samples", type=int, default=None,
                        help="Max samples from validation set (for quick testing)")
    parser.add_argument("--max_vmlu_samples", type=int, default=None,
                        help="Max samples from VMLU (for quick testing)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file for results")
    parser.add_argument("--load_in_4bit", action="store_true", default=True,
                        help="Use 4-bit quantization (default: True)")

    args = parser.parse_args()

    # Validate checkpoint path
    if not os.path.exists(args.checkpoint):
        print(f"❌ Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    # Set default output path if not specified
    if args.output is None:
        checkpoint_name = Path(args.checkpoint).name
        args.output = f"/workspace/outputs/eval_{checkpoint_name}.json"

    print("="*70)
    print("CHECKPOINT EVALUATION")
    print("="*70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output: {args.output}")
    print(f"Batch size: {args.batch_size}")
    print(f"4-bit quantization: {args.load_in_4bit}")
    print("="*70)

    # Load model with checkpoint
    model, tokenizer = load_model_and_tokenizer(
        args.checkpoint,
        load_in_4bit=args.load_in_4bit
    )

    results = {
        'checkpoint': args.checkpoint,
        'checkpoint_name': Path(args.checkpoint).name,
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
        'batch_size': args.batch_size,
        'load_in_4bit': args.load_in_4bit,
    }

    # Evaluate on validation set
    if not args.skip_val and os.path.exists(args.val_data):
        val_results = evaluate_loss_on_val_set(
            model, tokenizer, args.val_data,
            batch_size=args.batch_size,
            max_samples=args.max_val_samples
        )
        results['validation_set'] = val_results
    elif not args.skip_val:
        print(f"\n⚠️  Validation data not found: {args.val_data}")
        print("   Skipping validation set evaluation")

    # Evaluate on VMLU
    if not args.skip_vmlu:
        vmlu_results = evaluate_vmlu_logit_based(
            model, tokenizer,
            batch_size=args.batch_size,
            max_samples=args.max_vmlu_samples
        )
        results['vmlu'] = vmlu_results

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Results saved to: {args.output}")

    # Print summary
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    print(f"Checkpoint: {Path(args.checkpoint).name}")

    if 'validation_set' in results:
        val = results['validation_set']
        print(f"\nValidation Set:")
        print(f"  Loss: {val['average_loss']:.4f}")
        print(f"  Perplexity: {val['perplexity']:.2f}")

    if 'vmlu' in results:
        vmlu = results['vmlu']
        print(f"\nVMLU Benchmark:")
        print(f"  Overall Accuracy: {vmlu['overall_accuracy']:.2f}%")
        print(f"  Questions: {vmlu['correct']:,} / {vmlu['total']:,} correct")

        if vmlu['category_accuracies']:
            print(f"\n  Category Breakdown:")
            for cat, acc in sorted(vmlu['category_accuracies'].items()):
                print(f"    {cat:20s}: {acc:5.2f}%")

    print("="*70)
    print("\n🎯 Evaluation complete!")


if __name__ == "__main__":
    main()
