#!/usr/bin/env python3
"""
UIT-ViQuAD 2.0 Evaluation Script
Evaluates reading comprehension on Vietnamese QA dataset
"""

import json
import os
import sys
import re
import string
from pathlib import Path
from datetime import datetime
from collections import Counter

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

def load_config():
    """Load model configuration"""
    config_path = Path(__file__).parent.parent / "configs" / "model_config.json"
    with open(config_path, 'r') as f:
        return json.load(f)

def normalize_answer(s):
    """Normalize answer for comparison (from SQuAD evaluation)"""
    def remove_accents(text):
        # For Vietnamese, we keep accents
        return text

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_punc(lower(s)))

def f1_score(prediction, ground_truth):
    """Calculate F1 score between prediction and ground truth"""
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()

    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return int(pred_tokens == truth_tokens)

    common_tokens = Counter(pred_tokens) & Counter(truth_tokens)
    num_common = sum(common_tokens.values())

    if num_common == 0:
        return 0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(truth_tokens)
    f1 = 2 * precision * recall / (precision + recall)

    return f1

def exact_match_score(prediction, ground_truth):
    """Calculate exact match score"""
    return normalize_answer(prediction) == normalize_answer(ground_truth)

def metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    """Calculate max metric over all ground truths"""
    scores = [metric_fn(prediction, gt) for gt in ground_truths]
    return max(scores) if scores else 0

def load_model(config):
    """Load LoRA model for inference"""
    print("Loading model...")
    print(f"Base model: {config['base_model']}")
    print(f"LoRA adapter: {config['adapter_path']}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config['adapter_path'])

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        config['base_model'],
        torch_dtype=torch.bfloat16,
        device_map=config['device'],
        trust_remote_code=True
    )

    # Load LoRA adapter
    model = PeftModel.from_pretrained(base_model, config['adapter_path'])
    model.eval()

    print(f"✓ Model loaded on {config['device']}")
    return model, tokenizer

def create_qa_prompt(context, question):
    """Create QA prompt for the model"""
    prompt = f"""Dựa vào đoạn văn sau, hãy trả lời câu hỏi một cách ngắn gọn và chính xác. Nếu không thể trả lời được, hãy nói "Không thể trả lời".

Đoạn văn: {context}

Câu hỏi: {question}

Trả lời:"""
    return prompt

def extract_answer(generated_text, prompt):
    """Extract answer from generated text"""
    # Remove the prompt from generated text
    if generated_text.startswith(prompt):
        answer = generated_text[len(prompt):].strip()
    else:
        answer = generated_text.strip()

    # Take only the first line/sentence as answer
    answer = answer.split('\n')[0].strip()

    # Remove common prefixes
    for prefix in ["Trả lời:", "Câu trả lời:", "Đáp án:"]:
        if answer.startswith(prefix):
            answer = answer[len(prefix):].strip()

    return answer

def evaluate_viquad(config, model, tokenizer, dataset, max_samples=None):
    """Evaluate on ViQuAD dataset"""
    results = {
        "exact_match": [],
        "f1": [],
        "answerable_em": [],
        "answerable_f1": [],
        "unanswerable_em": [],
        "unanswerable_f1": []
    }

    predictions = []
    references = []

    # Limit samples for speed
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    print(f"Evaluating on {len(dataset)} examples...")

    for idx, example in enumerate(tqdm(dataset, desc="Evaluating")):
        # Create prompt
        prompt = create_qa_prompt(example['context'], example['question'])

        # Generate answer
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.1,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )

        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        predicted_answer = extract_answer(generated_text, prompt)

        # Get ground truth answers
        is_impossible = example.get('is_impossible', False)
        if is_impossible:
            ground_truths = ["Không thể trả lời", "không thể trả lời", "Không biết"]
        else:
            # Handle case where answers might be None
            if example['answers'] is not None and 'text' in example['answers']:
                ground_truths = [ans.strip() for ans in example['answers']['text']]
            else:
                # Skip examples without answers
                print(f"Warning: Example {example['id']} has no answers, skipping...")
                continue

        # Calculate metrics
        em = metric_max_over_ground_truths(exact_match_score, predicted_answer, ground_truths)
        f1 = metric_max_over_ground_truths(f1_score, predicted_answer, ground_truths)

        results["exact_match"].append(em)
        results["f1"].append(f1)

        if is_impossible:
            results["unanswerable_em"].append(em)
            results["unanswerable_f1"].append(f1)
        else:
            results["answerable_em"].append(em)
            results["answerable_f1"].append(f1)

        predictions.append({
            "id": example['id'],
            "question": example['question'],
            "predicted_answer": predicted_answer,
            "ground_truth": ground_truths,
            "exact_match": em,
            "f1": f1
        })

        # Log progress every 100 examples
        if (idx + 1) % 100 == 0:
            current_em = sum(results["exact_match"]) / len(results["exact_match"])
            current_f1 = sum(results["f1"]) / len(results["f1"])
            print(f"Progress: {idx+1}/{len(dataset)} | EM: {current_em:.4f} | F1: {current_f1:.4f}")

    # Calculate final metrics
    final_results = {
        "overall_em": sum(results["exact_match"]) / len(results["exact_match"]) if results["exact_match"] else 0,
        "overall_f1": sum(results["f1"]) / len(results["f1"]) if results["f1"] else 0,
        "answerable_em": sum(results["answerable_em"]) / len(results["answerable_em"]) if results["answerable_em"] else 0,
        "answerable_f1": sum(results["answerable_f1"]) / len(results["answerable_f1"]) if results["answerable_f1"] else 0,
        "unanswerable_em": sum(results["unanswerable_em"]) / len(results["unanswerable_em"]) if results["unanswerable_em"] else 0,
        "unanswerable_f1": sum(results["unanswerable_f1"]) / len(results["unanswerable_f1"]) if results["unanswerable_f1"] else 0,
        "num_examples": len(dataset),
        "num_answerable": len(results["answerable_em"]),
        "num_unanswerable": len(results["unanswerable_em"])
    }

    return final_results, predictions

def run_viquad_eval(config):
    """Run ViQuAD evaluation"""
    print("=" * 80)
    print("UIT-ViQuAD 2.0: Reading Comprehension Evaluation")
    print("=" * 80)
    print(f"Model: {config['model_name']}")
    print(f"Checkpoint: {config['checkpoint']}")
    print()

    # Load model
    model, tokenizer = load_model(config)

    # Load dataset
    print("Loading ViQuAD dataset...")
    dataset = load_dataset(config['datasets']['viquad'])

    # Use validation set (test set has no answers)
    test_set = dataset['validation']
    print(f"Validation set size: {len(test_set)}")

    # For fast evaluation, sample 500 examples (adjust as needed)
    max_samples = 500  # Set to None to evaluate on full test set
    if max_samples:
        print(f"Using {max_samples} samples for fast evaluation")

    # Run evaluation
    print("\nStarting evaluation...")
    final_results, predictions = evaluate_viquad(config, model, tokenizer, test_set, max_samples)

    # Save results
    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    output_data = {
        "evaluation": "UIT-ViQuAD 2.0",
        "model": config['model_name'],
        "checkpoint": config['checkpoint'],
        "timestamp": datetime.now().isoformat(),
        "metrics": final_results,
        "predictions": predictions[:100]  # Save first 100 predictions as samples
    }

    output_file = f"{output_dir}/viquad_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Results saved to: {output_file}")

    # Print summary
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"Overall Exact Match: {final_results['overall_em']:.4f}")
    print(f"Overall F1 Score:    {final_results['overall_f1']:.4f}")
    print(f"\nAnswerable Questions:")
    print(f"  EM: {final_results['answerable_em']:.4f}")
    print(f"  F1: {final_results['answerable_f1']:.4f}")
    print(f"\nUnanswerable Questions:")
    print(f"  EM: {final_results['unanswerable_em']:.4f}")
    print(f"  F1: {final_results['unanswerable_f1']:.4f}")
    print(f"\nExamples evaluated: {final_results['num_examples']}")
    print("=" * 80)

    return output_data

def main():
    """Main execution"""
    config = load_config()

    try:
        results = run_viquad_eval(config)
        print("\n✓ ViQuAD evaluation completed successfully!")
        return 0
    except Exception as e:
        print(f"\n✗ ViQuAD evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
