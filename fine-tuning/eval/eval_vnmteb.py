#!/usr/bin/env python3
"""
VN-MTEB Selective Evaluation Script
Evaluates on selected Vietnamese MTEB tasks (classification focus)
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

def load_config():
    """Load model configuration"""
    config_path = Path(__file__).parent.parent / "configs" / "model_config.json"
    with open(config_path, 'r') as f:
        return json.load(f)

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

def get_text_embedding(model, tokenizer, text, max_length=512):
    """Extract embedding from model's hidden states"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(model.device)

    with torch.no_grad():
        outputs = model.base_model(**inputs, output_hidden_states=True)
        # Use last hidden state, mean pool
        hidden_states = outputs.hidden_states[-1]
        # Mean pooling
        embedding = hidden_states.mean(dim=1).squeeze()

    return embedding.cpu().numpy()

def evaluate_classification(model, tokenizer, dataset, label_col='label', text_col='text', max_samples=1000):
    """Evaluate classification task"""
    # Limit samples for speed
    if len(dataset) > max_samples:
        dataset = dataset.shuffle(seed=42).select(range(max_samples))

    embeddings = []
    labels = []

    print(f"Extracting embeddings from {len(dataset)} examples...")
    for example in tqdm(dataset):
        # Get text
        if text_col in example:
            text = example[text_col]
        elif 'sentence' in example:
            text = example['sentence']
        else:
            # Try to find text field
            for key in example.keys():
                if isinstance(example[key], str):
                    text = example[key]
                    break

        # Get embedding
        emb = get_text_embedding(model, tokenizer, text)
        embeddings.append(emb)
        labels.append(example[label_col])

    embeddings = np.array(embeddings)
    labels = np.array(labels)

    # Simple nearest-centroid classification
    unique_labels = np.unique(labels)
    centroids = {}
    for label in unique_labels:
        mask = labels == label
        centroids[label] = embeddings[mask].mean(axis=0)

    # Predict
    predictions = []
    for emb in embeddings:
        # Find closest centroid
        distances = {label: np.linalg.norm(emb - centroid)
                    for label, centroid in centroids.items()}
        pred = min(distances, key=distances.get)
        predictions.append(pred)

    accuracy = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average='macro')

    return {
        "accuracy": accuracy,
        "f1_macro": f1,
        "num_samples": len(dataset),
        "num_classes": len(unique_labels)
    }

def evaluate_dataset(model, tokenizer, dataset_name, max_samples=1000):
    """Evaluate on a specific VN-MTEB dataset"""
    print(f"\n{'=' * 80}")
    print(f"Evaluating: {dataset_name}")
    print(f"{'=' * 80}")

    try:
        # Load dataset
        print(f"Loading {dataset_name}...")
        dataset = load_dataset(dataset_name)

        # Determine which split to use
        if 'test' in dataset:
            eval_split = dataset['test']
        elif 'validation' in dataset:
            eval_split = dataset['validation']
        else:
            # Use train split
            eval_split = dataset['train']

        print(f"Using split with {len(eval_split)} examples")

        # Determine task type and evaluate
        # Most VN-MTEB datasets are classification or retrieval
        # For simplicity, we'll treat them as classification

        results = evaluate_classification(model, tokenizer, eval_split, max_samples=max_samples)

        print(f"\nResults for {dataset_name}:")
        print(f"  Accuracy: {results['accuracy']:.4f}")
        print(f"  F1 (macro): {results['f1_macro']:.4f}")

        return results

    except Exception as e:
        print(f"✗ Error evaluating {dataset_name}: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

def run_vnmteb_eval(config):
    """Run VN-MTEB selective evaluation"""
    print("=" * 80)
    print("VN-MTEB: Selective Embedding Evaluation")
    print("=" * 80)
    print(f"Model: {config['model_name']}")
    print(f"Checkpoint: {config['checkpoint']}")
    print()

    # Load model
    model, tokenizer = load_model(config)

    # Get selected datasets
    selected_datasets = config['datasets']['vnmteb']
    print(f"Evaluating on {len(selected_datasets)} datasets:")
    for ds in selected_datasets:
        print(f"  - {ds}")
    print()

    # Evaluate each dataset
    all_results = {}
    for dataset_name in selected_datasets:
        results = evaluate_dataset(model, tokenizer, dataset_name, max_samples=500)
        all_results[dataset_name] = results

    # Calculate average scores
    valid_results = {k: v for k, v in all_results.items() if "error" not in v}
    if valid_results:
        avg_accuracy = np.mean([v['accuracy'] for v in valid_results.values()])
        avg_f1 = np.mean([v['f1_macro'] for v in valid_results.values()])
    else:
        avg_accuracy = 0
        avg_f1 = 0

    # Save results
    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    output_data = {
        "evaluation": "VN-MTEB Selective",
        "model": config['model_name'],
        "checkpoint": config['checkpoint'],
        "timestamp": datetime.now().isoformat(),
        "datasets_evaluated": len(valid_results),
        "datasets_failed": len(all_results) - len(valid_results),
        "metrics": {
            "average_accuracy": avg_accuracy,
            "average_f1_macro": avg_f1
        },
        "per_dataset_results": all_results
    }

    output_file = f"{output_dir}/vnmteb_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Results saved to: {output_file}")

    # Print summary
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"Datasets evaluated: {len(valid_results)}/{len(selected_datasets)}")
    print(f"Average Accuracy: {avg_accuracy:.4f}")
    print(f"Average F1 (macro): {avg_f1:.4f}")
    print("\nPer-dataset results:")
    for dataset_name, results in all_results.items():
        if "error" not in results:
            print(f"  {dataset_name.split('/')[-1]}:")
            print(f"    Accuracy: {results['accuracy']:.4f}, F1: {results['f1_macro']:.4f}")
        else:
            print(f"  {dataset_name.split('/')[-1]}: ERROR - {results['error']}")
    print("=" * 80)

    return output_data

def main():
    """Main execution"""
    config = load_config()

    try:
        results = run_vnmteb_eval(config)
        print("\n✓ VN-MTEB evaluation completed successfully!")
        return 0
    except Exception as e:
        print(f"\n✗ VN-MTEB evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
