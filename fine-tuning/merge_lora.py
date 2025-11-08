#!/usr/bin/env python3
"""
Merge LoRA Adapters into Base Model

This script merges the trained LoRA adapters back into the base model
to create a standalone model that can be used without LoRA.

Benefits of merging:
1. Faster inference (no LoRA overhead)
2. Standard model format (compatible with all tools)
3. Easier deployment
4. Can be quantized further (GGUF, AWQ, GPTQ)
"""

import os
import torch
import argparse
from unsloth import FastLanguageModel

def merge_lora(
    base_model_name: str,
    lora_adapter_path: str,
    output_path: str,
    max_seq_length: int = 4096,
):
    """
    Merge LoRA adapters into base model

    Args:
        base_model_name: Name of base model (e.g., "Qwen/Qwen2.5-7B-Instruct")
        lora_adapter_path: Path to LoRA adapters directory
        output_path: Output path for merged model
        max_seq_length: Maximum sequence length
    """
    print("\n" + "="*70)
    print("MERGING LORA ADAPTERS")
    print("="*70)
    print(f"Base model: {base_model_name}")
    print(f"LoRA adapters: {lora_adapter_path}")
    print(f"Output: {output_path}")

    # Load model with LoRA adapters
    print("\n[1/4] Loading model with LoRA adapters...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=False,  # Load in full precision for merging
    )

    # Load LoRA adapters
    print("[2/4] Loading LoRA weights...")
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, lora_adapter_path)

    # Merge adapters into base model
    print("[3/4] Merging LoRA adapters into base model...")
    model = model.merge_and_unload()

    print("✅ LoRA adapters merged successfully")

    # Save merged model
    print(f"\n[4/4] Saving merged model to {output_path}...")
    os.makedirs(output_path, exist_ok=True)

    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    print(f"✅ Merged model saved to: {output_path}")

    # Print model size
    model_size_gb = sum(
        os.path.getsize(os.path.join(output_path, f))
        for f in os.listdir(output_path)
        if os.path.isfile(os.path.join(output_path, f))
    ) / (1024 ** 3)

    print(f"\nModel size: {model_size_gb:.2f} GB")

    print("\n" + "="*70)
    print("MERGE COMPLETE!")
    print("="*70)
    print(f"\nMerged model location: {output_path}")
    print("\nNext steps:")
    print("1. Test merged model: python scripts/test_model.py")
    print("2. Upload to HuggingFace: python scripts/upload_model.py")
    print("3. (Optional) Convert to GGUF: python scripts/convert_to_gguf.py")

def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapters into base model")
    parser.add_argument(
        "--base_model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Base model name or path"
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default="/workspace/outputs/qwen3-vietnamese-phase1/lora_adapters",
        help="Path to LoRA adapters"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/workspace/outputs/qwen3-vietnamese-merged",
        help="Output path for merged model"
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=4096,
        help="Maximum sequence length"
    )

    args = parser.parse_args()

    merge_lora(
        base_model_name=args.base_model,
        lora_adapter_path=args.lora_path,
        output_path=args.output,
        max_seq_length=args.max_seq_length,
    )

if __name__ == "__main__":
    main()
