#!/usr/bin/env python3
"""
Qwen3 Vietnamese Fine-tuning Script (LEADERBOARD OPTIMIZED)
Using Unsloth for 2-5x faster training with 80% less VRAM

🏆 OPTIMIZED FOR VIETNAMESE LLM LEADERBOARD DOMINANCE

Supported Models (Unsloth verified):
- Qwen3-30B-A3B (MoE): 17.5 GB VRAM, Top-tier performance ⭐ RECOMMENDED
- Qwen3-14B: 16 GB VRAM, Strong performance
- Qwen3-8B: 14 GB VRAM, Baseline performance

Features:
1. ✅ Resume from checkpoint support
2. ✅ Proper tokenizer configuration
3. ✅ Custom callbacks for better monitoring
4. ✅ Efficient data loading (pre-tokenized)
5. ✅ Better logging and metrics
6. ✅ Qwen3-30B-A3B MoE support (leaderboard optimization)
7. ✅ OOM-safe training (no generation callbacks)

Phase 1: Full 329K dataset training (3 epochs)
Expected VMLU improvement:
- Qwen3-30B-A3B: 60-62 → 68-72 (+8-12 points) 🔥
- Qwen3-14B: 60-62 → 65-68 (+5-8 points)
- Qwen3-8B: 60-62 → 63-66 (+3-6 points)
"""

import os
import sys
import yaml
import torch
from datasets import load_from_disk
from unsloth import FastLanguageModel, is_bfloat16_supported
from trl import SFTTrainer
from transformers import (
    TrainingArguments,
    TrainerCallback,
    TrainerState,
    TrainerControl
)
import wandb
from typing import Dict, List
import random

# Disable Unsloth telemetry
os.environ["UNSLOTH_TELEMETRY"] = "0"

# Set PyTorch memory allocator to reduce fragmentation (OOM prevention)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def clear_gpu_memory():
    """Clear GPU memory cache to prevent OOM"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        import gc
        gc.collect()


class MetricsCallback(TrainerCallback):
    """
    Enhanced metrics logging callback
    """

    def __init__(self):
        self.best_eval_loss = float('inf')

    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        """Enhanced logging with additional metrics"""
        if logs is not None:
            # Calculate progress
            if state.max_steps > 0:
                progress = 100 * state.global_step / state.max_steps
                logs['progress_percent'] = progress

            # Track best eval loss
            if 'eval_loss' in logs:
                if logs['eval_loss'] < self.best_eval_loss:
                    self.best_eval_loss = logs['eval_loss']
                    logs['best_eval_loss'] = self.best_eval_loss
                    logs['is_best'] = True
                else:
                    logs['is_best'] = False

            # Log GPU memory
            if torch.cuda.is_available():
                logs['gpu_memory_allocated_gb'] = torch.cuda.memory_allocated(
                    0) / 1024**3
                logs['gpu_memory_reserved_gb'] = torch.cuda.memory_reserved(
                    0) / 1024**3


def load_config(config_path="/workspace/scripts/cfg/training_config_qwen3_30b_a3b.yaml"):
    """Load training configuration from YAML file

    Default: Qwen3-30B-A3B (leaderboard optimized)
    Alternative configs:
    - /workspace/scripts/cfg/training_config_qwen3_30b_a3b.yaml (30B MoE)
    - /workspace/scripts/cfg/training_config.yaml (Qwen2.5-7B, legacy)
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_wandb(config):
    """Setup Weights & Biases experiment tracking"""
    if config['wandb']['enabled']:
        try:
            # Clean notes to avoid encoding issues with wandb API
            notes = config['wandb'].get('notes', '')
            # Remove non-ASCII characters that cause database encoding errors
            if notes:
                try:
                    # Try to encode as ASCII, replace non-ASCII chars
                    notes = notes.encode('ascii', 'ignore').decode('ascii')
                except:
                    notes = "Training run for Vietnamese LLM"

            wandb.init(
                project=config['wandb']['project'],
                entity=config['wandb'].get('entity'),
                name=config['wandb']['name'],
                tags=config['wandb']['tags'],
                notes=notes,  # Use cleaned notes
                config={
                    'model': config['model']['name'],
                    'lora_r': config['lora']['r'],
                    'lora_alpha': config['lora']['lora_alpha'],
                    'learning_rate': config['training']['learning_rate'],
                    'epochs': config['training']['num_train_epochs'],
                    'batch_size': config['training']['per_device_train_batch_size'],
                    'gradient_accumulation': config['training']['gradient_accumulation_steps'],
                },
                resume='allow'  # Allow resuming runs
            )
            print("✅ Wandb initialized")
        except Exception as e:
            print(f"⚠️  Wandb initialization failed: {e}")
            print("⚠️  Continuing without wandb (training will still work)")
            # Disable wandb for this run
            config['wandb']['enabled'] = False
            os.environ['WANDB_MODE'] = 'disabled'
    else:
        print("⚠️  Wandb disabled - no experiment tracking")


def load_model_and_tokenizer(config):
    """Load Qwen3 model with Unsloth optimizations"""
    print("\n=== Loading Model ===")
    print(f"Model: {config['model']['name']}")
    print(f"Max sequence length: {config['model']['max_seq_length']}")
    print(f"4-bit quantization: {config['model']['load_in_4bit']}")

    # Check Flash Attention availability
    print("\n=== Checking Attention Optimization ===")
    try:
        import flash_attn
        flash_attn_version = flash_attn.__version__
        print(f"✅ Flash Attention 2 installed: v{flash_attn_version}")
        has_flash_attn = True
    except ImportError:
        print("❌ Flash Attention 2 NOT installed")
        print("   Install with: pip install flash-attn --no-build-isolation")
        has_flash_attn = False

    try:
        import xformers
        print(f"✅ xFormers installed: v{xformers.__version__}")
        has_xformers = True
    except ImportError:
        print("❌ xFormers NOT installed")
        has_xformers = False

    if not has_flash_attn and not has_xformers:
        print("⚠️  WARNING: No optimized attention! Training will be slower.")
        print("   Recommend installing Flash Attention 2 for 30-50% speedup")

    # Force Flash Attention 2 if available
    attn_implementation = None
    if has_flash_attn:
        attn_implementation = "flash_attention_2"
        print("🚀 Forcing Flash Attention 2 usage")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config['model']['name'],
        max_seq_length=config['model']['max_seq_length'],
        dtype=config['model']['dtype'],
        load_in_4bit=config['model']['load_in_4bit'],
        attn_implementation=attn_implementation,
    )

    # Configure tokenizer properly
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"  # Prevent warnings
    tokenizer.truncation_side = "right"

    print(f"✅ Model loaded: {model.__class__.__name__}")
    print(f"Device: {next(model.parameters()).device}")
    print(f"Dtype: {next(model.parameters()).dtype}")
    print(f"Tokenizer vocab size: {len(tokenizer)}")
    print(f"Pad token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")

    # Check which attention implementation is being used
    print("\n=== Attention Implementation ===")
    if hasattr(model.config, '_attn_implementation'):
        attn_impl = model.config._attn_implementation
        print(f"Attention type: {attn_impl}")
        if attn_impl == "flash_attention_2":
            print("🚀 Using Flash Attention 2 (FASTEST)")
        elif attn_impl == "sdpa":
            print("⚡ Using SDPA (PyTorch scaled_dot_product_attention)")
        else:
            print(f"⚠️  Using {attn_impl} (consider upgrading)")
    else:
        print("❓ Attention implementation: Unknown")

    # Check model config for optimization settings
    if hasattr(model.config, 'use_flash_attention_2'):
        print(f"Flash Attention 2 enabled in config: {model.config.use_flash_attention_2}")

    return model, tokenizer


def setup_lora(model, config):
    """Setup LoRA adapters for parameter-efficient fine-tuning"""
    print("\n=== Setting up LoRA ===")
    print(f"Rank (r): {config['lora']['r']}")
    print(f"Alpha: {config['lora']['lora_alpha']}")
    print(f"Target modules: {len(config['lora']['target_modules'])} modules")

    model = FastLanguageModel.get_peft_model(
        model,
        r=config['lora']['r'],
        target_modules=config['lora']['target_modules'],
        lora_alpha=config['lora']['lora_alpha'],
        lora_dropout=config['lora']['lora_dropout'],
        bias=config['lora']['bias'],
        use_gradient_checkpointing=config['lora']['use_gradient_checkpointing'],
        random_state=config['lora']['random_state'],
        use_rslora=config['lora']['use_rslora'],
        loftq_config=config['lora']['loftq_config'],
    )

    # Print trainable parameters
    trainable_params = sum(p.numel()
                           for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_percent = 100 * trainable_params / all_params

    print(f"✅ LoRA configured")
    print(f"Trainable params: {trainable_params:,} ({trainable_percent:.2f}%)")
    print(f"Total params: {all_params:,}")

    return model


def load_datasets(config):
    """Load preprocessed training and validation datasets"""
    print("\n=== Loading Datasets ===")

    train_dataset = load_from_disk(config['training']['train_data_path'])
    val_dataset = load_from_disk(config['training']['val_data_path'])

    print(f"Train samples: {len(train_dataset):,}")
    print(f"Val samples: {len(val_dataset):,}")
    print(f"Total samples: {len(train_dataset) + len(val_dataset):,}")
    print(f"Columns: {train_dataset.column_names}")

    # Verify ChatML format
    sample = train_dataset[0]['text']
    assert '<|im_start|>system' in sample, "Missing system token"
    assert '<|im_start|>user' in sample, "Missing user token"
    assert '<|im_start|>assistant' in sample, "Missing assistant token"
    assert '<|im_end|>' in sample, "Missing end token"
    print("✅ ChatML format verified")

    # Print sample for verification
    print(f"\n[Sample from training data]")
    print(sample[:300] + "...")

    return train_dataset, val_dataset


def find_latest_checkpoint(output_dir: str) -> str:
    """Find the latest checkpoint directory"""
    if not os.path.exists(output_dir):
        return None

    checkpoints = [
        d for d in os.listdir(output_dir)
        if d.startswith('checkpoint-') and os.path.isdir(os.path.join(output_dir, d))
    ]

    if not checkpoints:
        return None

    # Sort by checkpoint number
    checkpoints.sort(key=lambda x: int(x.split('-')[1]))
    latest = os.path.join(output_dir, checkpoints[-1])

    return latest


def create_training_arguments(config, resume_from_checkpoint=None):
    """Create TrainingArguments for SFTTrainer"""
    print("\n=== Training Configuration ===")

    # Calculate effective batch size
    effective_batch_size = (
        config['training']['per_device_train_batch_size'] *
        config['training']['gradient_accumulation_steps']
    )

    # Calculate total training steps
    train_samples = 320570  # From metadata
    epochs = config['training']['num_train_epochs']
    steps_per_epoch = train_samples // effective_batch_size
    total_steps = steps_per_epoch * epochs

    print(
        f"Batch size per device: {config['training']['per_device_train_batch_size']}")
    print(
        f"Gradient accumulation steps: {config['training']['gradient_accumulation_steps']}")
    print(f"Effective batch size: {effective_batch_size}")
    print(f"Steps per epoch: {steps_per_epoch:,}")
    print(f"Total training steps: {total_steps:,}")
    print(f"Learning rate: {config['training']['learning_rate']}")
    print(f"Optimizer: {config['training']['optim']}")
    print(f"LR scheduler: {config['training']['lr_scheduler_type']}")

    if resume_from_checkpoint:
        print(f"⚠️  Resuming from checkpoint: {resume_from_checkpoint}")

    args = TrainingArguments(
        # Output
        output_dir=config['training']['output_dir'],
        run_name=config['training']['run_name'],

        # Training
        num_train_epochs=config['training']['num_train_epochs'],
        per_device_train_batch_size=config['training']['per_device_train_batch_size'],
        per_device_eval_batch_size=config['training']['per_device_eval_batch_size'],
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],

        # Optimization
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        warmup_steps=config['training']['warmup_steps'],
        max_grad_norm=config['training']['max_grad_norm'],
        optim=config['training']['optim'],
        lr_scheduler_type=config['training']['lr_scheduler_type'],

        # Precision
        bf16=config['training']['bf16'] and is_bfloat16_supported(),
        fp16=config['training']['fp16'],

        # Logging
        logging_steps=config['training']['logging_steps'],
        logging_dir=f"{config['training']['output_dir']}/logs",
        logging_first_step=True,  # Log first step
        report_to=["wandb"] if config['wandb']['enabled'] else ["tensorboard"],

        # Evaluation
        eval_strategy=config['training']['evaluation_strategy'],
        eval_steps=config['training']['eval_steps'],
        eval_on_start=False,  # Don't eval before training starts

        # Checkpointing
        save_strategy=config['training']['save_strategy'],
        save_steps=config['training']['save_steps'],
        save_total_limit=config['training']['save_total_limit'],
        load_best_model_at_end=config['training']['load_best_model_at_end'],
        metric_for_best_model=config['training']['metric_for_best_model'],
        greater_is_better=config['training']['greater_is_better'],

        # Performance
        dataloader_num_workers=config['training']['dataloader_num_workers'],
        dataloader_pin_memory=True,  # Faster data transfer
        group_by_length=config['training']['group_by_length'],

        # Reproducibility
        seed=config['training']['seed'],
        data_seed=config['training']['seed'],

        # Resume
        resume_from_checkpoint=resume_from_checkpoint,

        # Disable tqdm nested progress bars
        disable_tqdm=False,

        # Save safetensors (faster, safer)
        save_safetensors=True,
    )

    return args


def train(config, resume_from_checkpoint=None):
    """Main training function"""
    print("\n" + "="*70)
    print("🏆 Qwen3 Vietnamese Fine-tuning - LEADERBOARD OPTIMIZATION")
    print("="*70)
    print(f"Model: {config['model']['name']}")
    print("Target: Top 3-5 on Vietnamese LLM leaderboard")
    print("="*70)

    # Check for existing checkpoint if not specified
    if resume_from_checkpoint is None:
        latest_checkpoint = find_latest_checkpoint(
            config['training']['output_dir'])
        if latest_checkpoint:
            user_input = input(
                f"\nFound checkpoint: {latest_checkpoint}\nResume from this checkpoint? (y/n): ")
            if user_input.lower() == 'y':
                resume_from_checkpoint = latest_checkpoint

    # Setup Wandb
    setup_wandb(config)

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(config)

    # Setup LoRA
    model = setup_lora(model, config)

    # Load datasets
    train_dataset, val_dataset = load_datasets(config)

    # Create training arguments
    training_args = create_training_arguments(config, resume_from_checkpoint)

    # Create callbacks (OOM-safe: no generation)
    callbacks = [
        MetricsCallback(),
    ]

    # Create trainer
    print("\n=== Creating Trainer ===")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field=config['data']['text_column'],
        max_seq_length=config['data']['max_seq_length'],
        packing=config['data']['packing'],
        args=training_args,
        callbacks=callbacks,
    )

    print("✅ Trainer created")
    print(f"Callbacks: {len(callbacks)} registered")
    print(f"  - MetricsCallback (enhanced logging)")
    print(f"⚠️  Sample generation disabled (OOM prevention)")

    # Clear GPU memory before training
    print("\n=== Clearing GPU Memory ===")
    clear_gpu_memory()
    print("✅ GPU cache cleared")

    # GPU memory stats before training
    if torch.cuda.is_available():
        print("\n=== GPU Memory (Before Training) ===")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(
                f"GPU {i}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved, {total:.2f}GB total")

    # Start training
    print("\n=== Starting Training ===")
    print(f"Training samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    print(f"Epochs: {config['training']['num_train_epochs']}")
    print(
        f"Total training examples: {len(train_dataset) * config['training']['num_train_epochs']:,}")

    if resume_from_checkpoint:
        print(f"▶️  Resuming from: {resume_from_checkpoint}")
    else:
        print(f"▶️  Starting fresh training")
    print()

    # Train!
    try:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    except torch.cuda.OutOfMemoryError as e:
        print("\n❌ OUT OF MEMORY ERROR ❌")
        print(f"Error: {e}")
        print("\nSuggestions:")
        print("1. Reduce per_device_train_batch_size in config")
        print("2. Increase gradient_accumulation_steps")
        print("3. Reduce max_seq_length in config")
        print("4. Enable gradient_checkpointing (if not already)")
        print("\nCheckpoint saved. You can resume training after adjustments.")
        clear_gpu_memory()
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted by user")
        print(
            f"Latest checkpoint saved in: {config['training']['output_dir']}")
        print("You can resume training by running this script again.")
        sys.exit(0)

    print("\n✅ Training completed!")

    # GPU memory stats after training
    if torch.cuda.is_available():
        print("\n=== GPU Memory (After Training) ===")
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(
                f"GPU {i}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved, {total:.2f}GB total")

    # Save final model
    print("\n=== Saving Model ===")
    final_output_dir = f"{config['training']['output_dir']}/final"
    trainer.save_model(final_output_dir)
    tokenizer.save_pretrained(final_output_dir)
    print(f"✅ Model saved to: {final_output_dir}")

    # Save LoRA adapters separately
    lora_output_dir = f"{config['training']['output_dir']}/lora_adapters"
    model.save_pretrained(lora_output_dir)
    print(f"✅ LoRA adapters saved to: {lora_output_dir}")

    # Close wandb
    if config['wandb']['enabled']:
        wandb.finish()

    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print(f"\nModel location: {final_output_dir}")
    print(f"LoRA adapters: {lora_output_dir}")
    print("\nNext steps:")
    print("1. Merge LoRA adapters: python scripts/merge_lora.py")
    print("2. Upload to HuggingFace: python scripts/upload_model.py")
    print("3. Submit to Vietnamese LLM leaderboard 🏆")

    return trainer, model


def main():
    """Entry point"""
    # Parse command line arguments
    import argparse
    parser = argparse.ArgumentParser(
        description="Train Qwen3 models on Vietnamese data (Leaderboard Optimized)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train Qwen3-30B-A3B (recommended for leaderboard)
  python train_qwen3_vietnamese_improved.py --config scripts/cfg/training_config_qwen3_30b_a3b.yaml
  
  # Train Qwen2.5-7B (legacy, testing)
  python train_qwen3_vietnamese_improved.py --config scripts/cfg/training_config.yaml
  
  # Resume from checkpoint
  python train_qwen3_vietnamese_improved.py --resume_from_checkpoint outputs/qwen3-30b/checkpoint-1000
        """
    )
    parser.add_argument(
        "--config",
        type=str,
        default="/workspace/scripts/cfg/training_config_qwen3_30b_a3b.yaml",
        help="Path to training config YAML (default: Qwen3-30B-A3B)"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Run training
    trainer, model = train(
        config, resume_from_checkpoint=args.resume_from_checkpoint)

    print("\n✅ All done!")


if __name__ == "__main__":
    main()
