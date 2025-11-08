#!/usr/bin/env python3
"""Validate training setup"""

import yaml
import os
from datasets import load_from_disk

print('='*70)
print('TRAINING SETUP VALIDATION')
print('='*70)

# 1. Check config
print('\n1. CONFIG FILE')
config_path = '/workspace/scripts/cfg/training_config_qwen3_30b_ULTRA_AGGRESSIVE.yaml'
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

print(f"   ✅ Config loaded: {config_path}")
print(f"   Model: {config['model']['name']}")
print(f"   Epochs: {config['training']['num_train_epochs']}")
print(f"   Batch size: {config['training']['per_device_train_batch_size']}")
print(f"   Learning rate: {config['training']['learning_rate']}")
print(f"   Eval strategy: {config['training']['evaluation_strategy']}")

# 2. Check training data
print('\n2. TRAINING DATA')
train_path = config['training']['train_data_path']
val_path = config['training']['val_data_path']

if os.path.exists(train_path):
    train_ds = load_from_disk(train_path)
    print(f"   ✅ Train data: {len(train_ds):,} samples")

    # Verify ChatML format
    sample = train_ds[0]['text']
    has_system = '<|im_start|>system' in sample
    has_user = '<|im_start|>user' in sample
    has_assistant = '<|im_start|>assistant' in sample
    has_end = '<|im_end|>' in sample

    if all([has_system, has_user, has_assistant, has_end]):
        print(f"   ✅ ChatML format verified")
    else:
        print(f"   ❌ ChatML format INVALID")
        print(f"      system: {has_system}, user: {has_user}, assistant: {has_assistant}, end: {has_end}")
else:
    print(f"   ❌ Train data NOT FOUND: {train_path}")

if os.path.exists(val_path):
    val_ds = load_from_disk(val_path)
    print(f"   ✅ Val data: {len(val_ds):,} samples")
else:
    print(f"   ❌ Val data NOT FOUND: {val_path}")

# 3. Check output directory
print('\n3. OUTPUT DIRECTORY')
output_dir = config['training']['output_dir']
if os.path.exists(output_dir):
    checkpoints = [d for d in os.listdir(output_dir) if d.startswith('checkpoint-')]
    if checkpoints:
        print(f"   ⚠️  Found {len(checkpoints)} existing checkpoints")
        print(f"      Latest: {sorted(checkpoints)[-1]}")
    else:
        print(f"   ✅ Output dir exists (empty - fresh training)")
else:
    print(f"   ✅ Output dir will be created: {output_dir}")

# 4. Check dependencies
print('\n4. DEPENDENCIES')
try:
    import unsloth
    print(f"   ✅ Unsloth installed")
except ImportError:
    print(f"   ❌ Unsloth NOT installed")

try:
    import flash_attn
    print(f"   ✅ Flash Attention 2 installed (v{flash_attn.__version__})")
except ImportError:
    print(f"   ⚠️  Flash Attention 2 NOT installed (training will be slower)")

try:
    import wandb
    print(f"   ✅ Wandb installed")
    if config['wandb']['enabled']:
        print(f"      Wandb ENABLED: project={config['wandb']['project']}")
    else:
        print(f"      Wandb disabled")
except ImportError:
    print(f"   ❌ Wandb NOT installed")

# 5. Check GPU
print('\n5. GPU')
import torch
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"   ✅ GPU available: {gpu_name}")
    print(f"      Total memory: {total_mem:.1f} GB")

    # Estimate if we have enough memory
    if total_mem < 80:
        print(f"   ⚠️  WARNING: GPU has <80GB, may OOM with batch_size={config['training']['per_device_train_batch_size']}")
else:
    print(f"   ❌ No GPU available")

print('\n' + '='*70)
print('SUMMARY')
print('='*70)

issues = []

if not os.path.exists(train_path):
    issues.append("Training data not found")

if not os.path.exists(val_path) and config['training']['evaluation_strategy'] != 'no':
    issues.append("Validation data not found but eval is enabled")

if issues:
    print("❌ ISSUES FOUND:")
    for issue in issues:
        print(f"   - {issue}")
else:
    print("✅ ALL CHECKS PASSED - Ready to train!")
    print("\nTo start training:")
    print(f"   python scripts/train_qwen3_vietnamese_improved.py \\")
    print(f"     --config {config_path}")

print('='*70)
