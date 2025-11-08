#!/usr/bin/env python3
"""
Complete Vietnamese Dataset Downloader
Downloads all 6 required datasets for fine-tuning Qwen3-8B Vietnamese LLM

Priority 1: OpenOrca-Viet, VILM Pretrain-Instruction-2
Priority 2: Vietnamese UltraChat, Bactrian-X
Priority 3: 5CD-AI Math, 5CD-AI Multi-turn Chat
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import traceback

# Check if datasets library is installed
try:
    from datasets import load_dataset
    import pandas as pd
    from huggingface_hub import login
except ImportError:
    print("❌ Required libraries not found!")
    print("Installing dependencies...")
    os.system("pip install datasets huggingface-hub pyarrow pandas --quiet")
    from datasets import load_dataset
    import pandas as pd
    from huggingface_hub import login

# Login to HuggingFace if token is available
try:
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token, add_to_git_credential=False)
        print("✅ Authenticated with HuggingFace")
    else:
        print("ℹ️  No HF_TOKEN found. Some gated datasets may not be accessible.")
except Exception as e:
    print(f"⚠️  HuggingFace authentication warning: {e}")

# Configuration
OUTPUT_DIR = Path("/workspace/vn-llm-datasets")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Dataset configurations
DATASETS = {
    "priority_1": [
        {
            "name": "OpenOrca-Viet",
            "hf_id": "vilm/OpenOrca-Viet",
            "output_file": "openorca_viet_121k.parquet",
            "expected_samples": 121000,
            "split": "train",
            "license": "Apache 2.0",
            "quality": "⭐⭐⭐⭐⭐",
            "description": "Multi-LLM distillation (GPT-4 + PaLM-2 + Claude)"
        },
        {
            "name": "VILM Pretrain-Instruction-2",
            "hf_id": "vilm/Pretrain-Instruction-2",
            "output_file": "vilm_pretrain_inst_459k.parquet",
            "expected_samples": 459000,
            "split": "train",
            "license": "Permissive (verify)",
            "quality": "⭐⭐⭐⭐⭐",
            "description": "Large-scale curated Vietnamese instructions"
        }
    ],
    "priority_2": [
        {
            "name": "Vietnamese UltraChat (Train)",
            "hf_id": "nguyenphuthien/vietnamese_ultrachat_200k",
            "output_file": "vn_ultrachat_train_207k.parquet",
            "expected_samples": 207834,
            "split": "sft_train",
            "license": "MIT",
            "quality": "⭐⭐⭐⭐",
            "description": "Multi-turn conversations"
        },
        {
            "name": "Vietnamese UltraChat (Test)",
            "hf_id": "nguyenphuthien/vietnamese_ultrachat_200k",
            "output_file": "vn_ultrachat_test_23k.parquet",
            "expected_samples": 23107,
            "split": "sft_test",
            "license": "MIT",
            "quality": "⭐⭐⭐⭐",
            "description": "Multi-turn conversations (test set)"
        },
        {
            "name": "Bactrian-X Vietnamese",
            "hf_id": "MBZUAI/Bactrian-X",
            "output_file": "bactrian_x_vi_67k.parquet",
            "expected_samples": 67000,
            "split": "train",
            "config": "vi",
            "license": "CC BY-NC 4.0 (Research only)",
            "quality": "⭐⭐⭐⭐",
            "description": "ChatGPT responses to Vietnamese prompts"
        }
    ],
    "priority_3": [
        {
            "name": "5CD-AI Vietnamese Math 40K",
            "hf_id": "5CD-AI/Vietnamese-meta-math-MetaMathQA-40K-gg-translated",
            "output_file": "5cd_vn_math_40k.parquet",
            "expected_samples": 40000,
            "split": "train",
            "license": "Unknown (check HF)",
            "quality": "⭐⭐⭐⭐",
            "description": "Math reasoning for VMLU"
        },
        {
            "name": "5CD-AI Multi-turn Chat",
            "hf_id": "5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca",
            "output_file": "5cd_multiturn_chat_12k.parquet",
            "expected_samples": 12700,
            "split": "train",
            "license": "Apache 2.0",
            "quality": "⭐⭐⭐⭐",
            "description": "Conversational depth"
        }
    ]
}


def download_dataset(config):
    """Download a single dataset from HuggingFace."""
    print(f"\n{'='*80}")
    print(f"📥 Downloading: {config['name']}")
    print(f"{'='*80}")
    print(f"Source: {config['hf_id']}")
    print(f"Expected samples: {config['expected_samples']:,}")
    print(f"License: {config['license']}")
    print(f"Quality: {config['quality']}")
    print(f"Description: {config['description']}")
    print()

    output_path = OUTPUT_DIR / config['output_file']

    # Check if already downloaded
    if output_path.exists():
        print(f"⚠️  File already exists: {output_path}")
        print(f"Checking if valid...")
        try:
            existing = pd.read_parquet(output_path)
            print(f"✅ Valid file found with {len(existing):,} samples")
            print(f"Skipping download. Delete file to re-download.")
            return True
        except Exception as e:
            print(f"❌ Existing file is corrupted: {e}")
            print(f"Re-downloading...")
            output_path.unlink()

    try:
        # Download from HuggingFace
        print(f"Downloading from HuggingFace...")
        start_time = datetime.now()

        if 'config' in config:
            # Dataset with config (like Bactrian-X)
            dataset = load_dataset(config['hf_id'], config['config'], split=config['split'])
        else:
            # Standard dataset
            dataset = load_dataset(config['hf_id'], split=config['split'])

        download_time = (datetime.now() - start_time).total_seconds()

        # Convert to pandas and save
        print(f"Converting to parquet...")
        df = dataset.to_pandas()

        # Save
        df.to_parquet(output_path, index=False)

        # Verify
        file_size_mb = output_path.stat().st_size / (1024 * 1024)

        print(f"\n✅ Download successful!")
        print(f"   Samples: {len(df):,}")
        print(f"   Size: {file_size_mb:.1f} MB")
        print(f"   Time: {download_time:.1f} seconds")
        print(f"   Saved to: {output_path}")

        # Verify sample count
        if abs(len(df) - config['expected_samples']) / config['expected_samples'] > 0.1:
            print(f"\n⚠️  WARNING: Sample count mismatch!")
            print(f"   Expected: {config['expected_samples']:,}")
            print(f"   Actual: {len(df):,}")

        # Show first row
        print(f"\n📊 Column schema:")
        for col in df.columns:
            print(f"   - {col}: {df[col].dtype}")

        print(f"\n📝 Sample row:")
        print(df.iloc[0].to_dict())

        return True

    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print(f"Traceback:")
        traceback.print_exc()

        # Clean up partial file
        if output_path.exists():
            output_path.unlink()

        return False


def main():
    """Main download orchestrator."""
    print("="*80)
    print("🇻🇳 VIETNAMESE LLM DATASET DOWNLOADER")
    print("="*80)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Track statistics
    stats = {
        "total": 0,
        "succeeded": 0,
        "failed": 0,
        "skipped": 0,
        "priority_1": {"attempted": 0, "succeeded": 0},
        "priority_2": {"attempted": 0, "succeeded": 0},
        "priority_3": {"attempted": 0, "succeeded": 0}
    }

    # Download Priority 1
    print("\n" + "="*80)
    print("🎯 PRIORITY 1: Critical Quality Datasets")
    print("="*80)
    for config in DATASETS["priority_1"]:
        stats["total"] += 1
        stats["priority_1"]["attempted"] += 1

        if download_dataset(config):
            stats["succeeded"] += 1
            stats["priority_1"]["succeeded"] += 1
        else:
            stats["failed"] += 1
            print(f"\n⚠️  Priority 1 dataset failed. Continuing with remaining datasets...")
            # Priority 1 failures are logged but we continue

    # Download Priority 2
    print("\n" + "="*80)
    print("🎯 PRIORITY 2: High Value Datasets")
    print("="*80)
    for config in DATASETS["priority_2"]:
        stats["total"] += 1
        stats["priority_2"]["attempted"] += 1

        if download_dataset(config):
            stats["succeeded"] += 1
            stats["priority_2"]["succeeded"] += 1
        else:
            stats["failed"] += 1
            print(f"\n⚠️  Priority 2 dataset failed. Continuing with remaining datasets...")

    # Download Priority 3
    print("\n" + "="*80)
    print("🎯 PRIORITY 3: Specialized Datasets")
    print("="*80)
    for config in DATASETS["priority_3"]:
        stats["total"] += 1
        stats["priority_3"]["attempted"] += 1

        if download_dataset(config):
            stats["succeeded"] += 1
            stats["priority_3"]["succeeded"] += 1
        else:
            stats["failed"] += 1
            print(f"\n⚠️  Priority 3 dataset failed. Continuing...")

    # Final summary
    print("\n" + "="*80)
    print("📊 DOWNLOAD SUMMARY")
    print("="*80)
    print(f"Total datasets: {stats['total']}")
    print(f"✅ Succeeded: {stats['succeeded']}")
    print(f"❌ Failed: {stats['failed']}")
    print()
    print(f"Priority 1: {stats['priority_1']['succeeded']}/{stats['priority_1']['attempted']}")
    print(f"Priority 2: {stats['priority_2']['succeeded']}/{stats['priority_2']['attempted']}")
    print(f"Priority 3: {stats['priority_3']['succeeded']}/{stats['priority_3']['attempted']}")
    print()

    # Calculate total samples and size
    total_samples = 0
    total_size_mb = 0

    for file in OUTPUT_DIR.glob("*.parquet"):
        try:
            df = pd.read_parquet(file)
            size_mb = file.stat().st_size / (1024 * 1024)
            total_samples += len(df)
            total_size_mb += size_mb
            print(f"  {file.name}: {len(df):,} samples, {size_mb:.1f} MB")
        except:
            pass

    print()
    print(f"📦 Total downloaded: {total_samples:,} samples, {total_size_mb:.1f} MB")
    print(f"🕐 End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    if stats['failed'] == 0:
        print("✅ All downloads completed successfully!")
    elif stats['priority_1']['succeeded'] == stats['priority_1']['attempted']:
        print("✅ All Priority 1 datasets downloaded successfully!")
        print("⚠️  Some lower priority datasets failed, but you can proceed with training.")
    else:
        print("❌ Critical downloads failed. Please check errors above.")
        sys.exit(1)

    print("\n" + "="*80)
    print("🎯 NEXT STEPS:")
    print("="*80)
    print("1. Run validation: python scripts/validate_all_datasets.py")
    print("2. Check existing datasets: python scripts/check_existing_datasets.py")
    print("3. Start preprocessing: python scripts/02_standardize_format.py")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Download interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        traceback.print_exc()
        sys.exit(1)
