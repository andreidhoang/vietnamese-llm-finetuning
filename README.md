# Vietnamese LLM Fine-tuning: Qwen3-30B

A comprehensive fine-tuning pipeline for creating a state-of-the-art Vietnamese language model using LoRA and advanced post-training techniques.

## Overview

This project implements a multi-stage fine-tuning pipeline to create a top-tier Vietnamese language model based on Qwen3-30B. The goal is to achieve 70-72% accuracy on VMLU (Vietnamese Multitask Language Understanding) benchmark through systematic post-training optimization.

### Current Status: Stage 1 Complete ✓

- **Model**: Qwen3-30B with QLoRA fine-tuning
- **VMLU Score**: 64.65% (481/744 correct)
- **Training Data**: 327K high-quality Vietnamese instruction samples
- **Training Time**: 47 hours on NVIDIA A100 80GB

## Model Details

### Architecture
- **Base Model**: `unsloth/qwen3-30b-a3b` (Mixture-of-Experts)
- **Total Parameters**: 30B (3B active per token)
- **Fine-tuning Method**: QLoRA (4-bit quantized LoRA)
- **LoRA Configuration**:
  - Rank: 64
  - Alpha: 128
  - Target modules: All linear layers
- **Max Sequence Length**: 3072 tokens
- **Precision**: bfloat16 with 4-bit quantization

### Training Configuration
- **Epochs**: 1 (optimal for large instruction datasets)
- **Batch Size**: 36 per device
- **Learning Rate**: 0.00012 with cosine scheduler
- **Optimizer**: AdamW 8-bit
- **Total Steps**: 8,905
- **Training Loss**: 1.5 → 0.8

## Results

### VMLU Benchmark (Stage 1)
| Metric | Score |
|--------|-------|
| Overall Accuracy | 64.65% |
| Correct Answers | 481/744 |
| Evaluation Method | Logit-based scoring |

### Training Dataset Composition
| Source | Samples | Percentage | Quality |
|--------|---------|------------|---------|
| OpenOrca-Viet | 121,178 | 37.0% | ⭐⭐⭐⭐⭐ Multi-LLM |
| Vi-Alpaca (instructions) | 50,006 | 15.3% | ⭐⭐⭐⭐⭐ GPT-4 |
| Tiki Multiturn | 47,833 | 14.6% | ⭐⭐⭐⭐ E-commerce |
| 5CD Math | 40,000 | 12.2% | ⭐⭐⭐⭐⭐ Reasoning |
| Vi Self-Chat ShareGPT | 30,399 | 9.3% | ⭐⭐⭐⭐ Conversations |
| Vi-Alpaca (input-output) | 25,000 | 7.6% | ⭐⭐⭐⭐⭐ GPT-4 |
| 5CD Multiturn | 12,697 | 3.9% | ⭐⭐⭐⭐ Dialogues |
| **Total** | **327,113** | **100%** | High-quality mix |

## Installation

### Requirements
- Python 3.10+
- NVIDIA GPU with 80GB VRAM (A100/H100) for training
- 24GB+ VRAM for inference
- CUDA 12.1+

### Setup
```bash
# Clone the repository
git clone https://github.com/andreidhoang/vietnamese-llm-finetuning.git
cd vietnamese-llm-finetuning

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install Unsloth for optimized training (2-5x faster)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
```

## Usage

### Training

```bash
# Stage 1: LoRA Fine-tuning
cd fine-tuning
python train_qwen3_vn.py --config cfg/training_config_qwen3_30b_BALANCED_MAX.yaml

# Resume from checkpoint
python train_qwen3_vn.py --config cfg/training_config_qwen3_30b_BALANCED_MAX.yaml \
  --resume_from_checkpoint outputs/qwen3-30b-vietnamese-BALANCED-MAX/checkpoint-5000
```

### Evaluation

```bash
# Evaluate on VMLU benchmark
python fine-tuning/eval/evaluate_checkpoint.py \
  --checkpoint outputs/qwen3-30b-vietnamese-BALANCED-MAX/final \
  --benchmark vmlu

# Evaluate on multiple benchmarks
python fine-tuning/eval/evaluate_checkpoint.py \
  --checkpoint outputs/qwen3-30b-vietnamese-BALANCED-MAX/final \
  --benchmarks vmlu,villm,viquad
```

### Inference

```python
from unsloth import FastLanguageModel

# Load the fine-tuned model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="outputs/qwen3-30b-vietnamese-BALANCED-MAX/final",
    max_seq_length=3072,
    dtype=None,
    load_in_4bit=True,
)

# Run inference
FastLanguageModel.for_inference(model)

messages = [
    {"role": "user", "content": "Giải thích cách hoạt động của mô hình ngôn ngữ lớn?"}
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt"
).to("cuda")

outputs = model.generate(
    input_ids=inputs,
    max_new_tokens=512,
    temperature=0.7,
    top_p=0.9,
    do_sample=True
)

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

### Merge LoRA Adapters

```bash
# Merge LoRA weights into base model for faster inference
python fine-tuning/merge_lora.py \
  --base_model unsloth/qwen3-30b-a3b \
  --lora_path outputs/qwen3-30b-vietnamese-BALANCED-MAX/lora_adapters \
  --output outputs/qwen3-30b-vietnamese-merged
```
