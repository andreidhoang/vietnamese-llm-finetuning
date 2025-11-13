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

## Multi-Stage Training Pipeline

This project implements a comprehensive 10-week post-training strategy:

### Stage 1: LoRA Fine-tuning ✓ (COMPLETED)
- **Status**: Done
- **Data**: 327K instruction samples
- **Result**: 64.65% VMLU
- **Duration**: 47 hours on A100 80GB

### Stage 2: Enhanced SFT with Curriculum Learning (Weeks 3-4)
- Generate 80K premium synthetic samples (GPT-4o + Claude-3.5)
- Curriculum design: Easy → Medium → Hard → Mixed
- Expected improvement: +2-3 VMLU points → 66-68%
- Budget: ~$1,800

### Stage 3: Preference Alignment - DPO/ORPO (Weeks 5-6)
- Generate 30K preference pairs
- Train with ORPO (Odds Ratio Preference Optimization)
- Focus: Safety, helpfulness, Vietnamese quality
- Expected improvement: +1-2 VMLU points → 67-69%
- Budget: ~$600

### Stage 4: Reinforcement Learning for Reasoning (Weeks 7-8)
- Build Process Reward Model (PRM)
- Train with GRPO (Group Relative Policy Optimization)
- DeepSeek-R1 inspired approach
- Expected improvement: +2-3 VMLU points → 69-71%
- Budget: ~$200

### Stage 5: Constitutional AI & Safety (Week 9)
- Implement Vietnamese-specific constitutional principles
- Red team testing and iterative refinement
- Target: >95% safety pass rate
- Expected: Maintain 69-71% while improving safety

### Stage 6: Test-Time Compute Scaling (Week 10)
- Adaptive compute routing
- Best-of-N sampling for hard problems
- Self-refinement for long-form content
- Expected improvement: +1-2 VMLU points → **70-72% final**

**Final Target**: 70-72% VMLU (Top 5-7 on Vietnamese LLM leaderboard)

## Project Structure

```
vietnamese-llm-finetuning/
├── fine-tuning/              # Training and evaluation code
│   ├── train_qwen3_vn.py    # Main training script
│   ├── merge_lora.py         # LoRA adapter merging
│   ├── cfg/                  # Training configurations
│   │   ├── training_config_qwen3_30b_BALANCED_MAX.yaml
│   │   ├── training_config_qwen3_30b_ULTRA_AGGRESSIVE.yaml
│   │   └── training_config_qwen3_30b_a3b_ULTRA_FAST.yaml
│   ├── eval/                 # Evaluation scripts
│   │   ├── evaluate_checkpoint.py
│   │   ├── eval_villm.py
│   │   └── eval_viquad.py
│   └── docs/                 # Technical documentation
├── docs/                     # Strategy and planning documents
│   ├── STRATEGY_AND_RESEARCH.md
│   ├── VIETNAMESE_LLM_COMPLETE_MASTER_PLAN.md
│   └── PHASE1_PREPARATION_COMPLETE.md
├── outputs/                  # Model checkpoints (not in git)
├── training_data_phase1/     # Preprocessed datasets (not in git)
├── vietnamese-eval-datasets/ # Evaluation benchmarks
└── vietnamese-eval-pipeline/ # Automated evaluation tools
```

## Evaluation Benchmarks

This project uses multiple Vietnamese NLP benchmarks:

### VMLU (Vietnamese Multitask Language Understanding)
- 744 multiple-choice questions across diverse subjects
- Industry standard for Vietnamese LLM evaluation
- Current leaderboard top models: 65-66%

### ViLLM-Eval
- Multiple Vietnamese NLP tasks
- Measures broad language understanding

### ViQuAD (Vietnamese Question Answering Dataset)
- Question answering benchmark
- Tests reading comprehension

### VnMTEB (Vietnamese Text Embeddings)
- Text embedding quality evaluation
- Semantic understanding metrics

## Optimizations

This project uses several cutting-edge optimizations:

- **Unsloth Framework**: 2-5x faster training than standard HuggingFace
- **Flash Attention 2**: Memory-efficient attention mechanism
- **QLoRA**: 4-bit quantization for efficient fine-tuning
- **Gradient Checkpointing**: Reduced memory usage
- **Mixed Precision**: bfloat16 for speed and stability
- **OOM-Safe Training**: No evaluation callbacks during training

## Model Weights

Due to file size limitations, model weights are not hosted on GitHub.

**Trained model weights will be available on HuggingFace Hub** (coming soon):
- Full merged model: `andreidhoang/qwen3-30b-vietnamese` (planned)
- LoRA adapters only: `andreidhoang/qwen3-30b-vietnamese-lora` (planned)

## Roadmap

- [x] Stage 1: LoRA Fine-tuning (64.65% VMLU)
- [ ] Stage 2: Enhanced SFT with Curriculum Learning
- [ ] Stage 3: Preference Alignment (DPO/ORPO)
- [ ] Stage 4: Reinforcement Learning for Reasoning
- [ ] Stage 5: Constitutional AI & Safety
- [ ] Stage 6: Test-Time Compute Scaling
- [ ] Publish to HuggingFace Hub
- [ ] Create demo web interface
- [ ] Research publication

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{hoang2025vietnamese-llm,
  author = {Andrei Hoang},
  title = {Vietnamese LLM Fine-tuning: A Multi-Stage Approach to SOTA Vietnamese Language Models},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/andreidhoang/vietnamese-llm-finetuning}
}
```

## Acknowledgments

- **Qwen Team** for the excellent Qwen3 base model
- **Unsloth AI** for the optimized training framework
- **Vietnamese NLP Community** for datasets and benchmarks
- **VMLU Benchmark** creators for the evaluation framework

## License

MIT License

## Contact

- GitHub: [@andreidhoang](https://github.com/andreidhoang)
- Repository: [vietnamese-llm-finetuning](https://github.com/andreidhoang/vietnamese-llm-finetuning)

---

**Status**: Stage 1 Complete | VMLU: 64.65% | Next: Enhanced SFT with Curriculum Learning
