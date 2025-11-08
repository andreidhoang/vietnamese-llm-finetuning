# Vietnamese LLM Fine-tuning

Fine-tuning Qwen3-30B for Vietnamese language using LoRA (Low-Rank Adaptation).

## Project Structure

- `fine-tuning/` - LoRA training scripts and configuration
- `vietnamese-eval-pipeline/` - Evaluation scripts for Vietnamese benchmarks
- `outputs/` - Model checkpoints and evaluation results (excluded from git)
- `training_data_phase1/` - Training and validation datasets (excluded from git)

## Results

### Training
- **Model:** Qwen3-30B with LoRA adapters
- **Training Loss:** 0.6079 (final)
- **Validation Loss:** 0.1273
- **Perplexity:** 1.136

### Evaluation
- **VMLU Accuracy:** 64.65%

## Quick Start

See [fine-tuning/README.md](fine-tuning/README.md) for training instructions.
See [vietnamese-eval-pipeline/README.md](vietnamese-eval-pipeline/README.md) for evaluation instructions.

## License

MIT License
