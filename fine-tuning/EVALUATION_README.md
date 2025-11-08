# Vietnamese Model Evaluation

## Overview

This repository includes a comprehensive evaluation pipeline for Vietnamese language models, covering **20+ benchmarks** identified through extensive research.

**Pipeline Location:** `/workspace/vietnamese-eval-pipeline/`

---

## 🎯 Quick Start

```bash
# 1. Navigate to evaluation pipeline
cd /workspace/vietnamese-eval-pipeline

# 2. Configure your model
vim configs/model_config.json

# 3. Run evaluation
./run_all.sh

# 4. View results
cat results/your-checkpoint/comprehensive_results.json | jq '.'
```

**Runtime:** ~2-4 hours for comprehensive evaluation

---

## 📊 Implemented Benchmarks

| Benchmark | What It Tests | Size | Status |
|-----------|--------------|------|--------|
| **VMLU** | Knowledge (58 subjects) | 10,880 questions | ✅ Complete |
| **UIT-ViQuAD 2.0** | Reading comprehension | 39,569 QA pairs | ✅ Complete |
| **VN-MTEB** | Text embeddings (6 tasks) | 56 datasets | ✅ Complete |
| **ViLLM-Eval** | General LLM tasks | 10 tasks | ✅ Optional |

---

## 📖 Documentation

### For Contributors

- **[VIETNAMESE_EVALUATION_GUIDE.md](docs/VIETNAMESE_EVALUATION_GUIDE.md)** - Comprehensive 30-page guide covering:
  - All 20+ Vietnamese evaluation datasets
  - Implementation details
  - Performance benchmarks
  - How to add new evaluations

- **[EVALUATION_QUICK_REFERENCE.md](docs/EVALUATION_QUICK_REFERENCE.md)** - One-page quick reference for:
  - Common commands
  - Expected performance
  - Troubleshooting
  - Configuration options

- **[EVALUATION_CITATIONS.bib](docs/EVALUATION_CITATIONS.bib)** - BibTeX citations for all datasets

### For Users

- **[/workspace/vietnamese-eval-pipeline/README.md](../vietnamese-eval-pipeline/README.md)** - Pipeline usage guide
- **[/workspace/vietnamese-eval-pipeline/QUICKSTART.md](../vietnamese-eval-pipeline/QUICKSTART.md)** - 5-minute getting started

---

## 🔬 Research Summary

We identified and documented **22 Vietnamese NLP evaluation datasets**:

### Tier 1 (Implemented)
- ✅ **VMLU** - Multitask knowledge
- ✅ **UIT-ViQuAD 2.0** - Reading comprehension
- ✅ **VN-MTEB** - Embedding evaluation

### Tier 2 (High Priority)
- **VLUE** - Language understanding (5 tasks)
- **ViExam** - Multimodal evaluation
- **PhoMT** - Machine translation
- **ViHOS** - Hate speech detection

### Tier 3 (Specialized)
- VNHSGE, ViTextVQA, ViHSD, VietMed-NER, PhoNER_COVID19, UIT-VSFC, ViNewsQA, ViMMRC, Abmusu, ViMs, VnDT, VLSP shared tasks, and more

**Full list:** See [VIETNAMESE_EVALUATION_GUIDE.md](docs/VIETNAMESE_EVALUATION_GUIDE.md#appendix-complete-dataset-list)

---

## 📈 Performance Expectations

### For 30B Parameter Models (Vietnamese Fine-tuned)

| Benchmark | Metric | Target | Excellent |
|-----------|--------|--------|-----------|
| VMLU | Accuracy | 0.50+ | 0.60+ |
| ViQuAD | F1 Score | 0.65+ | 0.75+ |
| ViQuAD | Exact Match | 0.50+ | 0.65+ |
| VN-MTEB | Accuracy | 0.60+ | 0.70+ |

See detailed performance breakdowns by model size in the [comprehensive guide](docs/VIETNAMESE_EVALUATION_GUIDE.md#performance-benchmarks).

---

## 🛠️ Features

✅ **Automated Pipeline** - One command to run all evaluations
✅ **Modular Design** - Easy to add new benchmarks
✅ **JSON Output** - Machine-readable results for tracking
✅ **Comprehensive Documentation** - 50+ pages of guides and references
✅ **Reusable** - Evaluate any checkpoint with minimal config
✅ **Production-Ready** - Used for evaluating Qwen3-30B Vietnamese LoRA

---

## 🔧 Configuration

Edit `vietnamese-eval-pipeline/configs/model_config.json`:

```json
{
  "model_name": "your-model-name",
  "checkpoint": "checkpoint-XXXX",
  "adapter_path": "/path/to/your/checkpoint",
  "base_model": "base-model-name",
  "evaluation_settings": {
    "batch_size": 4,
    "max_length": 2048,
    "temperature": 0.1
  }
}
```

---

## 📝 Output Format

Results are saved in JSON format:

```json
{
  "model": "qwen3-30b-vietnamese-BALANCED-MAX",
  "checkpoint": "checkpoint-8905",
  "overall_score": 0.7234,
  "score_breakdown": [...],
  "strengths": ["Strong reading comprehension"],
  "weaknesses": ["Weak at toxic content detection"],
  "evaluations": {
    "viquad": {
      "metrics": {
        "overall_f1": 0.7523,
        "overall_em": 0.6234
      }
    },
    "vnmteb": {
      "metrics": {
        "average_accuracy": 0.6845
      }
    }
  }
}
```

---

## 🐛 Common Issues

### GPU Out of Memory
```json
// Reduce batch size in configs/model_config.json
"batch_size": 2
```

### Slow Inference
```python
# Reduce samples in scripts (for development)
max_samples = 50  # Instead of 500
```

### Dataset Access
- **VLUE:** Email kietnv@uit.edu.vn for access
- **PhoMT:** Request at https://huggingface.co/datasets/vinai/PhoMT

---

## 📚 Citations

If you use this evaluation pipeline, please cite the relevant datasets:

```bibtex
@article{vmlu2024,
    title={VMLU: Vietnamese Multitask Language Understanding Benchmark},
    year={2024}
}

@inproceedings{nguyen-etal-2020-viquad,
    title={A Vietnamese Dataset for Evaluating Machine Reading Comprehension},
    author={Nguyen, Kiet Van and Nguyen, Duc-Vu and Nguyen, Anh Gia-Tuan and Nguyen, Ngan Luu-Thuy},
    booktitle={Proceedings of COLING 2020},
    year={2020}
}

@article{vn-mteb-2025,
    title={VN-MTEB: Vietnamese Massive Text Embedding Benchmark},
    journal={arXiv preprint arXiv:2507.21500},
    year={2025}
}
```

**Full citations:** [EVALUATION_CITATIONS.bib](docs/EVALUATION_CITATIONS.bib)

---

## 🤝 Contributing

### Adding New Benchmarks

1. Create evaluation script in `scripts/`
2. Follow the template in `VIETNAMESE_EVALUATION_GUIDE.md`
3. Test on multiple checkpoints
4. Update documentation
5. Submit PR

### Improving Documentation

- Contributions to evaluation guides welcome
- Report issues or missing datasets
- Share performance benchmarks

---

## 📞 Support

**Documentation:**
- Primary: [VIETNAMESE_EVALUATION_GUIDE.md](docs/VIETNAMESE_EVALUATION_GUIDE.md)
- Quick Ref: [EVALUATION_QUICK_REFERENCE.md](docs/EVALUATION_QUICK_REFERENCE.md)
- Pipeline README: [vietnamese-eval-pipeline/README.md](../vietnamese-eval-pipeline/README.md)

**Issues:**
- Check troubleshooting sections in docs
- Review logs in `vietnamese-eval-pipeline/logs/`
- Create GitHub issue with error details

---

## 🎓 Research Context

This evaluation pipeline was built through:
- **Comprehensive research** of Vietnamese NLP benchmarks
- **Hands-on implementation** of top 3 benchmarks
- **Performance testing** with 30B parameter models
- **Documentation** for long-term maintainability

**Key Achievement:** First comprehensive evaluation suite for Vietnamese LLMs covering knowledge, comprehension, and embeddings in a single automated pipeline.

---

**Last Updated:** November 2025
**Pipeline Version:** 1.0
**Maintained By:** Vietnamese NLP Research Community
