# TSSQ: Task-Specific Sensitivity Quantization

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/tssq/blob/main/colab/TSSQ_Profiling.ipynb)

**Task-Specific Sensitivity Quantization (TSSQ)** - A practical framework for edge deployment of Large Language Models with optimal per-layer precision allocation.

## Overview

TSSQ automatically determines the best bit-width for each layer of an LLM based on the target task, achieving better accuracy than uniform quantization at lower memory usage.

### Key Results (Expected)

| Method | Model | Avg Bits | Accuracy | Memory |
|--------|-------|----------|----------|--------|
| FP16 | GPT-2 | 16.0 | 100% | 498 MB |
| GPTQ-4 | GPT-2 | 4.0 | ~85% | 124 MB |
| **TSSQ** | **GPT-2** | **3.3** | **~92%** | **103 MB** |

## Quick Start

### Option 1: Google Colab (Recommended - No Setup)

1. Click the badge above: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/tssq/blob/main/colab/TSSQ_Profiling.ipynb)
2. Runtime → Change runtime type → **CPU**
3. Runtime → Run all
4. Wait ~30 minutes for profiling to complete

### Option 2: Local Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/tssq.git
cd tssq

# Install dependencies
pip install -r requirements.txt

# Run TSSQ profiling
python scripts/run_profiler.py \
    --model gpt2 \
    --task wikitext \
    --output outputs/sensitivities/gpt2_wikitext.json \
    --samples 50

# Run bit allocation
python scripts/run_allocation.py \
    --profile outputs/sensitivities/gpt2_wikitext.json \
    --target-bits 3.3 \
    --output outputs/allocations/gpt2_3.3.json
```

## How TSSQ Works

### Stage 1: Sensitivity Profiler
Profiles each layer's sensitivity to quantization using real task data:
- Quantize layer *i* to bit-width *b*
- Measure loss increase on task samples
- Repeat for all layers and bit-widths

### Stage 2: Greedy Bit Allocator
Uses a $(1-1/e)$ approximation algorithm to allocate bits:
```
1. Start all layers at minimum bits (2-bit)
2. While budget remains:
   - Compute gain per bit for each possible upgrade
   - Upgrade layer with highest gain
3. Return final allocation
```

### Stage 3: Hardware-Aware Export
Export to deployment formats:
- **GGML/GGUF**: For llama.cpp (Raspberry Pi, Mac, PC)
- **ONNX**: For mobile deployment
- **TFLite**: For embedded devices

## Project Structure

```
tssq/
├── tssq/                      # Core library
│   ├── profiler.py           # Stage 1: Sensitivity profiling
│   ├── allocator.py          # Stage 2: Bit allocation
│   ├── quantizer.py          # Stage 3: Quantization
│   └── exporters.py          # Export formats
├── scripts/                   # CLI scripts
│   ├── run_profiler.py       # Run sensitivity profiling
│   ├── run_allocation.py     # Run bit allocation
│   └── export_model.py       # Export quantized model
├── colab/                     # Colab notebooks
│   └── TSSQ_Profiling.ipynb  # Ready-to-run notebook
├── configs/                   # Task configurations
├── outputs/                   # Results
│   ├── sensitivities/        # Profiling results
│   ├── allocations/          # Bit configurations
│   └── models/               # Quantized models
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## Supported Models

- GPT-2 (124M) ✓
- GPT-2 Medium (355M)
- TinyLlama (1.1B) - with reduced samples
- Llama-2 7B - requires 16GB+ RAM

## Supported Tasks

- WikiText-2 (language modeling)
- PubMedQA (medical QA)
- CaseHold (legal reasoning)
- HumanEval (code generation)

## Example Output

```
============================================================
TSSQ: GPT-2 + WikiText-2
============================================================

[1/4] Loading GPT-2...
Loaded: 124M parameters

[2/4] Loading WikiText-2...
Samples: 50

[3/4] Profiling...
Profiling layers: 100%|████████████████| 144/144 [12:34<00:00, 5.23s/it]

[4/4] Computing baseline...
FP32 baseline loss: 3.2456

Saved: tssq_gpt2_results.json

Top 5 Most Sensitive:
  Layer 12: 0.034521 | mlp.c_proj
  Layer 0:  0.028345 | wte
  Layer 72: 0.025678 | mlp.c_fc
  Layer 24: 0.021456 | attn.c_proj
  Layer 96: 0.019832 | attn.c_attn

GREEDY BIT ALLOCATION
============================================================

Target 3.0 -> Actual 2.95
  8-bit: 12 layers
  4-bit: 28 layers
  2-bit: 104 layers

Target 3.5 -> Actual 3.42
  8-bit: 18 layers
  4-bit: 42 layers
  2-bit: 84 layers

Target 4.0 -> Actual 3.89
  8-bit: 24 layers
  4-bit: 56 layers
  2-bit: 64 layers
```

## Citation

```bibtex
@thesis{tssq2026,
  title={Task-Specific Quantization for Edge Deployment},
  author={Your Name},
  year={2026},
  school={Your University}
}
```

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- GPTQ: Post-Training Quantization for Generative Pre-trained Transformers
- AWQ: Activation-aware Weight Quantization
- llama.cpp: Efficient LLM inference on consumer hardware
