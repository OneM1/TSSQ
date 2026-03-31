#!/usr/bin/env python
"""TSSQ Stage 3: Export quantized model."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tssq.allocator import load_allocation
from tssq.quantizer import MixedPrecisionQuantizer
from tssq.exporters import GGUFExporter, ONNXExporter


def main():
    parser = argparse.ArgumentParser(description='TSSQ Stage 3: Export model')
    parser.add_argument('--model', type=str, required=True,
                       help='Model name or path')
    parser.add_argument('--allocation', type=str, required=True,
                       help='Path to allocation JSON')
    parser.add_argument('--format', type=str, default='gguf',
                       choices=['gguf', 'onnx', 'pytorch'],
                       help='Export format')
    parser.add_argument('--output', type=str, required=True,
                       help='Output path')
    parser.add_argument('--device', type=str, default='cpu')

    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        device_map=None,
        low_cpu_mem_usage=True
    )

    print(f"Loading allocation: {args.allocation}")
    allocation = load_allocation(args.allocation)

    print("Applying mixed-precision quantization...")
    quantizer = MixedPrecisionQuantizer(model, allocation)
    model = quantizer.apply_quantization()
    config = quantizer.get_quantization_config()

    if args.format == 'pytorch':
        print(f"Saving PyTorch model to {args.output}")
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)

    elif args.format == 'gguf':
        exporter = GGUFExporter(model, config)
        exporter.export_config(args.output, allocation)

    elif args.format == 'onnx':
        sample = tokenizer("Test input", return_tensors='pt')
        exporter = ONNXExporter(model, config)
        exporter.export(args.output, sample)

    print("Done!")


if __name__ == '__main__':
    main()
