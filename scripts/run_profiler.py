#!/usr/bin/env python
"""TSSQ Stage 1: Profile sensitivity for a task."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.utils.data import DataLoader
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tssq.profiler import SensitivityProfiler


def get_medical_dataloader(tokenizer, num_samples=100):
    """Create dataloader for medical QA."""
    # Sample medical texts if dataset not available
    sample_texts = [
        "Diabetes mellitus is characterized by high blood sugar levels over a prolonged period.",
        "Symptoms of diabetes include frequent urination, increased thirst, and increased hunger.",
        "Type 1 diabetes results from the pancreas's failure to produce enough insulin.",
        "Type 2 diabetes begins with insulin resistance, a condition in which cells fail to respond to insulin.",
        "Cardiovascular disease is a major complication of diabetes.",
        "Hypertension is frequently co-morbid with diabetes mellitus.",
        "The A1C test measures average blood glucose over the past 2-3 months.",
        "Diabetic retinopathy affects blood vessels in the retina and can cause vision loss.",
        "Nephropathy is kidney damage caused by diabetes.",
        "Neuropathy in diabetes can cause numbness and pain, typically in hands and feet.",
    ] * (num_samples // 10 + 1)

    def tokenize(texts):
        return tokenizer(texts, return_tensors='pt', padding=True,
                        truncation=True, max_length=256)

    class SimpleDataset:
        def __init__(self, texts):
            self.texts = texts[:num_samples]
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, idx):
            enc = tokenize([self.texts[idx]])
            return {k: v.squeeze(0) for k, v in enc.items()}

    dataset = SimpleDataset(sample_texts)
    return DataLoader(dataset, batch_size=1, shuffle=True)


def main():
    parser = argparse.ArgumentParser(description='TSSQ Stage 1: Profile sensitivity')
    parser.add_argument('--model', type=str, required=True,
                       help='Model name or path (e.g., TinyLlama/TinyLlama-1.1B-Chat-v1.0)')
    parser.add_argument('--task', type=str, default='medical',
                       choices=['medical', 'legal', 'code', 'general'],
                       help='Task type to profile for')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSON path')
    parser.add_argument('--samples', type=int, default=50,
                       help='Number of samples for profiling')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device (cpu/cuda)')

    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if args.device == 'cuda' else torch.float32,
        device_map='auto' if args.device == 'cuda' else None,
        low_cpu_mem_usage=True
    )

    print(f"Creating dataloader for task: {args.task}")
    if args.task == 'medical':
        dataloader = get_medical_dataloader(tokenizer, args.samples)
    else:
        # Generic text dataloader
        texts = ["This is sample text for profiling."] * args.samples
        class GenericDataset:
            def __init__(self, texts):
                self.texts = texts
            def __len__(self):
                return len(self.texts)
            def __getitem__(self, idx):
                enc = tokenizer(self.texts[idx], return_tensors='pt',
                               truncation=True, max_length=128)
                return {k: v.squeeze(0) for k, v in enc.items()}
        dataloader = DataLoader(GenericDataset(texts), batch_size=1)

    print("Running sensitivity profiler...")
    profiler = SensitivityProfiler(model, tokenizer, device=args.device)
    profiler.run_full_profile(dataloader, args.output, num_samples=args.samples)

    print(f"\nDone! Profile saved to {args.output}")


if __name__ == '__main__':
    main()
