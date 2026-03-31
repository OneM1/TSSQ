"""Stage 1: Sensitivity Profiler - Fisher-based layer sensitivity."""
import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import json
from tqdm import tqdm
import numpy as np


class SensitivityProfiler:
    """Profiles layer-wise sensitivity to quantization for a specific task."""

    BIT_WIDTHS = [2, 3, 4, 6, 8]

    def __init__(self, model, tokenizer, device='cpu'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(device)
        self.model.eval()
        self.layers = self._get_quantizable_layers()
        print(f"Found {len(self.layers)} quantizable layers")

    def _get_quantizable_layers(self) -> Dict[int, Tuple[str, nn.Module]]:
        """Extract linear layers that can be quantized."""
        layers = {}
        idx = 0
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and 'lm_head' not in name:
                layers[idx] = (name, module)
                idx += 1
        return layers

    def _simulate_quantization(self, layer: nn.Linear, bits: int) -> torch.Tensor:
        """Simulate quantization without actually quantizing."""
        weight = layer.weight.data
        w_min = weight.min()
        w_max = weight.max()

        quant_ranges = {2: (-2, 1), 3: (-4, 3), 4: (-8, 7),
                       6: (-32, 31), 8: (-128, 127)}

        if bits not in quant_ranges:
            return weight

        qmin, qmax = quant_ranges[bits]
        scale = (w_max - w_min) / (qmax - qmin)
        scale = max(scale, 1e-8)

        weight_int = torch.round((weight - w_min) / scale) + qmin
        weight_int = torch.clamp(weight_int, qmin, qmax)
        weight_q = (weight_int - qmin) * scale + w_min

        return weight_q

    def profile_layer_sensitivity(self, layer_idx: int, bits: int,
                                   dataloader, num_samples=20) -> float:
        """Measure sensitivity of a specific layer to quantization."""
        name, layer = self.layers[layer_idx]
        original_weight = layer.weight.data.clone()

        # Simulate quantization
        quantized_weight = self._simulate_quantization(layer, bits)
        layer.weight.data = quantized_weight

        # Compute loss with quantized layer
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                if num_batches >= num_samples:
                    break

                inputs = {k: v.to(self.device) for k, v in batch.items()
                         if k in ['input_ids', 'attention_mask', 'labels']}
                if 'labels' not in inputs:
                    inputs['labels'] = inputs['input_ids']

                outputs = self.model(**inputs)
                total_loss += outputs.loss.item()
                num_batches += 1

        # Restore original weight
        layer.weight.data = original_weight

        return total_loss / max(num_batches, 1)

    def run_full_profile(self, dataloader, output_path: str,
                         num_samples=100):
        """Run complete sensitivity profiling."""
        print("Computing baseline loss (FP16)...")
        baseline_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                if num_batches >= num_samples:
                    break
                inputs = {k: v.to(self.device) for k, v in batch.items()
                         if k in ['input_ids', 'attention_mask', 'labels']}
                if 'labels' not in inputs:
                    inputs['labels'] = inputs['input_ids']

                outputs = self.model(**inputs)
                baseline_loss += outputs.loss.item()
                num_batches += 1

        baseline_loss /= max(num_batches, 1)
        print(f"Baseline loss: {baseline_loss:.4f}")

        print("\nProfiling per-layer sensitivity...")
        sensitivities = {}

        for layer_idx in tqdm(self.layers.keys(), desc="Layers"):
            sensitivities[layer_idx] = {}

            for bits in self.BIT_WIDTHS:
                loss = self.profile_layer_sensitivity(
                    layer_idx, bits, dataloader, num_samples=20
                )
                # Relative sensitivity = loss increase from baseline
                sensitivities[layer_idx][bits] = max(0, loss - baseline_loss)

        # Save results
        result = {
            'baseline_loss': baseline_loss,
            'sensitivities': sensitivities,
            'layer_names': {idx: name for idx, (name, _) in self.layers.items()}
        }

        with open(output_path, 'w') as f:
            json.dump(result, f, indent=2)

        print(f"\nProfile saved to {output_path}")

        # Print summary
        print("\nSensitivity Summary (top 5 most sensitive layers at 2-bit):")
        layer_2bit_sens = [(idx, sensitivities[idx][2])
                          for idx in sensitivities]
        layer_2bit_sens.sort(key=lambda x: x[1], reverse=True)
        for idx, sens in layer_2bit_sens[:5]:
            name = result['layer_names'][str(idx)]
            print(f"  Layer {idx}: {sens:.4f} - {name}")

        return result
