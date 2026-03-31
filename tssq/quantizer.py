"""Stage 3: Mixed-Precision Quantizer."""
import torch
import torch.nn as nn
from typing import Dict, Tuple
import json


class MixedPrecisionQuantizer:
    """Applies mixed-precision quantization based on allocation."""

    def __init__(self, model, allocation: Dict[int, int]):
        self.model = model
        self.allocation = allocation
        self.quantized_layers = {}

    def _quantize_tensor(self, tensor: torch.Tensor, bits: int) -> torch.Tensor:
        """Quantize tensor to specified bits."""
        w_min = tensor.min()
        w_max = tensor.max()

        quant_ranges = {2: (-2, 1), 3: (-4, 3), 4: (-8, 7),
                       6: (-32, 31), 8: (-128, 127)}

        if bits not in quant_ranges:
            return tensor

        qmin, qmax = quant_ranges[bits]
        scale = (w_max - w_min) / (qmax - qmin)
        scale = max(scale, 1e-8)

        weight_int = torch.round((tensor - w_min) / scale) + qmin
        weight_int = torch.clamp(weight_int, qmin, qmax)
        weight_q = (weight_int - qmin) * scale + w_min

        return weight_q

    def apply_quantization(self):
        """Apply mixed-precision quantization to model."""
        layer_idx = 0
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and 'lm_head' not in name:
                if layer_idx in self.allocation:
                    bits = self.allocation[layer_idx]
                    w_q = self._quantize_tensor(module.weight.data, bits)
                    module.weight.data = w_q

                    self.quantized_layers[name] = {
                        'bits': bits,
                        'shape': list(module.weight.shape)
                    }

                layer_idx += 1

        return self.model

    def get_quantization_config(self) -> Dict:
        return {
            'quantized_layers': self.quantized_layers,
            'num_layers': len(self.quantized_layers)
        }
