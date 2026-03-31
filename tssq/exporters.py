"""Export quantized models to deployment formats."""
import torch
import json
import os
from typing import Dict


class GGUFExporter:
    """Export to GGML/GGUF format for llama.cpp."""

    BIT_TO_GGML = {
        2: 'Q2_K',
        3: 'Q3_K_S',
        4: 'Q4_K_M',
        6: 'Q5_K_M',
        8: 'Q8_0'
    }

    def __init__(self, model, quantization_config: Dict = None):
        self.model = model
        self.config = quantization_config or {}

    def export_config(self, output_path: str, allocation: Dict[int, int]):
        """Export GGUF conversion config."""
        layer_types = {}
        layer_names = self.config.get('layer_names', {})

        for layer_idx, bits in allocation.items():
            key = layer_names.get(str(layer_idx), f'layer.{layer_idx}')
            layer_types[key] = self.BIT_TO_GGML.get(bits, 'Q4_K_M')

        meta = {
            'layer_types': layer_types,
            'allocation': allocation,
            'avg_bits': sum(allocation.values()) / len(allocation)
        }

        config_path = output_path.replace('.gguf', '_config.json')
        with open(config_path, 'w') as f:
            json.dump(meta, f, indent=2)

        print(f"GGUF config: {config_path}")
        print("\nTo convert, install llama.cpp and run:")
        print(f"  python llama.cpp/convert-hf-to-gguf.py --outfile {output_path} <model_path>")
        print("\nOr use mixed-precision conversion (see scripts/convert_mixed_gguf.py)")

        return config_path


class ONNXExporter:
    """Export to ONNX for mobile."""

    def __init__(self, model, quantization_config: Dict = None):
        self.model = model
        self.config = quantization_config or {}

    def export(self, output_path: str, sample_input: Dict):
        """Export to ONNX."""
        self.model.eval()

        dummy_ids = sample_input['input_ids'][:1]
        dummy_mask = sample_input['attention_mask'][:1]

        torch.onnx.export(
            self.model,
            (dummy_ids, dummy_mask),
            output_path,
            input_names=['input_ids', 'attention_mask'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch', 1: 'seq'},
                'attention_mask': {0: 'batch', 1: 'seq'},
                'logits': {0: 'batch', 1: 'seq'}
            },
            opset_version=14
        )

        print(f"ONNX model: {output_path}")

        # Dynamic quantize
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            q_path = output_path.replace('.onnx', '_quant.onnx')
            quantize_dynamic(output_path, q_path, weight_type=QuantType.QInt8)
            print(f"Quantized ONNX: {q_path}")
            return q_path
        except ImportError:
            print("Install onnxruntime to quantize")
            return output_path
