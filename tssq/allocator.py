"""Stage 2: Greedy Bit Allocator."""
import json
from typing import Dict
import numpy as np


class GreedyBitAllocator:
    """Allocates bits to layers using greedy approximation."""

    BIT_LEVELS = [2, 3, 4, 6, 8]

    def __init__(self, sensitivity_profile: str):
        with open(sensitivity_profile, 'r') as f:
            self.profile = json.load(f)

        self.sensitivities = {int(k): v for k, v in self.profile['sensitivities'].items()}
        self.layer_names = self.profile['layer_names']
        self.num_layers = len(self.sensitivities)

    def _get_next_bit_level(self, current: int) -> int:
        """Get next higher bit level."""
        idx = self.BIT_LEVELS.index(current)
        if idx < len(self.BIT_LEVELS) - 1:
            return self.BIT_LEVELS[idx + 1]
        return current

    def _compute_marginal_gain(self, layer_idx: int,
                               current_bits: int,
                               next_bits: int) -> float:
        """Compute sensitivity reduction per additional bit."""
        s_current = self.sensitivities[layer_idx][current_bits]
        s_next = self.sensitivities[layer_idx][next_bits]

        sensitivity_reduction = s_current - s_next
        bit_cost = next_bits - current_bits

        if bit_cost <= 0:
            return 0.0

        return sensitivity_reduction / bit_cost

    def allocate(self, target_avg_bits: float,
                 layer_sizes: Dict[int, int] = None) -> Dict[int, int]:
        """Run greedy bit allocation."""
        if layer_sizes is None:
            layer_sizes = {idx: 1 for idx in range(self.num_layers)}

        total_params = sum(layer_sizes.values())
        total_budget = target_avg_bits * total_params

        # Start all at 2-bit
        allocation = {idx: 2 for idx in range(self.num_layers)}
        current_cost = sum(2 * layer_sizes[idx] for idx in range(self.num_layers))
        remaining_budget = total_budget - current_cost

        print(f"Target avg bits: {target_avg_bits}")
        print(f"Total budget: {total_budget:.0f} bit-params")
        print(f"Initial cost: {current_cost:.0f}")
        print(f"Remaining: {remaining_budget:.0f}")

        # Greedy allocation
        iteration = 0
        while remaining_budget > 0:
            best_gain = -1.0
            best_layer = None
            best_next_bits = None

            for layer_idx in range(self.num_layers):
                current_bits = allocation[layer_idx]
                next_bits = self._get_next_bit_level(current_bits)

                if next_bits == current_bits:
                    continue

                cost = (next_bits - current_bits) * layer_sizes[layer_idx]
                if cost > remaining_budget:
                    continue

                gain = self._compute_marginal_gain(layer_idx, current_bits, next_bits)

                if gain > best_gain:
                    best_gain = gain
                    best_layer = layer_idx
                    best_next_bits = next_bits

            if best_layer is None or best_gain <= 0:
                print("No more beneficial upgrades")
                break

            old_bits = allocation[best_layer]
            allocation[best_layer] = best_next_bits
            cost = (best_next_bits - old_bits) * layer_sizes[best_layer]
            remaining_budget -= cost
            iteration += 1

        # Stats
        final_cost = sum(allocation[l] * layer_sizes[l] for l in allocation)
        actual_avg = final_cost / total_params

        print(f"\nAllocation complete:")
        print(f"  Actual avg bits: {actual_avg:.2f}")
        print(f"  Layers at 8-bit: {sum(1 for b in allocation.values() if b == 8)}")
        print(f"  Layers at 6-bit: {sum(1 for b in allocation.values() if b == 6)}")
        print(f"  Layers at 4-bit: {sum(1 for b in allocation.values() if b == 4)}")
        print(f"  Layers at 3-bit: {sum(1 for b in allocation.values() if b == 3)}")
        print(f"  Layers at 2-bit: {sum(1 for b in allocation.values() if b == 2)}")

        return allocation

    def save_allocation(self, allocation: Dict[int, int], output_path: str):
        """Save allocation to JSON."""
        result = {
            'allocation': allocation,
            'layer_names': self.layer_names,
            'avg_bits': sum(allocation.values()) / len(allocation)
        }
        with open(output_path, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved to {output_path}")


def load_allocation(allocation_path: str) -> Dict[int, int]:
    """Load allocation from JSON."""
    with open(allocation_path, 'r') as f:
        data = json.load(f)
    return {int(k): v for k, v in data['allocation'].items()}
