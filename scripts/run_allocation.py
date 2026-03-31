#!/usr/bin/env python
"""TSSQ Stage 2: Run bit allocation."""
import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tssq.allocator import GreedyBitAllocator


def main():
    parser = argparse.ArgumentParser(description='TSSQ Stage 2: Bit allocation')
    parser.add_argument('--profile', type=str, required=True,
                       help='Path to sensitivity profile JSON')
    parser.add_argument('--target-bits', type=float, required=True,
                       help='Target average bit-width (e.g., 3.3)')
    parser.add_argument('--output', type=str, required=True,
                       help='Output JSON path')

    args = parser.parse_args()

    print(f"Loading profile: {args.profile}")
    allocator = GreedyBitAllocator(args.profile)

    print(f"\nRunning greedy allocation for target {args.target_bits} bits...")
    allocation = allocator.allocate(args.target_bits)

    allocator.save_allocation(allocation, args.output)
    print("Done!")


if __name__ == '__main__':
    main()
