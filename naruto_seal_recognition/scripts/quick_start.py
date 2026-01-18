"""
Quick Start Script

Quickly test the Naruto hand seal system with synthetic data.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import subprocess
import argparse
from pathlib import Path


def run_command(cmd: str, description: str):
    """Run a shell command and print status."""
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {cmd}\n")

    result = subprocess.run(cmd, shell=True)

    if result.returncode != 0:
        print(f"\n❌ Error: {description} failed!")
        return False

    print(f"\n✓ {description} completed successfully!")
    return True


def quick_start(args):
    """Run quick start workflow."""

    print("\n" + "="*60)
    print("NARUTO HAND SEAL SYSTEM - QUICK START")
    print("="*60)

    # Step 1: Generate synthetic data
    if args.generate_data:
        print("\n[Step 1/4] Generating synthetic data...")

        cmd = f"python scripts/generate_synthetic_data.py --output {args.data_dir}/extracted_poses --num_samples {args.num_samples}"

        if not run_command(cmd, "Data generation"):
            return
    else:
        print("\n[Step 1/4] Skipping data generation (using existing data)")

    # Step 2: Train model (optional)
    if args.train:
        print("\n[Step 2/4] Training model...")

        cmd = f"python scripts/train.py --config {args.config}"

        if not run_command(cmd, "Model training"):
            return
    else:
        print("\n[Step 2/4] Skipping training (using existing checkpoint)")

    # Step 3: Generate samples
    if args.generate:
        print("\n[Step 3/4] Generating hand seal poses...")

        cmd = f"python scripts/inference.py --checkpoint {args.checkpoint} --config {args.config} --seal 子 --visualize --output {args.output_dir}"

        if not run_command(cmd, "Pose generation"):
            return
    else:
        print("\n[Step 3/4] Skipping pose generation")

    # Step 4: Run integrated system
    if args.demo:
        print("\n[Step 4/4] Running integrated demo...")

        cmd = f"python scripts/integrated_system.py --checkpoint {args.checkpoint} --config {args.config} --simulation --seal 子"

        if not run_command(cmd, "Integrated demo"):
            return
    else:
        print("\n[Step 4/4] Skipping integrated demo")

    # Success
    print("\n" + "="*60)
    print("✓ QUICK START COMPLETED SUCCESSFULLY!")
    print("="*60)

    print("\nNext steps:")
    print("1. Check generated visualizations in:", args.output_dir)
    print("2. Train on real data: python scripts/train.py --config config/train_config.yaml")
    print("3. Run interactive mode: python scripts/integrated_system.py --interactive")
    print("4. Evaluate model: python scripts/evaluate.py --checkpoint <path> --config <path>")


def main():
    parser = argparse.ArgumentParser(description='Quick start for Naruto hand seal system')

    # Data
    parser.add_argument('--data_dir', type=str, default='../data/naruto_hand_seals',
                       help='Data directory')
    parser.add_argument('--num_samples', type=int, default=50,
                       help='Number of synthetic samples per seal')
    parser.add_argument('--generate_data', action='store_true',
                       help='Generate synthetic data')

    # Training
    parser.add_argument('--train', action='store_true',
                       help='Train model')
    parser.add_argument('--config', type=str, default='config/train_config.yaml',
                       help='Config file')

    # Inference
    parser.add_argument('--generate', action='store_true',
                       help='Generate sample poses')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                       help='Model checkpoint')
    parser.add_argument('--output_dir', type=str, default='output',
                       help='Output directory')

    # Demo
    parser.add_argument('--demo', action='store_true',
                       help='Run integrated demo')

    # All steps
    parser.add_argument('--all', action='store_true',
                       help='Run all steps')

    args = parser.parse_args()

    # If --all, enable all steps
    if args.all:
        args.generate_data = True
        args.train = True
        args.generate = True
        args.demo = True

    # Run quick start
    quick_start(args)


if __name__ == '__main__':
    main()
