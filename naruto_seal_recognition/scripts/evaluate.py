"""
Evaluation Script for Naruto Hand Seal Generator

Evaluate model performance on test set.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import argparse
import yaml
from pathlib import Path
from tqdm import tqdm
import json

from models.diffusion_model import NarutoHandSealGenerator
from models.text_encoder import create_text_encoder, SEAL_NAMES_ZH
from utils.dataset import create_dataloader


class Evaluator:
    """Evaluate hand seal generation model."""

    def __init__(self, checkpoint_path: str, config_path: str, device: str = 'cuda'):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint
            config_path: Path to config file
            device: Device to run on
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Load config
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        # Load model
        self.model = self._load_model(checkpoint_path)

        print(f"Model loaded from {checkpoint_path}")
        print(f"Device: {self.device}")

    def _load_model(self, checkpoint_path: str) -> NarutoHandSealGenerator:
        """Load trained model."""
        config = self.config['model']

        # Create text encoder
        text_encoder = create_text_encoder(
            encoder_type=config['text_encoder_type']
        )

        # Create generator
        model = NarutoHandSealGenerator(
            text_encoder_type=config['text_encoder_type'],
            pose_dim=config['pose_dim'],
            condition_dim=config['condition_dim'],
            timesteps=config['timesteps']
        )

        # Set text encoder
        model.set_text_encoder(text_encoder)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])

        # Move to device and set to eval mode
        model = model.to(self.device)
        model.eval()

        return model

    def compute_mpjpe(self, pred: np.ndarray, target: np.ndarray) -> float:
        """
        Compute Mean Per Joint Position Error.

        Args:
            pred: (21, 3) predicted landmarks
            target: (21, 3) target landmarks

        Returns:
            mpjpe: Mean error in mm
        """
        errors = np.linalg.norm(pred - target, axis=1)
        return errors.mean()

    def compute_pa_mpjpe(self, pred: np.ndarray, target: np.ndarray) -> float:
        """
        Compute Procrustes Aligned MPJPE.

        Args:
            pred: (21, 3) predicted landmarks
            target: (21, 3) target landmarks

        Returns:
            pa_mpjpe: Aligned error in mm
        """
        from scipy.spatial import procrustes

        # Procrustes alignment
        _, aligned_pred, _ = procrustes(target, pred)

        # Compute error
        errors = np.linalg.norm(aligned_pred - target, axis=1)
        return errors.mean()

    def compute_joint_angle_error(self, pred: np.ndarray, target: np.ndarray) -> float:
        """
        Compute joint angle error.

        Args:
            pred: (21, 3) predicted landmarks
            target: (21, 3) target landmarks

        Returns:
            angle_error: Mean angle error in degrees
        """
        # Import joint angle calculator
        sys.path.append(os.path.join(os.path.dirname(__file__), '../../hand_pose_mapping'))
        from modules.joint_angle_calculator import JointAngleCalculator

        calc = JointAngleCalculator()

        # Compute joint angles
        pred_angles = calc.compute_joint_angles(pred)
        target_angles = calc.compute_joint_angles(target)

        # Compute error
        angle_errors = np.abs(pred_angles - target_angles)
        return angle_errors.mean()

    def evaluate_on_dataset(
        self,
        data_dir: str,
        num_inference_steps: int = 50,
        num_samples: int = None
    ) -> dict:
        """
        Evaluate on test dataset.

        Args:
            data_dir: Data directory
            num_inference_steps: Number of inference steps
            num_samples: Number of samples to evaluate (None = all)

        Returns:
            metrics: Dictionary of evaluation metrics
        """
        print("Evaluating on test dataset...")

        # Create test dataloader
        test_loader = create_dataloader(
            data_dir=data_dir,
            batch_size=1,
            split='test',
            num_workers=0,
            augment=False
        )

        if len(test_loader) == 0:
            print("Warning: No test data found!")
            return {}

        # Metrics
        mpjpe_list = []
        pa_mpjpe_list = []
        angle_error_list = []
        per_seal_metrics = {seal: [] for seal in SEAL_NAMES_ZH}

        # Evaluate
        num_evaluated = 0
        for seal_names, target_poses in tqdm(test_loader, desc="Evaluating"):
            if num_samples and num_evaluated >= num_samples:
                break

            seal_name = seal_names[0]
            target_pose = target_poses[0].numpy().reshape(21, 3)

            # Generate pose
            pred_pose = self.model.generate(
                seal_name,
                num_inference_steps=num_inference_steps,
                device=self.device
            )

            # Compute metrics
            mpjpe = self.compute_mpjpe(pred_pose, target_pose)
            pa_mpjpe = self.compute_pa_mpjpe(pred_pose, target_pose)
            angle_error = self.compute_joint_angle_error(pred_pose, target_pose)

            mpjpe_list.append(mpjpe)
            pa_mpjpe_list.append(pa_mpjpe)
            angle_error_list.append(angle_error)

            # Per-seal metrics
            if seal_name in per_seal_metrics:
                per_seal_metrics[seal_name].append({
                    'mpjpe': mpjpe,
                    'pa_mpjpe': pa_mpjpe,
                    'angle_error': angle_error
                })

            num_evaluated += 1

        # Aggregate metrics
        metrics = {
            'mpjpe': {
                'mean': np.mean(mpjpe_list),
                'std': np.std(mpjpe_list),
                'median': np.median(mpjpe_list)
            },
            'pa_mpjpe': {
                'mean': np.mean(pa_mpjpe_list),
                'std': np.std(pa_mpjpe_list),
                'median': np.median(pa_mpjpe_list)
            },
            'angle_error': {
                'mean': np.mean(angle_error_list),
                'std': np.std(angle_error_list),
                'median': np.median(angle_error_list)
            },
            'num_samples': num_evaluated
        }

        # Per-seal metrics
        per_seal_summary = {}
        for seal_name, seal_metrics in per_seal_metrics.items():
            if len(seal_metrics) > 0:
                per_seal_summary[seal_name] = {
                    'mpjpe': np.mean([m['mpjpe'] for m in seal_metrics]),
                    'pa_mpjpe': np.mean([m['pa_mpjpe'] for m in seal_metrics]),
                    'angle_error': np.mean([m['angle_error'] for m in seal_metrics]),
                    'num_samples': len(seal_metrics)
                }

        metrics['per_seal'] = per_seal_summary

        return metrics

    def evaluate_generation_quality(
        self,
        num_samples: int = 100,
        num_inference_steps: int = 50
    ) -> dict:
        """
        Evaluate generation quality (diversity, consistency).

        Args:
            num_samples: Number of samples to generate per seal
            num_inference_steps: Number of inference steps

        Returns:
            metrics: Quality metrics
        """
        print("Evaluating generation quality...")

        diversity_scores = []
        consistency_scores = []

        for seal_name in tqdm(SEAL_NAMES_ZH, desc="Seals"):
            # Generate multiple samples
            samples = []
            for _ in range(num_samples):
                pose = self.model.generate(
                    seal_name,
                    num_inference_steps=num_inference_steps,
                    device=self.device
                )
                samples.append(pose)

            samples = np.array(samples)  # (num_samples, 21, 3)

            # Compute diversity (variance across samples)
            diversity = np.mean(np.std(samples, axis=0))
            diversity_scores.append(diversity)

            # Compute consistency (mean pairwise distance)
            pairwise_distances = []
            for i in range(len(samples)):
                for j in range(i + 1, len(samples)):
                    dist = self.compute_mpjpe(samples[i], samples[j])
                    pairwise_distances.append(dist)

            consistency = np.mean(pairwise_distances)
            consistency_scores.append(consistency)

        metrics = {
            'diversity': {
                'mean': np.mean(diversity_scores),
                'std': np.std(diversity_scores)
            },
            'consistency': {
                'mean': np.mean(consistency_scores),
                'std': np.std(consistency_scores)
            }
        }

        return metrics

    def print_metrics(self, metrics: dict):
        """Print evaluation metrics."""
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)

        if 'mpjpe' in metrics:
            print(f"\nMPJPE:")
            print(f"  Mean:   {metrics['mpjpe']['mean']:.2f} mm")
            print(f"  Std:    {metrics['mpjpe']['std']:.2f} mm")
            print(f"  Median: {metrics['mpjpe']['median']:.2f} mm")

        if 'pa_mpjpe' in metrics:
            print(f"\nPA-MPJPE:")
            print(f"  Mean:   {metrics['pa_mpjpe']['mean']:.2f} mm")
            print(f"  Std:    {metrics['pa_mpjpe']['std']:.2f} mm")
            print(f"  Median: {metrics['pa_mpjpe']['median']:.2f} mm")

        if 'angle_error' in metrics:
            print(f"\nJoint Angle Error:")
            print(f"  Mean:   {metrics['angle_error']['mean']:.2f}°")
            print(f"  Std:    {metrics['angle_error']['std']:.2f}°")
            print(f"  Median: {metrics['angle_error']['median']:.2f}°")

        if 'diversity' in metrics:
            print(f"\nGeneration Diversity:")
            print(f"  Mean: {metrics['diversity']['mean']:.2f} mm")

        if 'consistency' in metrics:
            print(f"\nGeneration Consistency:")
            print(f"  Mean: {metrics['consistency']['mean']:.2f} mm")

        if 'per_seal' in metrics:
            print(f"\nPer-Seal Metrics:")
            for seal_name, seal_metrics in metrics['per_seal'].items():
                print(f"\n  {seal_name}:")
                print(f"    MPJPE:       {seal_metrics['mpjpe']:.2f} mm")
                print(f"    PA-MPJPE:    {seal_metrics['pa_mpjpe']:.2f} mm")
                print(f"    Angle Error: {seal_metrics['angle_error']:.2f}°")
                print(f"    Samples:     {seal_metrics['num_samples']}")

        print("\n" + "="*60)


def main():
    parser = argparse.ArgumentParser(description='Evaluate hand seal generator')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--data_dir', type=str,
                       default='../data/naruto_hand_seals',
                       help='Data directory')
    parser.add_argument('--steps', type=int, default=50,
                       help='Number of inference steps')
    parser.add_argument('--num_samples', type=int, default=None,
                       help='Number of samples to evaluate (None = all)')
    parser.add_argument('--eval_quality', action='store_true',
                       help='Evaluate generation quality')
    parser.add_argument('--quality_samples', type=int, default=100,
                       help='Number of samples for quality evaluation')
    parser.add_argument('--output', type=str, default='evaluation_results.json',
                       help='Output file for results')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to run on')

    args = parser.parse_args()

    # Create evaluator
    evaluator = Evaluator(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=args.device
    )

    # Evaluate on dataset
    metrics = evaluator.evaluate_on_dataset(
        data_dir=args.data_dir,
        num_inference_steps=args.steps,
        num_samples=args.num_samples
    )

    # Evaluate generation quality
    if args.eval_quality:
        quality_metrics = evaluator.evaluate_generation_quality(
            num_samples=args.quality_samples,
            num_inference_steps=args.steps
        )
        metrics.update(quality_metrics)

    # Print results
    evaluator.print_metrics(metrics)

    # Save results
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
