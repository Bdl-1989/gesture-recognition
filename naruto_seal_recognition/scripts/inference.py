"""
Inference Script for Naruto Hand Seal Generator

Generate hand poses from seal names using trained model.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import argparse
import yaml
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from models.diffusion_model import NarutoHandSealGenerator
from models.text_encoder import create_text_encoder, SEAL_NAMES_ZH, get_seal_sequence


class SealGenerator:
    """Generate hand poses from seal names."""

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

        # Create model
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

    def generate(
        self,
        seal_name: str,
        num_inference_steps: int = 50,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate hand pose for a seal.

        Args:
            seal_name: Name of the seal (e.g., "子")
            num_inference_steps: Number of denoising steps
            seed: Random seed for reproducibility

        Returns:
            landmarks_3d: (21, 3) hand pose in mm
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        print(f"Generating pose for seal: {seal_name}")

        landmarks_3d = self.model.generate(
            seal_name,
            num_inference_steps=num_inference_steps,
            device=self.device
        )

        return landmarks_3d

    def generate_sequence(
        self,
        seal_sequence: list,
        num_inference_steps: int = 50,
        seed: Optional[int] = None
    ) -> list:
        """
        Generate sequence of hand poses.

        Args:
            seal_sequence: List of seal names
            num_inference_steps: Number of denoising steps per seal
            seed: Random seed

        Returns:
            poses: List of (21, 3) hand poses
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        print(f"Generating sequence: {' → '.join(seal_sequence)}")

        poses = self.model.generate_sequence(
            seal_sequence,
            num_inference_steps=num_inference_steps,
            device=self.device
        )

        return poses

    def visualize_pose(
        self,
        landmarks_3d: np.ndarray,
        title: str = "Hand Pose",
        save_path: Optional[str] = None
    ):
        """
        Visualize 3D hand pose.

        Args:
            landmarks_3d: (21, 3) hand pose
            title: Plot title
            save_path: Path to save figure
        """
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Plot landmarks
        ax.scatter(
            landmarks_3d[:, 0],
            landmarks_3d[:, 1],
            landmarks_3d[:, 2],
            c='red',
            s=50
        )

        # Plot connections
        connections = [
            # Thumb
            (0, 1), (1, 2), (2, 3), (3, 4),
            # Index
            (0, 5), (5, 6), (6, 7), (7, 8),
            # Middle
            (0, 9), (9, 10), (10, 11), (11, 12),
            # Ring
            (0, 13), (13, 14), (14, 15), (15, 16),
            # Pinky
            (0, 17), (17, 18), (18, 19), (19, 20)
        ]

        for start, end in connections:
            ax.plot(
                [landmarks_3d[start, 0], landmarks_3d[end, 0]],
                [landmarks_3d[start, 1], landmarks_3d[end, 1]],
                [landmarks_3d[start, 2], landmarks_3d[end, 2]],
                'b-'
            )

        # Set labels
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title(title)

        # Set equal aspect ratio
        max_range = np.array([
            landmarks_3d[:, 0].max() - landmarks_3d[:, 0].min(),
            landmarks_3d[:, 1].max() - landmarks_3d[:, 1].min(),
            landmarks_3d[:, 2].max() - landmarks_3d[:, 2].min()
        ]).max() / 2.0

        mid_x = (landmarks_3d[:, 0].max() + landmarks_3d[:, 0].min()) * 0.5
        mid_y = (landmarks_3d[:, 1].max() + landmarks_3d[:, 1].min()) * 0.5
        mid_z = (landmarks_3d[:, 2].max() + landmarks_3d[:, 2].min()) * 0.5

        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")

        plt.show()

    def visualize_sequence(
        self,
        poses: list,
        seal_names: list,
        save_dir: Optional[str] = None
    ):
        """
        Visualize sequence of poses.

        Args:
            poses: List of (21, 3) hand poses
            seal_names: List of seal names
            save_dir: Directory to save figures
        """
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        for i, (pose, seal_name) in enumerate(zip(poses, seal_names)):
            save_path = None
            if save_dir:
                save_path = os.path.join(save_dir, f"seal_{i}_{seal_name}.png")

            self.visualize_pose(
                pose,
                title=f"Seal {i+1}: {seal_name}",
                save_path=save_path
            )


def main():
    parser = argparse.ArgumentParser(description='Generate hand poses from seal names')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--seal', type=str, default=None,
                       help='Seal name to generate (e.g., "子")')
    parser.add_argument('--jutsu', type=str, default=None,
                       help='Jutsu name to generate sequence (e.g., "影分身之术")')
    parser.add_argument('--sequence', type=str, nargs='+', default=None,
                       help='Custom seal sequence (e.g., "子" "丑" "寅")')
    parser.add_argument('--steps', type=int, default=50,
                       help='Number of inference steps')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed')
    parser.add_argument('--output', type=str, default='output',
                       help='Output directory for visualizations')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize generated poses')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to run on')

    args = parser.parse_args()

    # Create generator
    generator = SealGenerator(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        device=args.device
    )

    # Generate
    if args.seal:
        # Single seal
        pose = generator.generate(
            args.seal,
            num_inference_steps=args.steps,
            seed=args.seed
        )

        print(f"Generated pose shape: {pose.shape}")
        print(f"Wrist position: {pose[0]}")

        if args.visualize:
            generator.visualize_pose(
                pose,
                title=f"Seal: {args.seal}",
                save_path=os.path.join(args.output, f"{args.seal}.png")
            )

    elif args.jutsu:
        # Jutsu sequence
        seal_sequence = get_seal_sequence(args.jutsu)

        if seal_sequence is None:
            print(f"Unknown jutsu: {args.jutsu}")
            print("Available jutsu:")
            from models.text_encoder import JUTSU_SEQUENCES
            for jutsu_name in JUTSU_SEQUENCES.keys():
                print(f"  - {jutsu_name}")
            return

        poses = generator.generate_sequence(
            seal_sequence,
            num_inference_steps=args.steps,
            seed=args.seed
        )

        print(f"Generated {len(poses)} poses")

        if args.visualize:
            generator.visualize_sequence(
                poses,
                seal_sequence,
                save_dir=args.output
            )

    elif args.sequence:
        # Custom sequence
        poses = generator.generate_sequence(
            args.sequence,
            num_inference_steps=args.steps,
            seed=args.seed
        )

        print(f"Generated {len(poses)} poses")

        if args.visualize:
            generator.visualize_sequence(
                poses,
                args.sequence,
                save_dir=args.output
            )

    else:
        # Generate all 12 basic seals
        print("Generating all 12 basic seals...")

        for seal_name in SEAL_NAMES_ZH:
            pose = generator.generate(
                seal_name,
                num_inference_steps=args.steps,
                seed=args.seed
            )

            print(f"  {seal_name}: {pose.shape}")

            if args.visualize:
                save_path = os.path.join(args.output, f"{seal_name}.png")
                generator.visualize_pose(
                    pose,
                    title=f"Seal: {seal_name}",
                    save_path=save_path
                )


if __name__ == '__main__':
    from typing import Optional
    main()
