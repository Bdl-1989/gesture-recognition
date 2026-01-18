"""
Generate Synthetic Hand Seal Data

Creates synthetic hand pose data for testing and prototyping.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pickle
import argparse
from pathlib import Path
from typing import Dict, List


class SyntheticDataGenerator:
    """Generate synthetic hand seal poses."""

    def __init__(self, seed: int = 42):
        """
        Args:
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)

        # Define base poses for each seal (simplified)
        self.base_poses = self._create_base_poses()

    def _create_base_poses(self) -> Dict[str, np.ndarray]:
        """
        Create base poses for 12 seals.

        Each pose is a (21, 3) array representing hand landmarks.
        These are simplified/stylized poses for testing.
        """
        base_poses = {}

        # Seal names
        seal_names = ["子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"]

        for i, seal_name in enumerate(seal_names):
            # Create a unique pose for each seal
            # This is a simplified representation - real poses would be more complex

            # Start with a flat palm
            pose = self._create_flat_palm()

            # Modify based on seal index to create variation
            # 子 (Rat): Index and middle fingers extended
            if seal_name == "子":
                pose = self._modify_for_rat_seal(pose)

            # 丑 (Ox): Fist with thumb out
            elif seal_name == "丑":
                pose = self._modify_for_ox_seal(pose)

            # 寅 (Tiger): All fingers extended
            elif seal_name == "寅":
                pose = self._modify_for_tiger_seal(pose)

            # 卯 (Rabbit): Peace sign
            elif seal_name == "卯":
                pose = self._modify_for_rabbit_seal(pose)

            # For others, create variations
            else:
                # Add some variation based on index
                angle = i * 30  # degrees
                pose = self._rotate_fingers(pose, angle)

            base_poses[seal_name] = pose

        return base_poses

    def _create_flat_palm(self) -> np.ndarray:
        """Create a flat palm pose."""
        landmarks = np.array([
            [0, 0, 0],      # 0: Wrist
            [-20, 10, 0],   # 1: Thumb CMC
            [-30, 20, 0],   # 2: Thumb MCP
            [-35, 30, 0],   # 3: Thumb IP
            [-40, 40, 0],   # 4: Thumb TIP
            [10, 40, 0],    # 5: Index MCP
            [10, 60, 0],    # 6: Index PIP
            [10, 75, 0],    # 7: Index DIP
            [10, 90, 0],    # 8: Index TIP
            [0, 40, 0],     # 9: Middle MCP
            [0, 60, 0],     # 10: Middle PIP
            [0, 75, 0],     # 11: Middle DIP
            [0, 90, 0],     # 12: Middle TIP
            [-10, 40, 0],   # 13: Ring MCP
            [-10, 60, 0],   # 14: Ring PIP
            [-10, 75, 0],   # 15: Ring DIP
            [-10, 90, 0],   # 16: Ring TIP
            [-20, 35, 0],   # 17: Pinky MCP
            [-20, 55, 0],   # 18: Pinky PIP
            [-20, 70, 0],   # 19: Pinky DIP
            [-20, 85, 0],   # 20: Pinky TIP
        ], dtype=np.float32)

        return landmarks

    def _modify_for_rat_seal(self, pose: np.ndarray) -> np.ndarray:
        """Modify pose for Rat seal (子) - index and middle extended."""
        # Curl ring and pinky
        pose[13:17] = pose[13:17] * 0.5  # Ring finger
        pose[17:21] = pose[17:21] * 0.5  # Pinky finger
        return pose

    def _modify_for_ox_seal(self, pose: np.ndarray) -> np.ndarray:
        """Modify pose for Ox seal (丑) - fist with thumb out."""
        # Curl all fingers except thumb
        pose[5:9] = pose[5:9] * 0.3    # Index
        pose[9:13] = pose[9:13] * 0.3  # Middle
        pose[13:17] = pose[13:17] * 0.3  # Ring
        pose[17:21] = pose[17:21] * 0.3  # Pinky
        return pose

    def _modify_for_tiger_seal(self, pose: np.ndarray) -> np.ndarray:
        """Modify pose for Tiger seal (寅) - all fingers extended."""
        # Spread fingers
        pose[5:9, 0] += 5    # Index
        pose[13:17, 0] -= 5  # Ring
        pose[17:21, 0] -= 10  # Pinky
        return pose

    def _modify_for_rabbit_seal(self, pose: np.ndarray) -> np.ndarray:
        """Modify pose for Rabbit seal (卯) - peace sign."""
        # Extend index and middle, curl others
        pose[13:17] = pose[13:17] * 0.4  # Ring
        pose[17:21] = pose[17:21] * 0.4  # Pinky
        return pose

    def _rotate_fingers(self, pose: np.ndarray, angle: float) -> np.ndarray:
        """Rotate fingers by angle (degrees)."""
        angle_rad = np.radians(angle)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        # Rotation matrix around Y-axis
        R = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])

        # Rotate all points
        pose = pose @ R.T

        return pose

    def generate_sample(
        self,
        seal_name: str,
        add_noise: bool = True,
        noise_std: float = 2.0
    ) -> Dict:
        """
        Generate a single sample for a seal.

        Args:
            seal_name: Name of the seal
            add_noise: Whether to add noise
            noise_std: Standard deviation of noise (mm)

        Returns:
            sample: Dictionary with pose data
        """
        if seal_name not in self.base_poses:
            raise ValueError(f"Unknown seal: {seal_name}")

        # Get base pose
        landmarks_3d = self.base_poses[seal_name].copy()

        # Add noise
        if add_noise:
            noise = np.random.normal(0, noise_std, landmarks_3d.shape)
            landmarks_3d += noise

        # Create sample
        sample = {
            'seal_name': seal_name,
            'landmarks_3d': landmarks_3d,
            'quality_score': 1.0,
            'timestamp': 0.0,
            'frame_idx': 0,
            'metadata': {
                'source': 'synthetic',
                'noise_std': noise_std if add_noise else 0.0
            }
        }

        return sample

    def generate_dataset(
        self,
        num_samples_per_seal: int = 100,
        output_dir: str = 'data/naruto_hand_seals/extracted_poses',
        add_noise: bool = True,
        noise_std: float = 2.0
    ):
        """
        Generate complete synthetic dataset.

        Args:
            num_samples_per_seal: Number of samples per seal
            output_dir: Output directory
            add_noise: Whether to add noise
            noise_std: Noise standard deviation
        """
        os.makedirs(output_dir, exist_ok=True)

        print(f"Generating synthetic dataset...")
        print(f"Samples per seal: {num_samples_per_seal}")
        print(f"Output directory: {output_dir}")

        for seal_name in self.base_poses.keys():
            print(f"\nGenerating samples for seal: {seal_name}")

            samples = []
            for i in range(num_samples_per_seal):
                sample = self.generate_sample(
                    seal_name,
                    add_noise=add_noise,
                    noise_std=noise_std
                )
                samples.append(sample)

            # Save to file
            output_file = os.path.join(output_dir, f"{seal_name}.pkl")
            with open(output_file, 'wb') as f:
                pickle.dump(samples, f)

            print(f"  Saved {len(samples)} samples to {output_file}")

        print(f"\nDataset generation complete!")
        print(f"Total seals: {len(self.base_poses)}")
        print(f"Total samples: {len(self.base_poses) * num_samples_per_seal}")


def main():
    parser = argparse.ArgumentParser(description='Generate synthetic hand seal data')
    parser.add_argument('--output', type=str,
                       default='data/naruto_hand_seals/extracted_poses',
                       help='Output directory')
    parser.add_argument('--num_samples', type=int, default=100,
                       help='Number of samples per seal')
    parser.add_argument('--noise_std', type=float, default=2.0,
                       help='Noise standard deviation (mm)')
    parser.add_argument('--no_noise', action='store_true',
                       help='Disable noise')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')

    args = parser.parse_args()

    # Create generator
    generator = SyntheticDataGenerator(seed=args.seed)

    # Generate dataset
    generator.generate_dataset(
        num_samples_per_seal=args.num_samples,
        output_dir=args.output,
        add_noise=not args.no_noise,
        noise_std=args.noise_std
    )


if __name__ == '__main__':
    main()
