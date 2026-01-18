"""
Dataset for Naruto Hand Seal Training

Loads and processes hand pose data for training.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import os
from typing import Dict, List, Tuple, Optional
import json


class NarutoSealDataset(Dataset):
    """
    Dataset for Naruto hand seal poses.

    Data structure:
    - Each sample: (seal_name, landmarks_3d, metadata)
    - landmarks_3d: (21, 3) array in mm
    """

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        augment: bool = True,
        normalize: bool = True
    ):
        """
        Args:
            data_dir: Directory containing extracted poses
            split: 'train', 'val', or 'test'
            augment: Whether to apply data augmentation
            normalize: Whether to normalize poses
        """
        self.data_dir = data_dir
        self.split = split
        self.augment = augment
        self.normalize = normalize

        # Load data
        self.samples = self._load_data()

        print(f"Loaded {len(self.samples)} samples for {split} split")

    def _load_data(self) -> List[Dict]:
        """Load all pose data from pickle files."""
        samples = []

        # Get all seal pickle files
        extracted_dir = os.path.join(self.data_dir, 'extracted_poses')

        if not os.path.exists(extracted_dir):
            raise FileNotFoundError(f"Data directory not found: {extracted_dir}")

        # Load each seal's data
        for filename in os.listdir(extracted_dir):
            if not filename.endswith('.pkl'):
                continue

            seal_name = filename.replace('.pkl', '')
            filepath = os.path.join(extracted_dir, filename)

            with open(filepath, 'rb') as f:
                seal_data = pickle.load(f)

            # Add to samples
            for item in seal_data:
                samples.append({
                    'seal_name': seal_name,
                    'landmarks_3d': item['landmarks_3d'],
                    'quality_score': item.get('quality_score', 1.0),
                    'metadata': item.get('metadata', {})
                })

        # Split data
        np.random.seed(42)
        indices = np.random.permutation(len(samples))

        train_size = int(0.8 * len(samples))
        val_size = int(0.1 * len(samples))

        if self.split == 'train':
            indices = indices[:train_size]
        elif self.split == 'val':
            indices = indices[train_size:train_size + val_size]
        else:  # test
            indices = indices[train_size + val_size:]

        samples = [samples[i] for i in indices]

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[str, torch.Tensor]:
        """
        Get a sample.

        Returns:
            seal_name: Name of the seal
            landmarks_3d: (63,) flattened landmarks tensor
        """
        sample = self.samples[idx]

        seal_name = sample['seal_name']
        landmarks_3d = sample['landmarks_3d'].copy()  # (21, 3)

        # Apply augmentation
        if self.augment and self.split == 'train':
            landmarks_3d = self._augment(landmarks_3d)

        # Normalize
        if self.normalize:
            landmarks_3d = self._normalize(landmarks_3d)

        # Flatten to (63,)
        landmarks_flat = landmarks_3d.reshape(-1)

        return seal_name, torch.from_numpy(landmarks_flat).float()

    def _augment(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation.

        Augmentations:
        - Random rotation (±15°)
        - Random scaling (0.9-1.1)
        - Random translation (±20mm)
        - Gaussian noise (σ=2mm)
        """
        # Random rotation around Y-axis (up)
        angle = np.random.uniform(-15, 15) * np.pi / 180
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        R = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
        landmarks = landmarks @ R.T

        # Random scaling
        scale = np.random.uniform(0.9, 1.1)
        landmarks = landmarks * scale

        # Random translation
        translation = np.random.uniform(-20, 20, size=3)
        landmarks = landmarks + translation

        # Gaussian noise
        noise = np.random.normal(0, 2, size=landmarks.shape)
        landmarks = landmarks + noise

        return landmarks

    def _normalize(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmarks.

        Normalization:
        1. Center at wrist (landmark 0)
        2. Scale to unit hand size (wrist to middle finger tip distance)
        """
        # Center at wrist
        wrist = landmarks[0]
        landmarks = landmarks - wrist

        # Scale by hand size
        middle_tip = landmarks[12]  # Middle finger tip
        hand_size = np.linalg.norm(middle_tip)

        if hand_size > 0:
            landmarks = landmarks / hand_size

        return landmarks

    def denormalize(self, landmarks: np.ndarray, hand_size: float = 200.0) -> np.ndarray:
        """
        Denormalize landmarks back to mm.

        Args:
            landmarks: (21, 3) normalized landmarks
            hand_size: Target hand size in mm (default: 200mm)

        Returns:
            landmarks: (21, 3) denormalized landmarks
        """
        return landmarks * hand_size


class SealSequenceDataset(Dataset):
    """
    Dataset for seal sequences (jutsu).

    Each sample is a sequence of seals.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = 'train'
    ):
        self.data_dir = data_dir
        self.split = split

        # Load sequence data
        self.sequences = self._load_sequences()

        print(f"Loaded {len(self.sequences)} sequences for {split} split")

    def _load_sequences(self) -> List[Dict]:
        """Load seal sequences from combinations directory."""
        sequences = []

        combinations_dir = os.path.join(self.data_dir, 'combinations')

        if not os.path.exists(combinations_dir):
            print(f"Warning: Combinations directory not found: {combinations_dir}")
            return sequences

        for filename in os.listdir(combinations_dir):
            if not filename.endswith('.pkl'):
                continue

            jutsu_name = filename.replace('.pkl', '')
            filepath = os.path.join(combinations_dir, filename)

            with open(filepath, 'rb') as f:
                sequence_data = pickle.load(f)

            sequences.append({
                'jutsu_name': jutsu_name,
                'seal_sequence': sequence_data['seal_sequence'],
                'poses': sequence_data['poses']
            })

        return sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Dict:
        return self.sequences[idx]


def create_dataloader(
    data_dir: str,
    batch_size: int = 32,
    split: str = 'train',
    num_workers: int = 4,
    augment: bool = True
) -> DataLoader:
    """
    Create dataloader for training.

    Args:
        data_dir: Directory containing data
        batch_size: Batch size
        split: 'train', 'val', or 'test'
        num_workers: Number of worker processes
        augment: Whether to apply augmentation

    Returns:
        dataloader: PyTorch DataLoader
    """
    dataset = NarutoSealDataset(
        data_dir=data_dir,
        split=split,
        augment=augment
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True
    )

    return dataloader


def collate_fn(batch: List[Tuple[str, torch.Tensor]]) -> Tuple[List[str], torch.Tensor]:
    """
    Custom collate function for batching.

    Args:
        batch: List of (seal_name, landmarks) tuples

    Returns:
        seal_names: List of seal names
        landmarks_batch: (B, 63) tensor
    """
    seal_names = [item[0] for item in batch]
    landmarks = torch.stack([item[1] for item in batch])

    return seal_names, landmarks


# Statistics for normalization
HAND_POSE_STATS = {
    'mean': np.zeros(63),  # Will be computed from data
    'std': np.ones(63),
    'hand_size_mean': 200.0,  # mm
    'hand_size_std': 20.0
}


def compute_dataset_statistics(data_dir: str) -> Dict:
    """
    Compute mean and std of dataset for normalization.

    Args:
        data_dir: Directory containing data

    Returns:
        stats: Dictionary with mean, std, etc.
    """
    dataset = NarutoSealDataset(
        data_dir=data_dir,
        split='train',
        augment=False,
        normalize=False
    )

    all_poses = []
    all_hand_sizes = []

    for i in range(len(dataset)):
        _, landmarks = dataset[i]
        landmarks = landmarks.numpy().reshape(21, 3)

        all_poses.append(landmarks.reshape(-1))

        # Compute hand size
        wrist = landmarks[0]
        middle_tip = landmarks[12]
        hand_size = np.linalg.norm(middle_tip - wrist)
        all_hand_sizes.append(hand_size)

    all_poses = np.array(all_poses)
    all_hand_sizes = np.array(all_hand_sizes)

    stats = {
        'mean': all_poses.mean(axis=0),
        'std': all_poses.std(axis=0),
        'hand_size_mean': all_hand_sizes.mean(),
        'hand_size_std': all_hand_sizes.std()
    }

    return stats
