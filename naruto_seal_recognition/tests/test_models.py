"""
Unit Tests for Naruto Hand Seal Recognition System

Test core functionality of models and utilities.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import pytest

from models.diffusion_model import (
    NarutoHandSealGenerator,
    ConditionalDiffusion,
    SinusoidalPositionEmbeddings
)
from models.text_encoder import (
    SimpleTextEncoder,
    SEAL_NAMES_ZH
)
from utils.dataset import NarutoSealDataset


class TestDiffusionModel:
    """Test diffusion model components."""

    def test_sinusoidal_embeddings(self):
        """Test sinusoidal position embeddings."""
        embed = SinusoidalPositionEmbeddings(dim=256)

        # Test single timestep
        t = torch.tensor([100])
        emb = embed(t)

        assert emb.shape == (1, 256)
        assert not torch.isnan(emb).any()
        assert not torch.isinf(emb).any()

    def test_conditional_diffusion_forward(self):
        """Test conditional diffusion forward pass."""
        model = ConditionalDiffusion(
            pose_dim=63,
            condition_dim=512,
            hidden_dim=256,
            num_layers=2,
            timesteps=1000
        )

        batch_size = 4
        noisy_pose = torch.randn(batch_size, 63)
        timestep = torch.randint(0, 1000, (batch_size,))
        condition = torch.randn(batch_size, 512)

        # Forward pass
        predicted_noise = model(noisy_pose, timestep, condition)

        assert predicted_noise.shape == (batch_size, 63)
        assert not torch.isnan(predicted_noise).any()

    def test_add_noise(self):
        """Test noise addition."""
        model = ConditionalDiffusion(
            pose_dim=63,
            timesteps=1000
        )

        clean_pose = torch.randn(4, 63)
        noise = torch.randn(4, 63)
        timestep = torch.tensor([100, 200, 300, 400])

        noisy_pose = model.add_noise(clean_pose, noise, timestep)

        assert noisy_pose.shape == clean_pose.shape
        assert not torch.isnan(noisy_pose).any()

    def test_denoise_step(self):
        """Test single denoising step."""
        model = ConditionalDiffusion(
            pose_dim=63,
            condition_dim=512,
            timesteps=1000
        )

        noisy_pose = torch.randn(2, 63)
        condition = torch.randn(2, 512)

        # Denoise from t=500 to t=499
        denoised = model.denoise_step(noisy_pose, 500, condition)

        assert denoised.shape == noisy_pose.shape
        assert not torch.isnan(denoised).any()


class TestTextEncoder:
    """Test text encoder components."""

    def test_simple_encoder(self):
        """Test simple text encoder."""
        encoder = SimpleTextEncoder(embedding_dim=512)

        # Test encoding
        texts = ["子", "丑", "寅"]
        embeddings = encoder(texts)

        assert embeddings.shape == (3, 512)
        assert not torch.isnan(embeddings).any()

    def test_all_seals(self):
        """Test encoding all 12 seals."""
        encoder = SimpleTextEncoder(embedding_dim=512)

        embeddings = encoder(SEAL_NAMES_ZH)

        assert embeddings.shape == (12, 512)

        # Check embeddings are different
        for i in range(12):
            for j in range(i + 1, 12):
                assert not torch.allclose(embeddings[i], embeddings[j])

    def test_unknown_seal(self):
        """Test handling of unknown seal."""
        encoder = SimpleTextEncoder(embedding_dim=512)

        # Should use default (first seal)
        embeddings = encoder(["unknown_seal"])

        assert embeddings.shape == (1, 512)


class TestGenerator:
    """Test complete generator model."""

    def test_generator_creation(self):
        """Test generator model creation."""
        model = NarutoHandSealGenerator(
            text_encoder_type='simple',
            pose_dim=63,
            condition_dim=512,
            timesteps=100  # Small for testing
        )

        # Set text encoder
        text_encoder = SimpleTextEncoder(embedding_dim=512)
        model.set_text_encoder(text_encoder)

        assert model is not None

    def test_generator_forward(self):
        """Test generator forward pass."""
        model = NarutoHandSealGenerator(
            text_encoder_type='simple',
            pose_dim=63,
            condition_dim=512,
            timesteps=100
        )

        text_encoder = SimpleTextEncoder(embedding_dim=512)
        model.set_text_encoder(text_encoder)

        # Forward pass
        seal_names = ["子", "丑"]
        clean_poses = torch.randn(2, 63)
        timesteps = torch.randint(0, 100, (2,))

        predicted_noise, target_noise = model(seal_names, clean_poses, timesteps)

        assert predicted_noise.shape == (2, 63)
        assert target_noise.shape == (2, 63)

    def test_generator_inference(self):
        """Test generator inference (generation)."""
        model = NarutoHandSealGenerator(
            text_encoder_type='simple',
            pose_dim=63,
            condition_dim=512,
            timesteps=10  # Very small for fast testing
        )

        text_encoder = SimpleTextEncoder(embedding_dim=512)
        model.set_text_encoder(text_encoder)
        model.eval()

        # Generate pose
        landmarks_3d = model.generate(
            seal_name="子",
            num_inference_steps=5,  # Very few steps for testing
            device='cpu'
        )

        assert landmarks_3d.shape == (21, 3)
        assert not np.isnan(landmarks_3d).any()


class TestDataset:
    """Test dataset functionality."""

    def test_dataset_creation(self):
        """Test dataset creation with synthetic data."""
        # This test requires synthetic data to be generated first
        # Skip if data doesn't exist
        data_dir = '../data/naruto_hand_seals'

        if not os.path.exists(os.path.join(data_dir, 'extracted_poses')):
            pytest.skip("Test data not found")

        dataset = NarutoSealDataset(
            data_dir=data_dir,
            split='train',
            augment=False,
            normalize=True
        )

        assert len(dataset) > 0

    def test_dataset_getitem(self):
        """Test dataset item retrieval."""
        data_dir = '../data/naruto_hand_seals'

        if not os.path.exists(os.path.join(data_dir, 'extracted_poses')):
            pytest.skip("Test data not found")

        dataset = NarutoSealDataset(
            data_dir=data_dir,
            split='train',
            augment=False,
            normalize=True
        )

        seal_name, landmarks = dataset[0]

        assert isinstance(seal_name, str)
        assert landmarks.shape == (63,)
        assert not torch.isnan(landmarks).any()


class TestUtils:
    """Test utility functions."""

    def test_pose_normalization(self):
        """Test pose normalization."""
        from utils.dataset import NarutoSealDataset

        # Create sample pose
        landmarks = np.random.randn(21, 3) * 100

        # Normalize
        dataset = NarutoSealDataset.__new__(NarutoSealDataset)
        normalized = dataset._normalize(landmarks)

        # Check wrist is at origin
        assert np.allclose(normalized[0], 0, atol=1e-6)

        # Check scale
        middle_tip = normalized[12]
        hand_size = np.linalg.norm(middle_tip)
        assert np.isclose(hand_size, 1.0, atol=1e-6)

    def test_pose_augmentation(self):
        """Test pose augmentation."""
        from utils.dataset import NarutoSealDataset

        # Create sample pose
        landmarks = np.random.randn(21, 3) * 100

        # Augment
        dataset = NarutoSealDataset.__new__(NarutoSealDataset)
        augmented = dataset._augment(landmarks)

        # Check shape preserved
        assert augmented.shape == landmarks.shape

        # Check not identical (due to randomness)
        assert not np.allclose(augmented, landmarks)


def run_all_tests():
    """Run all tests."""
    print("Running unit tests...")

    # Run pytest
    pytest.main([__file__, '-v'])


if __name__ == '__main__':
    run_all_tests()
