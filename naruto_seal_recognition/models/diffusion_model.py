"""
Diffusion Model for Naruto Hand Seal Generation

Text-conditioned diffusion model that generates 3D hand poses from seal names.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for timestep encoding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ConditionalDiffusion(nn.Module):
    """
    Conditional diffusion model for hand pose generation.

    Architecture:
    - Text condition (CLIP/BERT embedding) → 512D
    - Timestep embedding → 256D
    - Noisy pose → 63D (21 landmarks × 3)
    - Output: Predicted noise
    """

    def __init__(
        self,
        pose_dim: int = 63,  # 21 landmarks × 3 coordinates
        condition_dim: int = 512,  # Text embedding dimension
        hidden_dim: int = 512,
        num_layers: int = 6,
        timesteps: int = 1000
    ):
        super().__init__()

        self.pose_dim = pose_dim
        self.condition_dim = condition_dim
        self.timesteps = timesteps

        # Timestep embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(256),
            nn.Linear(256, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Condition projection
        self.condition_proj = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Pose encoder
        self.pose_encoder = nn.Sequential(
            nn.Linear(pose_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(hidden_dim) for _ in range(num_layers)
        ])

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, pose_dim)
        )

        # Noise schedule (linear beta schedule)
        self.register_buffer('betas', self._linear_beta_schedule(timesteps))
        self.register_buffer('alphas', 1.0 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                           torch.sqrt(1.0 - self.alphas_cumprod))

    def _linear_beta_schedule(self, timesteps: int) -> torch.Tensor:
        """Linear noise schedule."""
        beta_start = 0.0001
        beta_end = 0.02
        return torch.linspace(beta_start, beta_end, timesteps)

    def forward(
        self,
        noisy_pose: torch.Tensor,
        timestep: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass: predict noise from noisy pose.

        Args:
            noisy_pose: (B, 63) noisy hand pose
            timestep: (B,) diffusion timestep
            condition: (B, 512) text embedding

        Returns:
            predicted_noise: (B, 63)
        """
        # Embed timestep
        t_emb = self.time_embed(timestep)  # (B, hidden_dim)

        # Project condition
        c_emb = self.condition_proj(condition)  # (B, hidden_dim)

        # Encode pose
        x = self.pose_encoder(noisy_pose)  # (B, hidden_dim)

        # Add conditioning
        x = x + t_emb + c_emb

        # Transformer blocks
        for block in self.transformer_blocks:
            x = block(x)

        # Output projection
        noise_pred = self.output_proj(x)

        return noise_pred

    def add_noise(
        self,
        clean_pose: torch.Tensor,
        noise: torch.Tensor,
        timestep: torch.Tensor
    ) -> torch.Tensor:
        """
        Add noise to clean pose according to diffusion schedule.

        Args:
            clean_pose: (B, 63) clean hand pose
            noise: (B, 63) Gaussian noise
            timestep: (B,) timestep indices

        Returns:
            noisy_pose: (B, 63)
        """
        sqrt_alpha_cumprod = self.sqrt_alphas_cumprod[timestep][:, None]
        sqrt_one_minus_alpha_cumprod = self.sqrt_one_minus_alphas_cumprod[timestep][:, None]

        noisy_pose = sqrt_alpha_cumprod * clean_pose + sqrt_one_minus_alpha_cumprod * noise
        return noisy_pose

    @torch.no_grad()
    def denoise_step(
        self,
        noisy_pose: torch.Tensor,
        timestep: int,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Single denoising step (DDPM sampling).

        Args:
            noisy_pose: (B, 63) noisy pose at timestep t
            timestep: current timestep
            condition: (B, 512) text embedding

        Returns:
            denoised_pose: (B, 63) pose at timestep t-1
        """
        t = torch.full((noisy_pose.shape[0],), timestep, device=noisy_pose.device, dtype=torch.long)

        # Predict noise
        predicted_noise = self.forward(noisy_pose, t, condition)

        # Compute denoising parameters
        alpha = self.alphas[timestep]
        alpha_cumprod = self.alphas_cumprod[timestep]
        beta = self.betas[timestep]

        if timestep > 0:
            alpha_cumprod_prev = self.alphas_cumprod[timestep - 1]
        else:
            alpha_cumprod_prev = torch.tensor(1.0)

        # Compute mean
        pred_original = (noisy_pose - torch.sqrt(1 - alpha_cumprod) * predicted_noise) / torch.sqrt(alpha_cumprod)
        pred_original = torch.clamp(pred_original, -1, 1)  # Clip for stability

        # Compute posterior mean
        coef1 = beta * torch.sqrt(alpha_cumprod_prev) / (1 - alpha_cumprod)
        coef2 = (1 - alpha_cumprod_prev) * torch.sqrt(alpha) / (1 - alpha_cumprod)
        posterior_mean = coef1 * pred_original + coef2 * noisy_pose

        # Add noise (except at t=0)
        if timestep > 0:
            noise = torch.randn_like(noisy_pose)
            posterior_variance = beta * (1 - alpha_cumprod_prev) / (1 - alpha_cumprod)
            denoised_pose = posterior_mean + torch.sqrt(posterior_variance) * noise
        else:
            denoised_pose = posterior_mean

        return denoised_pose


class TransformerBlock(nn.Module):
    """Transformer block with self-attention and feedforward."""

    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()

        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention
        x_norm = self.norm1(x)
        x_norm = x_norm.unsqueeze(1)  # Add sequence dimension
        attn_out, _ = self.attention(x_norm, x_norm, x_norm)
        x = x + attn_out.squeeze(1)

        # Feedforward
        x = x + self.ffn(self.norm2(x))

        return x


class NarutoHandSealGenerator(nn.Module):
    """
    Complete model for generating hand poses from seal names.

    Pipeline:
    1. Text encoder (CLIP/BERT) → text embedding
    2. Conditional diffusion → hand pose generation
    """

    def __init__(
        self,
        text_encoder_type: str = 'clip',  # 'clip' or 'bert'
        pose_dim: int = 63,
        condition_dim: int = 512,
        timesteps: int = 1000
    ):
        super().__init__()

        self.text_encoder_type = text_encoder_type

        # Text encoder (will be initialized separately)
        self.text_encoder = None  # Set externally

        # Diffusion model
        self.diffusion = ConditionalDiffusion(
            pose_dim=pose_dim,
            condition_dim=condition_dim,
            timesteps=timesteps
        )

    def set_text_encoder(self, text_encoder):
        """Set text encoder (CLIP or BERT)."""
        self.text_encoder = text_encoder

    def encode_text(self, seal_names: list) -> torch.Tensor:
        """
        Encode seal names to embeddings.

        Args:
            seal_names: List of seal names (e.g., ["子", "丑", "寅"])

        Returns:
            text_embeddings: (B, 512)
        """
        if self.text_encoder is None:
            raise ValueError("Text encoder not set. Call set_text_encoder() first.")

        # This will be implemented based on the chosen encoder
        # For now, return dummy embeddings
        return torch.randn(len(seal_names), 512)

    def forward(
        self,
        seal_names: list,
        clean_poses: torch.Tensor,
        timesteps: torch.Tensor
    ) -> torch.Tensor:
        """
        Training forward pass.

        Args:
            seal_names: List of seal names
            clean_poses: (B, 63) ground truth poses
            timesteps: (B,) random timesteps

        Returns:
            predicted_noise: (B, 63)
        """
        # Encode text
        text_embeddings = self.encode_text(seal_names)

        # Add noise
        noise = torch.randn_like(clean_poses)
        noisy_poses = self.diffusion.add_noise(clean_poses, noise, timesteps)

        # Predict noise
        predicted_noise = self.diffusion(noisy_poses, timesteps, text_embeddings)

        return predicted_noise, noise

    @torch.no_grad()
    def generate(
        self,
        seal_name: str,
        num_inference_steps: int = 50,
        device: str = 'cuda'
    ) -> np.ndarray:
        """
        Generate hand pose from seal name.

        Args:
            seal_name: Name of the seal (e.g., "子")
            num_inference_steps: Number of denoising steps
            device: Device to run on

        Returns:
            landmarks_3d: (21, 3) hand pose in mm
        """
        self.eval()

        # Encode text
        text_embedding = self.encode_text([seal_name]).to(device)

        # Start from random noise
        pose = torch.randn(1, 63, device=device)

        # Denoising loop
        timestep_interval = self.diffusion.timesteps // num_inference_steps

        for i in reversed(range(num_inference_steps)):
            t = i * timestep_interval
            pose = self.diffusion.denoise_step(pose, t, text_embedding)

        # Reshape to (21, 3)
        landmarks_3d = pose.cpu().numpy().reshape(21, 3)

        return landmarks_3d

    def generate_sequence(
        self,
        seal_sequence: list,
        num_inference_steps: int = 50,
        device: str = 'cuda'
    ) -> list:
        """
        Generate sequence of hand poses for a jutsu.

        Args:
            seal_sequence: List of seal names (e.g., ["子", "丑", "寅"])
            num_inference_steps: Number of denoising steps per seal
            device: Device to run on

        Returns:
            poses: List of (21, 3) hand poses
        """
        poses = []
        for seal_name in seal_sequence:
            pose = self.generate(seal_name, num_inference_steps, device)
            poses.append(pose)

        return poses
