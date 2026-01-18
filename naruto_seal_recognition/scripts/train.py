"""
Training Script for Naruto Hand Seal Generator

Train the diffusion model to generate hand poses from seal names.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import argparse
import yaml
from tqdm import tqdm
import wandb
from pathlib import Path

from models.diffusion_model import NarutoHandSealGenerator
from models.text_encoder import create_text_encoder
from utils.dataset import create_dataloader, collate_fn


class Trainer:
    """Trainer for hand seal generation model."""

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Create model
        self.model = self._create_model()

        # Create optimizer
        self.optimizer = self._create_optimizer()

        # Create scheduler
        self.scheduler = self._create_scheduler()

        # Create dataloaders
        self.train_loader = create_dataloader(
            data_dir=config['data']['data_dir'],
            batch_size=config['training']['batch_size'],
            split='train',
            num_workers=config['data']['num_workers'],
            augment=True
        )

        self.val_loader = create_dataloader(
            data_dir=config['data']['data_dir'],
            batch_size=config['training']['batch_size'],
            split='val',
            num_workers=config['data']['num_workers'],
            augment=False
        )

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

        # Logging
        if config['logging']['use_wandb']:
            wandb.init(
                project=config['logging']['project_name'],
                config=config,
                name=config['logging']['run_name']
            )

    def _create_model(self) -> NarutoHandSealGenerator:
        """Create model."""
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

        # Move to device
        model = model.to(self.device)

        print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

        return model

    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer."""
        config = self.config['training']

        if config['optimizer'] == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=config['learning_rate'],
                betas=(config['beta1'], config['beta2']),
                weight_decay=config['weight_decay']
            )
        elif config['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=config['learning_rate'],
                betas=(config['beta1'], config['beta2']),
                weight_decay=config['weight_decay']
            )
        else:
            raise ValueError(f"Unknown optimizer: {config['optimizer']}")

        return optimizer

    def _create_scheduler(self):
        """Create learning rate scheduler."""
        config = self.config['training']

        if config['scheduler'] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config['epochs'],
                eta_min=config['min_lr']
            )
        elif config['scheduler'] == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=config['scheduler_step_size'],
                gamma=config['scheduler_gamma']
            )
        else:
            scheduler = None

        return scheduler

    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")

        for seal_names, clean_poses in pbar:
            clean_poses = clean_poses.to(self.device)

            # Random timesteps
            batch_size = clean_poses.shape[0]
            timesteps = torch.randint(
                0,
                self.model.diffusion.timesteps,
                (batch_size,),
                device=self.device
            )

            # Forward pass
            predicted_noise, target_noise = self.model(
                seal_names,
                clean_poses,
                timesteps
            )

            # Compute loss
            loss = self._compute_loss(predicted_noise, target_noise, clean_poses)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.config['training']['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['grad_clip']
                )

            self.optimizer.step()

            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})

            # Log to wandb
            if self.config['logging']['use_wandb'] and self.global_step % 10 == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/lr': self.optimizer.param_groups[0]['lr'],
                    'global_step': self.global_step
                })

        avg_loss = total_loss / num_batches
        return avg_loss

    def validate(self) -> float:
        """Validate model."""
        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for seal_names, clean_poses in tqdm(self.val_loader, desc="Validation"):
                clean_poses = clean_poses.to(self.device)

                # Random timesteps
                batch_size = clean_poses.shape[0]
                timesteps = torch.randint(
                    0,
                    self.model.diffusion.timesteps,
                    (batch_size,),
                    device=self.device
                )

                # Forward pass
                predicted_noise, target_noise = self.model(
                    seal_names,
                    clean_poses,
                    timesteps
                )

                # Compute loss
                loss = self._compute_loss(predicted_noise, target_noise, clean_poses)

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        return avg_loss

    def _compute_loss(
        self,
        predicted_noise: torch.Tensor,
        target_noise: torch.Tensor,
        clean_poses: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute training loss.

        Combines multiple loss terms:
        - Reconstruction loss (MSE on noise)
        - Perceptual loss (optional)
        - Physical constraint loss (optional)
        """
        config = self.config['training']

        # Main reconstruction loss
        recon_loss = nn.functional.mse_loss(predicted_noise, target_noise)

        total_loss = recon_loss

        # Add perceptual loss if enabled
        if config.get('use_perceptual_loss', False):
            perceptual_loss = self._compute_perceptual_loss(
                predicted_noise,
                target_noise
            )
            total_loss += config['perceptual_loss_weight'] * perceptual_loss

        # Add physical constraint loss if enabled
        if config.get('use_physical_loss', False):
            physical_loss = self._compute_physical_loss(clean_poses)
            total_loss += config['physical_loss_weight'] * physical_loss

        return total_loss

    def _compute_perceptual_loss(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """Compute perceptual loss in joint angle space."""
        # Convert to joint angles and compute distance
        # This is a placeholder - implement based on your needs
        return torch.tensor(0.0, device=self.device)

    def _compute_physical_loss(self, poses: torch.Tensor) -> torch.Tensor:
        """Compute physical constraint loss (joint limits, collisions)."""
        # Check joint limits and penalize violations
        # This is a placeholder - implement based on your needs
        return torch.tensor(0.0, device=self.device)

    def save_checkpoint(self, filename: str):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        torch.save(checkpoint, filename)
        print(f"Checkpoint saved to {filename}")

    def load_checkpoint(self, filename: str):
        """Load training checkpoint."""
        checkpoint = torch.load(filename, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']

        print(f"Checkpoint loaded from {filename}")

    def train(self):
        """Main training loop."""
        print("Starting training...")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")

        for epoch in range(self.config['training']['epochs']):
            self.epoch = epoch

            # Train
            train_loss = self.train_epoch()

            # Validate
            val_loss = self.validate()

            # Update scheduler
            if self.scheduler:
                self.scheduler.step()

            # Log
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

            if self.config['logging']['use_wandb']:
                wandb.log({
                    'epoch': epoch,
                    'train/epoch_loss': train_loss,
                    'val/loss': val_loss
                })

            # Save checkpoint
            if (epoch + 1) % self.config['training']['save_every'] == 0:
                checkpoint_dir = Path(self.config['training']['checkpoint_dir'])
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
                self.save_checkpoint(str(checkpoint_path))

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss

                checkpoint_dir = Path(self.config['training']['checkpoint_dir'])
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                best_path = checkpoint_dir / "best_model.pt"
                self.save_checkpoint(str(best_path))

                print(f"New best model saved! Val loss: {val_loss:.4f}")

        print("Training complete!")


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Train Naruto hand seal generator')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Create trainer
    trainer = Trainer(config)

    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train()


if __name__ == '__main__':
    main()
