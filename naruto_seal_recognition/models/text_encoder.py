"""
Text Encoders for Seal Name Embedding

Supports CLIP and BERT for encoding seal names to embeddings.
"""

import torch
import torch.nn as nn
from typing import List, Optional
import numpy as np


class CLIPTextEncoder(nn.Module):
    """
    CLIP-based text encoder for seal names.

    Uses pre-trained CLIP model to encode text.
    """

    def __init__(self, model_name: str = 'openai/clip-vit-base-patch32'):
        super().__init__()

        try:
            from transformers import CLIPTokenizer, CLIPTextModel

            self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
            self.model = CLIPTextModel.from_pretrained(model_name)

            # Freeze CLIP weights (optional)
            for param in self.model.parameters():
                param.requires_grad = False

        except ImportError:
            raise ImportError(
                "transformers library required. Install with: pip install transformers"
            )

    def forward(self, texts: List[str]) -> torch.Tensor:
        """
        Encode texts to embeddings.

        Args:
            texts: List of seal names (e.g., ["子", "丑", "寅"])

        Returns:
            embeddings: (B, 512) text embeddings
        """
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )

        # Move to same device as model
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Encode
        outputs = self.model(**inputs)

        # Use pooled output (CLS token)
        embeddings = outputs.pooler_output  # (B, 512)

        return embeddings


class BERTTextEncoder(nn.Module):
    """
    BERT-based text encoder for seal names.

    Uses pre-trained Chinese BERT for better Chinese character understanding.
    """

    def __init__(self, model_name: str = 'bert-base-chinese'):
        super().__init__()

        try:
            from transformers import BertTokenizer, BertModel

            self.tokenizer = BertTokenizer.from_pretrained(model_name)
            self.model = BertModel.from_pretrained(model_name)

            # Projection to 512D (BERT outputs 768D)
            self.projection = nn.Linear(768, 512)

            # Freeze BERT weights (optional)
            for param in self.model.parameters():
                param.requires_grad = False

        except ImportError:
            raise ImportError(
                "transformers library required. Install with: pip install transformers"
            )

    def forward(self, texts: List[str]) -> torch.Tensor:
        """
        Encode texts to embeddings.

        Args:
            texts: List of seal names (e.g., ["子", "丑", "寅"])

        Returns:
            embeddings: (B, 512) text embeddings
        """
        # Tokenize
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )

        # Move to same device as model
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Encode
        outputs = self.model(**inputs)

        # Use CLS token embedding
        cls_embeddings = outputs.last_hidden_state[:, 0, :]  # (B, 768)

        # Project to 512D
        embeddings = self.projection(cls_embeddings)  # (B, 512)

        return embeddings


class SimpleTextEncoder(nn.Module):
    """
    Simple embedding-based text encoder for seal names.

    Uses learnable embeddings for each seal (12 basic seals).
    Lightweight and fast, but less flexible.
    """

    def __init__(self, embedding_dim: int = 512):
        super().__init__()

        # 12 basic Naruto hand seals
        self.seal_names = [
            "子", "丑", "寅", "卯", "辰", "巳",
            "午", "未", "申", "酉", "戌", "亥"
        ]

        # Create name to index mapping
        self.name_to_idx = {name: idx for idx, name in enumerate(self.seal_names)}

        # Learnable embeddings
        self.embeddings = nn.Embedding(len(self.seal_names), embedding_dim)

        # Initialize with normal distribution
        nn.init.normal_(self.embeddings.weight, mean=0, std=0.02)

    def forward(self, texts: List[str]) -> torch.Tensor:
        """
        Encode seal names to embeddings.

        Args:
            texts: List of seal names (e.g., ["子", "丑", "寅"])

        Returns:
            embeddings: (B, 512) text embeddings
        """
        # Convert names to indices
        indices = []
        for text in texts:
            if text in self.name_to_idx:
                indices.append(self.name_to_idx[text])
            else:
                # Unknown seal, use first seal as default
                print(f"Warning: Unknown seal '{text}', using default")
                indices.append(0)

        indices = torch.tensor(indices, dtype=torch.long)

        # Move to same device as embeddings
        device = self.embeddings.weight.device
        indices = indices.to(device)

        # Lookup embeddings
        embeddings = self.embeddings(indices)

        return embeddings

    def get_all_embeddings(self) -> torch.Tensor:
        """
        Get embeddings for all seals.

        Returns:
            embeddings: (12, 512) all seal embeddings
        """
        indices = torch.arange(len(self.seal_names))
        device = self.embeddings.weight.device
        indices = indices.to(device)
        return self.embeddings(indices)


def create_text_encoder(encoder_type: str = 'simple', **kwargs) -> nn.Module:
    """
    Factory function to create text encoder.

    Args:
        encoder_type: 'clip', 'bert', or 'simple'
        **kwargs: Additional arguments for encoder

    Returns:
        text_encoder: Text encoder module
    """
    if encoder_type == 'clip':
        return CLIPTextEncoder(**kwargs)
    elif encoder_type == 'bert':
        return BERTTextEncoder(**kwargs)
    elif encoder_type == 'simple':
        return SimpleTextEncoder(**kwargs)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# Seal name mappings
SEAL_NAMES_ZH = [
    "子", "丑", "寅", "卯", "辰", "巳",
    "午", "未", "申", "酉", "戌", "亥"
]

SEAL_NAMES_EN = [
    "Rat", "Ox", "Tiger", "Rabbit", "Dragon", "Snake",
    "Horse", "Ram", "Monkey", "Rooster", "Dog", "Boar"
]

SEAL_NAMES_ROMAJI = [
    "Ne", "Ushi", "Tora", "U", "Tatsu", "Mi",
    "Uma", "Hitsuji", "Saru", "Tori", "Inu", "I"
]

# Jutsu to seal sequence mapping
JUTSU_SEQUENCES = {
    "影分身之术": ["子", "丑", "寅"],
    "Shadow Clone Jutsu": ["子", "丑", "寅"],
    "螺旋丸": ["子", "午", "寅"],
    "Rasengan": ["子", "午", "寅"],
    "火遁·豪火球之术": ["巳", "未", "申", "亥", "午", "寅"],
    "Fire Style: Fireball Jutsu": ["巳", "未", "申", "亥", "午", "寅"],
    "水遁·水龙弹之术": ["子", "丑", "申", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"],
    "Water Style: Water Dragon Jutsu": ["子", "丑", "申", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"],
    "雷遁·千鸟": ["子", "卯", "申"],
    "Lightning Style: Chidori": ["子", "卯", "申"],
}


def get_seal_sequence(jutsu_name: str) -> Optional[List[str]]:
    """
    Get seal sequence for a jutsu.

    Args:
        jutsu_name: Name of the jutsu

    Returns:
        seal_sequence: List of seal names, or None if not found
    """
    return JUTSU_SEQUENCES.get(jutsu_name, None)
