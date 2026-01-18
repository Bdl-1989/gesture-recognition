"""
Model Conversion and Optimization Tools

Tools for converting and optimizing the trained model for deployment.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import argparse
import yaml
from pathlib import Path

from models.diffusion_model import NarutoHandSealGenerator
from models.text_encoder import create_text_encoder


class ModelConverter:
    """Convert and optimize models for deployment."""

    def __init__(self, checkpoint_path: str, config_path: str):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint
            config_path: Path to config file
        """
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path

        # Load config
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

    def export_to_onnx(self, output_path: str, opset_version: int = 14):
        """
        Export model to ONNX format.

        Args:
            output_path: Output ONNX file path
            opset_version: ONNX opset version
        """
        print(f"Exporting model to ONNX...")
        print(f"Output: {output_path}")

        # Load model
        model = self._load_model()
        model.eval()

        # Create dummy inputs
        batch_size = 1
        noisy_pose = torch.randn(batch_size, 63)
        timestep = torch.tensor([500])
        condition = torch.randn(batch_size, 512)

        # Export
        torch.onnx.export(
            model.diffusion,
            (noisy_pose, timestep, condition),
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['noisy_pose', 'timestep', 'condition'],
            output_names=['predicted_noise'],
            dynamic_axes={
                'noisy_pose': {0: 'batch_size'},
                'timestep': {0: 'batch_size'},
                'condition': {0: 'batch_size'},
                'predicted_noise': {0: 'batch_size'}
            }
        )

        print(f"✓ Model exported to {output_path}")

        # Verify
        self._verify_onnx(output_path)

    def _verify_onnx(self, onnx_path: str):
        """Verify ONNX model."""
        try:
            import onnx
            import onnxruntime as ort

            # Load and check
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)

            print("✓ ONNX model is valid")

            # Test inference
            session = ort.InferenceSession(onnx_path)

            # Create test inputs
            noisy_pose = np.random.randn(1, 63).astype(np.float32)
            timestep = np.array([500], dtype=np.int64)
            condition = np.random.randn(1, 512).astype(np.float32)

            # Run inference
            outputs = session.run(
                None,
                {
                    'noisy_pose': noisy_pose,
                    'timestep': timestep,
                    'condition': condition
                }
            )

            print(f"✓ ONNX inference test passed")
            print(f"  Output shape: {outputs[0].shape}")

        except ImportError:
            print("⚠ ONNX/ONNXRuntime not installed, skipping verification")
        except Exception as e:
            print(f"⚠ ONNX verification failed: {e}")

    def quantize_model(self, output_path: str, quantization_type: str = 'dynamic'):
        """
        Quantize model to reduce size and improve speed.

        Args:
            output_path: Output quantized model path
            quantization_type: 'dynamic' or 'static'
        """
        print(f"Quantizing model ({quantization_type})...")

        # Load model
        model = self._load_model()
        model.eval()

        if quantization_type == 'dynamic':
            # Dynamic quantization
            quantized_model = torch.quantization.quantize_dynamic(
                model,
                {torch.nn.Linear},
                dtype=torch.qint8
            )

            # Save
            torch.save({
                'model_state_dict': quantized_model.state_dict(),
                'config': self.config
            }, output_path)

            print(f"✓ Quantized model saved to {output_path}")

            # Compare sizes
            original_size = os.path.getsize(self.checkpoint_path) / (1024 * 1024)
            quantized_size = os.path.getsize(output_path) / (1024 * 1024)

            print(f"  Original size: {original_size:.2f} MB")
            print(f"  Quantized size: {quantized_size:.2f} MB")
            print(f"  Compression ratio: {original_size / quantized_size:.2f}x")

        else:
            print("⚠ Static quantization not implemented yet")

    def prune_model(self, output_path: str, amount: float = 0.3):
        """
        Prune model to reduce parameters.

        Args:
            output_path: Output pruned model path
            amount: Fraction of parameters to prune (0-1)
        """
        print(f"Pruning model (amount={amount})...")

        # Load model
        model = self._load_model()

        # Apply pruning
        import torch.nn.utils.prune as prune

        parameters_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                parameters_to_prune.append((module, 'weight'))

        # Global unstructured pruning
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=amount
        )

        # Make pruning permanent
        for module, param_name in parameters_to_prune:
            prune.remove(module, param_name)

        # Save
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': self.config,
            'pruning_amount': amount
        }, output_path)

        print(f"✓ Pruned model saved to {output_path}")

        # Count remaining parameters
        total_params = sum(p.numel() for p in model.parameters())
        nonzero_params = sum((p != 0).sum().item() for p in model.parameters())

        print(f"  Total parameters: {total_params:,}")
        print(f"  Non-zero parameters: {nonzero_params:,}")
        print(f"  Sparsity: {(1 - nonzero_params / total_params) * 100:.2f}%")

    def create_torchscript(self, output_path: str):
        """
        Create TorchScript version of model.

        Args:
            output_path: Output TorchScript file path
        """
        print(f"Creating TorchScript model...")

        # Load model
        model = self._load_model()
        model.eval()

        # Trace model
        example_inputs = (
            torch.randn(1, 63),
            torch.tensor([500]),
            torch.randn(1, 512)
        )

        traced_model = torch.jit.trace(model.diffusion, example_inputs)

        # Save
        traced_model.save(output_path)

        print(f"✓ TorchScript model saved to {output_path}")

        # Test
        loaded_model = torch.jit.load(output_path)
        output = loaded_model(*example_inputs)

        print(f"✓ TorchScript inference test passed")
        print(f"  Output shape: {output.shape}")

    def benchmark_model(self, num_runs: int = 100):
        """
        Benchmark model inference speed.

        Args:
            num_runs: Number of inference runs
        """
        print(f"Benchmarking model ({num_runs} runs)...")

        # Load model
        model = self._load_model()
        model.eval()

        # Prepare inputs
        noisy_pose = torch.randn(1, 63)
        timestep = torch.tensor([500])
        condition = torch.randn(1, 512)

        # Warmup
        for _ in range(10):
            _ = model.diffusion(noisy_pose, timestep, condition)

        # Benchmark
        import time
        times = []

        for _ in range(num_runs):
            start = time.time()
            with torch.no_grad():
                _ = model.diffusion(noisy_pose, timestep, condition)
            end = time.time()
            times.append((end - start) * 1000)  # ms

        # Statistics
        times = np.array(times)
        print(f"\n  Mean: {times.mean():.2f} ms")
        print(f"  Std: {times.std():.2f} ms")
        print(f"  Min: {times.min():.2f} ms")
        print(f"  Max: {times.max():.2f} ms")
        print(f"  Median: {np.median(times):.2f} ms")

        # Throughput
        throughput = 1000 / times.mean()
        print(f"\n  Throughput: {throughput:.2f} inferences/sec")

    def _load_model(self) -> NarutoHandSealGenerator:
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
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])

        model.eval()

        return model


def main():
    parser = argparse.ArgumentParser(description='Model conversion and optimization')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--output_dir', type=str, default='exported_models',
                       help='Output directory')

    # Conversion options
    parser.add_argument('--onnx', action='store_true',
                       help='Export to ONNX')
    parser.add_argument('--torchscript', action='store_true',
                       help='Export to TorchScript')
    parser.add_argument('--quantize', action='store_true',
                       help='Quantize model')
    parser.add_argument('--prune', action='store_true',
                       help='Prune model')
    parser.add_argument('--prune_amount', type=float, default=0.3,
                       help='Pruning amount (0-1)')
    parser.add_argument('--benchmark', action='store_true',
                       help='Benchmark model')
    parser.add_argument('--all', action='store_true',
                       help='Run all conversions')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Create converter
    converter = ModelConverter(args.checkpoint, args.config)

    # Run conversions
    if args.all or args.onnx:
        output_path = os.path.join(args.output_dir, 'model.onnx')
        converter.export_to_onnx(output_path)

    if args.all or args.torchscript:
        output_path = os.path.join(args.output_dir, 'model_torchscript.pt')
        converter.create_torchscript(output_path)

    if args.all or args.quantize:
        output_path = os.path.join(args.output_dir, 'model_quantized.pt')
        converter.quantize_model(output_path)

    if args.all or args.prune:
        output_path = os.path.join(args.output_dir, 'model_pruned.pt')
        converter.prune_model(output_path, amount=args.prune_amount)

    if args.all or args.benchmark:
        converter.benchmark_model()

    print("\n✓ All conversions completed!")


if __name__ == '__main__':
    main()
