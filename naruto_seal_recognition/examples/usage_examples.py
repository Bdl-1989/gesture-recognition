"""
Example Usage Scripts

Demonstrates how to use the Naruto hand seal system.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
from models.diffusion_model import NarutoHandSealGenerator
from models.text_encoder import create_text_encoder, SEAL_NAMES_ZH, get_seal_sequence
from utils.visualization import HandPoseVisualizer


def example_1_generate_single_seal():
    """Example 1: Generate a single hand seal."""
    print("\n" + "="*60)
    print("Example 1: Generate Single Hand Seal")
    print("="*60)

    # Create model
    print("\n1. Creating model...")
    text_encoder = create_text_encoder('simple')
    model = NarutoHandSealGenerator(
        text_encoder_type='simple',
        pose_dim=63,
        condition_dim=512,
        timesteps=1000
    )
    model.set_text_encoder(text_encoder)
    model.eval()

    # Generate pose
    print("2. Generating pose for seal '子'...")
    seal_name = "子"
    landmarks_3d = model.generate(
        seal_name,
        num_inference_steps=50,
        device='cpu'
    )

    print(f"3. Generated pose shape: {landmarks_3d.shape}")
    print(f"   Wrist position: {landmarks_3d[0]}")
    print(f"   Middle finger tip: {landmarks_3d[12]}")

    # Visualize
    print("4. Visualizing pose...")
    visualizer = HandPoseVisualizer()
    visualizer.plot_3d_pose(
        landmarks_3d,
        title=f"Hand Seal: {seal_name}",
        show_labels=True
    )

    print("\n✓ Example 1 completed!")


def example_2_generate_sequence():
    """Example 2: Generate a sequence of hand seals."""
    print("\n" + "="*60)
    print("Example 2: Generate Hand Seal Sequence")
    print("="*60)

    # Create model
    print("\n1. Creating model...")
    text_encoder = create_text_encoder('simple')
    model = NarutoHandSealGenerator(
        text_encoder_type='simple',
        pose_dim=63,
        condition_dim=512,
        timesteps=1000
    )
    model.set_text_encoder(text_encoder)
    model.eval()

    # Get jutsu sequence
    jutsu_name = "影分身之术"
    seal_sequence = get_seal_sequence(jutsu_name)

    print(f"2. Generating sequence for '{jutsu_name}'...")
    print(f"   Seals: {' → '.join(seal_sequence)}")

    # Generate poses
    poses = model.generate_sequence(
        seal_sequence,
        num_inference_steps=50,
        device='cpu'
    )

    print(f"3. Generated {len(poses)} poses")

    # Visualize
    print("4. Visualizing sequence...")
    visualizer = HandPoseVisualizer()
    visualizer.plot_sequence(poses, seal_sequence)

    print("\n✓ Example 2 completed!")


def example_3_compare_seals():
    """Example 3: Compare different hand seals."""
    print("\n" + "="*60)
    print("Example 3: Compare Hand Seals")
    print("="*60)

    # Create model
    print("\n1. Creating model...")
    text_encoder = create_text_encoder('simple')
    model = NarutoHandSealGenerator(
        text_encoder_type='simple',
        pose_dim=63,
        condition_dim=512,
        timesteps=1000
    )
    model.set_text_encoder(text_encoder)
    model.eval()

    # Generate two seals
    seal1 = "子"
    seal2 = "丑"

    print(f"2. Generating poses for '{seal1}' and '{seal2}'...")
    pose1 = model.generate(seal1, num_inference_steps=50, device='cpu')
    pose2 = model.generate(seal2, num_inference_steps=50, device='cpu')

    # Compare
    print("3. Computing differences...")
    diff = np.linalg.norm(pose1 - pose2, axis=1)
    print(f"   Mean difference: {diff.mean():.2f} mm")
    print(f"   Max difference: {diff.max():.2f} mm")
    print(f"   Most different landmark: {diff.argmax()} ({diff.max():.2f} mm)")

    # Visualize
    print("4. Visualizing comparison...")
    visualizer = HandPoseVisualizer()
    visualizer.compare_poses(
        pose1, pose2,
        title1=f"Seal: {seal1}",
        title2=f"Seal: {seal2}"
    )

    print("\n✓ Example 3 completed!")


def example_4_batch_generation():
    """Example 4: Generate all 12 basic seals."""
    print("\n" + "="*60)
    print("Example 4: Batch Generation of All Seals")
    print("="*60)

    # Create model
    print("\n1. Creating model...")
    text_encoder = create_text_encoder('simple')
    model = NarutoHandSealGenerator(
        text_encoder_type='simple',
        pose_dim=63,
        condition_dim=512,
        timesteps=1000
    )
    model.set_text_encoder(text_encoder)
    model.eval()

    # Generate all seals
    print("2. Generating all 12 basic seals...")
    all_poses = []
    for seal_name in SEAL_NAMES_ZH:
        print(f"   Generating {seal_name}...")
        pose = model.generate(seal_name, num_inference_steps=50, device='cpu')
        all_poses.append(pose)

    print(f"3. Generated {len(all_poses)} poses")

    # Compute statistics
    print("4. Computing statistics...")
    all_poses_array = np.array(all_poses)  # (12, 21, 3)

    # Mean pose
    mean_pose = all_poses_array.mean(axis=0)
    print(f"   Mean wrist position: {mean_pose[0]}")

    # Variance
    variance = all_poses_array.var(axis=0).mean()
    print(f"   Mean variance: {variance:.2f} mm²")

    # Visualize
    print("5. Visualizing all seals...")
    visualizer = HandPoseVisualizer()
    visualizer.plot_sequence(all_poses, SEAL_NAMES_ZH)

    print("\n✓ Example 4 completed!")


def example_5_custom_text_encoder():
    """Example 5: Use different text encoders."""
    print("\n" + "="*60)
    print("Example 5: Custom Text Encoder")
    print("="*60)

    # Try different encoders
    encoder_types = ['simple']  # Add 'bert', 'clip' if available

    for encoder_type in encoder_types:
        print(f"\n1. Testing {encoder_type} encoder...")

        try:
            text_encoder = create_text_encoder(encoder_type)

            # Encode seals
            seal_names = ["子", "丑", "寅"]
            embeddings = text_encoder(seal_names)

            print(f"   Embedding shape: {embeddings.shape}")
            print(f"   Embedding mean: {embeddings.mean().item():.4f}")
            print(f"   Embedding std: {embeddings.std().item():.4f}")

            # Check similarity
            sim_01 = torch.cosine_similarity(embeddings[0:1], embeddings[1:2])
            sim_02 = torch.cosine_similarity(embeddings[0:1], embeddings[2:3])
            print(f"   Similarity (子-丑): {sim_01.item():.4f}")
            print(f"   Similarity (子-寅): {sim_02.item():.4f}")

        except Exception as e:
            print(f"   Error: {e}")

    print("\n✓ Example 5 completed!")


def example_6_save_and_load():
    """Example 6: Save and load generated poses."""
    print("\n" + "="*60)
    print("Example 6: Save and Load Poses")
    print("="*60)

    # Create model
    print("\n1. Creating model...")
    text_encoder = create_text_encoder('simple')
    model = NarutoHandSealGenerator(
        text_encoder_type='simple',
        pose_dim=63,
        condition_dim=512,
        timesteps=1000
    )
    model.set_text_encoder(text_encoder)
    model.eval()

    # Generate pose
    print("2. Generating pose...")
    seal_name = "子"
    pose = model.generate(seal_name, num_inference_steps=50, device='cpu')

    # Save to file
    print("3. Saving pose to file...")
    output_file = "generated_pose.npy"
    np.save(output_file, pose)
    print(f"   Saved to {output_file}")

    # Load from file
    print("4. Loading pose from file...")
    loaded_pose = np.load(output_file)
    print(f"   Loaded shape: {loaded_pose.shape}")

    # Verify
    print("5. Verifying...")
    assert np.allclose(pose, loaded_pose)
    print("   ✓ Poses match!")

    # Cleanup
    os.remove(output_file)
    print("   Cleaned up temporary file")

    print("\n✓ Example 6 completed!")


def example_7_error_analysis():
    """Example 7: Analyze generation errors."""
    print("\n" + "="*60)
    print("Example 7: Error Analysis")
    print("="*60)

    # Create model
    print("\n1. Creating model...")
    text_encoder = create_text_encoder('simple')
    model = NarutoHandSealGenerator(
        text_encoder_type='simple',
        pose_dim=63,
        condition_dim=512,
        timesteps=1000
    )
    model.set_text_encoder(text_encoder)
    model.eval()

    # Generate same seal multiple times
    print("2. Generating same seal 10 times...")
    seal_name = "子"
    poses = []
    for i in range(10):
        pose = model.generate(seal_name, num_inference_steps=50, device='cpu')
        poses.append(pose)

    poses = np.array(poses)  # (10, 21, 3)

    # Compute statistics
    print("3. Computing statistics...")
    mean_pose = poses.mean(axis=0)
    std_pose = poses.std(axis=0)

    print(f"   Mean std per landmark: {std_pose.mean():.2f} mm")
    print(f"   Max std per landmark: {std_pose.max():.2f} mm")

    # Per-joint variance
    per_joint_std = np.linalg.norm(std_pose, axis=1)
    print(f"\n   Per-joint standard deviation:")
    for i, std in enumerate(per_joint_std):
        print(f"     Landmark {i:2d}: {std:.2f} mm")

    # Visualize error
    print("\n4. Visualizing error...")
    visualizer = HandPoseVisualizer()
    visualizer.plot_error_heatmap(
        poses[0], mean_pose,
        title="Deviation from Mean Pose"
    )

    print("\n✓ Example 7 completed!")


def main():
    """Run all examples."""
    print("\n" + "="*60)
    print("NARUTO HAND SEAL SYSTEM - EXAMPLES")
    print("="*60)

    examples = [
        ("Generate Single Seal", example_1_generate_single_seal),
        ("Generate Sequence", example_2_generate_sequence),
        ("Compare Seals", example_3_compare_seals),
        ("Batch Generation", example_4_batch_generation),
        ("Custom Text Encoder", example_5_custom_text_encoder),
        ("Save and Load", example_6_save_and_load),
        ("Error Analysis", example_7_error_analysis)
    ]

    print("\nAvailable examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    print("  0. Run all examples")

    choice = input("\nSelect example (0-7): ").strip()

    if choice == '0':
        # Run all
        for name, func in examples:
            try:
                func()
            except Exception as e:
                print(f"\n❌ Error in {name}: {e}")
                import traceback
                traceback.print_exc()
    elif choice.isdigit() and 1 <= int(choice) <= len(examples):
        # Run selected
        idx = int(choice) - 1
        name, func = examples[idx]
        try:
            func()
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Invalid choice!")


if __name__ == '__main__':
    main()
