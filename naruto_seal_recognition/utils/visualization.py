"""
Visualization Utilities

Tools for visualizing hand poses, training progress, and results.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
from typing import List, Optional, Tuple


class HandPoseVisualizer:
    """Visualize 3D hand poses."""

    # MediaPipe hand connections
    HAND_CONNECTIONS = [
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

    # Landmark names
    LANDMARK_NAMES = [
        'Wrist',
        'Thumb_CMC', 'Thumb_MCP', 'Thumb_IP', 'Thumb_TIP',
        'Index_MCP', 'Index_PIP', 'Index_DIP', 'Index_TIP',
        'Middle_MCP', 'Middle_PIP', 'Middle_DIP', 'Middle_TIP',
        'Ring_MCP', 'Ring_PIP', 'Ring_DIP', 'Ring_TIP',
        'Pinky_MCP', 'Pinky_PIP', 'Pinky_DIP', 'Pinky_TIP'
    ]

    @staticmethod
    def plot_3d_pose(
        landmarks: np.ndarray,
        title: str = "Hand Pose",
        ax: Optional[plt.Axes] = None,
        show_labels: bool = False,
        color: str = 'blue'
    ) -> plt.Axes:
        """
        Plot 3D hand pose.

        Args:
            landmarks: (21, 3) hand landmarks
            title: Plot title
            ax: Matplotlib axes (creates new if None)
            show_labels: Whether to show landmark labels
            color: Color for connections

        Returns:
            ax: Matplotlib axes
        """
        if ax is None:
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')

        # Plot landmarks
        ax.scatter(
            landmarks[:, 0],
            landmarks[:, 1],
            landmarks[:, 2],
            c='red',
            s=50,
            alpha=0.8
        )

        # Plot connections
        for start, end in HandPoseVisualizer.HAND_CONNECTIONS:
            ax.plot(
                [landmarks[start, 0], landmarks[end, 0]],
                [landmarks[start, 1], landmarks[end, 1]],
                [landmarks[start, 2], landmarks[end, 2]],
                color=color,
                linewidth=2,
                alpha=0.7
            )

        # Add labels
        if show_labels:
            for i, name in enumerate(HandPoseVisualizer.LANDMARK_NAMES):
                ax.text(
                    landmarks[i, 0],
                    landmarks[i, 1],
                    landmarks[i, 2],
                    name,
                    fontsize=6
                )

        # Set labels and title
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title(title)

        # Set equal aspect ratio
        max_range = np.array([
            landmarks[:, 0].max() - landmarks[:, 0].min(),
            landmarks[:, 1].max() - landmarks[:, 1].min(),
            landmarks[:, 2].max() - landmarks[:, 2].min()
        ]).max() / 2.0

        mid_x = (landmarks[:, 0].max() + landmarks[:, 0].min()) * 0.5
        mid_y = (landmarks[:, 1].max() + landmarks[:, 1].min()) * 0.5
        mid_z = (landmarks[:, 2].max() + landmarks[:, 2].min()) * 0.5

        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

        return ax

    @staticmethod
    def compare_poses(
        pose1: np.ndarray,
        pose2: np.ndarray,
        title1: str = "Pose 1",
        title2: str = "Pose 2",
        save_path: Optional[str] = None
    ):
        """
        Compare two poses side by side.

        Args:
            pose1: (21, 3) first pose
            pose2: (21, 3) second pose
            title1: Title for first pose
            title2: Title for second pose
            save_path: Path to save figure
        """
        fig = plt.figure(figsize=(16, 8))

        # Plot first pose
        ax1 = fig.add_subplot(121, projection='3d')
        HandPoseVisualizer.plot_3d_pose(pose1, title1, ax1, color='blue')

        # Plot second pose
        ax2 = fig.add_subplot(122, projection='3d')
        HandPoseVisualizer.plot_3d_pose(pose2, title2, ax2, color='green')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved comparison to {save_path}")

        plt.show()

    @staticmethod
    def plot_sequence(
        poses: List[np.ndarray],
        seal_names: List[str],
        save_dir: Optional[str] = None
    ):
        """
        Plot sequence of poses in a grid.

        Args:
            poses: List of (21, 3) poses
            seal_names: List of seal names
            save_dir: Directory to save figures
        """
        n_poses = len(poses)
        n_cols = min(4, n_poses)
        n_rows = (n_poses + n_cols - 1) // n_cols

        fig = plt.figure(figsize=(5 * n_cols, 5 * n_rows))

        for i, (pose, seal_name) in enumerate(zip(poses, seal_names)):
            ax = fig.add_subplot(n_rows, n_cols, i + 1, projection='3d')
            HandPoseVisualizer.plot_3d_pose(
                pose,
                title=f"{i+1}. {seal_name}",
                ax=ax
            )

        plt.tight_layout()

        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, "sequence.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved sequence to {save_path}")

        plt.show()

    @staticmethod
    def plot_error_heatmap(
        pred: np.ndarray,
        target: np.ndarray,
        title: str = "Per-Joint Error",
        save_path: Optional[str] = None
    ):
        """
        Plot per-joint error as heatmap.

        Args:
            pred: (21, 3) predicted pose
            target: (21, 3) target pose
            title: Plot title
            save_path: Path to save figure
        """
        # Compute per-joint errors
        errors = np.linalg.norm(pred - target, axis=1)

        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot bar chart
        x = np.arange(21)
        bars = ax.bar(x, errors, color='steelblue', alpha=0.7)

        # Color bars by error magnitude
        max_error = errors.max()
        for i, (bar, error) in enumerate(zip(bars, errors)):
            if error > max_error * 0.7:
                bar.set_color('red')
            elif error > max_error * 0.4:
                bar.set_color('orange')

        # Set labels
        ax.set_xlabel('Landmark Index')
        ax.set_ylabel('Error (mm)')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(HandPoseVisualizer.LANDMARK_NAMES, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)

        # Add mean error line
        mean_error = errors.mean()
        ax.axhline(mean_error, color='red', linestyle='--', label=f'Mean: {mean_error:.2f}mm')
        ax.legend()

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved error heatmap to {save_path}")

        plt.show()


class TrainingVisualizer:
    """Visualize training progress."""

    @staticmethod
    def plot_training_curves(
        train_losses: List[float],
        val_losses: List[float],
        save_path: Optional[str] = None
    ):
        """
        Plot training and validation loss curves.

        Args:
            train_losses: List of training losses
            val_losses: List of validation losses
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        epochs = np.arange(1, len(train_losses) + 1)

        ax.plot(epochs, train_losses, label='Training Loss', linewidth=2)
        ax.plot(epochs, val_losses, label='Validation Loss', linewidth=2)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training Progress')
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved training curves to {save_path}")

        plt.show()

    @staticmethod
    def plot_metrics_comparison(
        metrics: dict,
        save_path: Optional[str] = None
    ):
        """
        Plot comparison of metrics across seals.

        Args:
            metrics: Dictionary with per-seal metrics
            save_path: Path to save figure
        """
        if 'per_seal' not in metrics:
            print("No per-seal metrics found")
            return

        per_seal = metrics['per_seal']
        seal_names = list(per_seal.keys())
        mpjpe_values = [per_seal[s]['mpjpe'] for s in seal_names]
        angle_errors = [per_seal[s]['angle_error'] for s in seal_names]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # MPJPE comparison
        x = np.arange(len(seal_names))
        ax1.bar(x, mpjpe_values, color='steelblue', alpha=0.7)
        ax1.set_xlabel('Seal')
        ax1.set_ylabel('MPJPE (mm)')
        ax1.set_title('Position Error by Seal')
        ax1.set_xticks(x)
        ax1.set_xticklabels(seal_names)
        ax1.grid(axis='y', alpha=0.3)

        # Angle error comparison
        ax2.bar(x, angle_errors, color='coral', alpha=0.7)
        ax2.set_xlabel('Seal')
        ax2.set_ylabel('Angle Error (degrees)')
        ax2.set_title('Joint Angle Error by Seal')
        ax2.set_xticks(x)
        ax2.set_xticklabels(seal_names)
        ax2.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved metrics comparison to {save_path}")

        plt.show()


def create_video_from_sequence(
    poses: List[np.ndarray],
    seal_names: List[str],
    output_path: str,
    fps: int = 2,
    hold_frames: int = 30
):
    """
    Create video from pose sequence.

    Args:
        poses: List of (21, 3) poses
        seal_names: List of seal names
        output_path: Output video path
        fps: Frames per second
        hold_frames: Frames to hold each pose
    """
    import tempfile
    import shutil

    # Create temporary directory for frames
    temp_dir = tempfile.mkdtemp()

    try:
        frame_idx = 0

        for pose, seal_name in zip(poses, seal_names):
            # Create figure
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')

            HandPoseVisualizer.plot_3d_pose(
                pose,
                title=f"Seal: {seal_name}",
                ax=ax
            )

            # Save frames
            for _ in range(hold_frames):
                frame_path = f"{temp_dir}/frame_{frame_idx:04d}.png"
                plt.savefig(frame_path, dpi=100, bbox_inches='tight')
                frame_idx += 1

            plt.close(fig)

        # Create video using ffmpeg
        import subprocess
        cmd = f"ffmpeg -r {fps} -i {temp_dir}/frame_%04d.png -c:v libx264 -pix_fmt yuv420p {output_path}"
        subprocess.run(cmd, shell=True, check=True)

        print(f"Video saved to {output_path}")

    finally:
        # Cleanup
        shutil.rmtree(temp_dir)


if __name__ == '__main__':
    # Example usage
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

    # Create sample pose
    landmarks = np.random.randn(21, 3) * 50

    # Visualize
    visualizer = HandPoseVisualizer()
    visualizer.plot_3d_pose(landmarks, title="Sample Pose", show_labels=True)
