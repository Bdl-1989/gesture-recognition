"""
Extract Hand Poses from Videos

Uses the existing stereo vision system to extract 3D hand poses from videos.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../hand_pose_mapping'))

import cv2
import numpy as np
import pickle
from typing import List, Dict, Optional
import argparse
from tqdm import tqdm

from modules.stereo_vision import StereoHandTracker
from modules.calibration import StereoCameraCalibrator


class PoseExtractor:
    """Extract hand poses from video files."""

    def __init__(self, calibration_file: str):
        """
        Args:
            calibration_file: Path to camera calibration file
        """
        # Load calibration
        self.calibration = StereoCameraCalibrator.load_calibration(calibration_file)

        # Initialize tracker (will use video files instead of cameras)
        self.tracker = None

    def extract_from_video(
        self,
        video_path: str,
        seal_name: str,
        output_file: str,
        quality_threshold: float = 0.8,
        frame_skip: int = 5
    ) -> List[Dict]:
        """
        Extract poses from a single video.

        Args:
            video_path: Path to video file
            seal_name: Name of the seal being performed
            output_file: Path to save extracted poses
            quality_threshold: Minimum quality score to keep
            frame_skip: Process every Nth frame

        Returns:
            poses: List of extracted pose dictionaries
        """
        print(f"Processing video: {video_path}")
        print(f"Seal: {seal_name}")

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        poses = []
        frame_idx = 0

        # Process frames
        pbar = tqdm(total=total_frames // frame_skip, desc="Extracting poses")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Skip frames
            if frame_idx % frame_skip != 0:
                frame_idx += 1
                continue

            # Detect hand in frame
            landmarks_2d, quality = self._detect_hand_2d(frame)

            if landmarks_2d is not None and quality >= quality_threshold:
                # For single camera, we can't triangulate to 3D
                # Instead, save 2D landmarks and depth estimation
                # Or use monocular 3D estimation

                # For now, create pseudo-3D by assuming fixed depth
                landmarks_3d = self._estimate_3d_from_2d(landmarks_2d, frame.shape)

                poses.append({
                    'seal_name': seal_name,
                    'landmarks_3d': landmarks_3d,
                    'landmarks_2d': landmarks_2d,
                    'quality_score': quality,
                    'timestamp': frame_idx / fps,
                    'frame_idx': frame_idx,
                    'metadata': {
                        'video_path': video_path,
                        'frame_shape': frame.shape
                    }
                })

            frame_idx += 1
            pbar.update(1)

        pbar.close()
        cap.release()

        print(f"Extracted {len(poses)} poses from {total_frames} frames")

        # Save poses
        if len(poses) > 0:
            with open(output_file, 'wb') as f:
                pickle.dump(poses, f)
            print(f"Saved to: {output_file}")

        return poses

    def _detect_hand_2d(self, frame: np.ndarray) -> tuple:
        """
        Detect 2D hand landmarks in frame.

        Args:
            frame: Input frame

        Returns:
            landmarks_2d: (21, 2) array or None
            quality: Quality score [0, 1]
        """
        import mediapipe as mp

        # Initialize MediaPipe if needed
        if not hasattr(self, 'mp_hands'):
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=0.5
            )

        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect
        results = self.hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            # Extract landmarks
            h, w = frame.shape[:2]
            landmarks_2d = np.array([
                [lm.x * w, lm.y * h]
                for lm in hand_landmarks.landmark
            ])

            # Compute quality score (based on visibility)
            quality = np.mean([lm.visibility for lm in hand_landmarks.landmark])

            return landmarks_2d, quality

        return None, 0.0

    def _estimate_3d_from_2d(
        self,
        landmarks_2d: np.ndarray,
        frame_shape: tuple,
        assumed_depth: float = 500.0
    ) -> np.ndarray:
        """
        Estimate 3D landmarks from 2D using assumed depth.

        This is a simplified approach. For better results, use:
        - Stereo vision (dual cameras)
        - Monocular depth estimation networks
        - Hand pose estimation networks (MediaPipe 3D)

        Args:
            landmarks_2d: (21, 2) 2D landmarks in pixels
            frame_shape: (H, W, C) frame shape
            assumed_depth: Assumed depth in mm

        Returns:
            landmarks_3d: (21, 3) estimated 3D landmarks in mm
        """
        h, w = frame_shape[:2]

        # Simple perspective projection
        # Assume camera at center with focal length = width
        focal_length = w

        landmarks_3d = np.zeros((21, 3))

        for i, (x, y) in enumerate(landmarks_2d):
            # Center coordinates
            x_centered = x - w / 2
            y_centered = y - h / 2

            # Project to 3D
            landmarks_3d[i, 0] = x_centered * assumed_depth / focal_length
            landmarks_3d[i, 1] = y_centered * assumed_depth / focal_length
            landmarks_3d[i, 2] = assumed_depth

        return landmarks_3d

    def extract_from_directory(
        self,
        video_dir: str,
        output_dir: str,
        seal_mapping: Dict[str, str],
        **kwargs
    ):
        """
        Extract poses from all videos in directory.

        Args:
            video_dir: Directory containing videos
            output_dir: Directory to save extracted poses
            seal_mapping: Dict mapping video filename to seal name
            **kwargs: Additional arguments for extract_from_video
        """
        os.makedirs(output_dir, exist_ok=True)

        # Process each video
        for video_file in os.listdir(video_dir):
            if not video_file.endswith(('.mp4', '.avi', '.mov', '.mkv')):
                continue

            video_path = os.path.join(video_dir, video_file)

            # Get seal name from mapping
            seal_name = seal_mapping.get(video_file, 'unknown')

            # Output file
            output_file = os.path.join(
                output_dir,
                f"{seal_name}_{os.path.splitext(video_file)[0]}.pkl"
            )

            # Extract
            try:
                self.extract_from_video(
                    video_path,
                    seal_name,
                    output_file,
                    **kwargs
                )
            except Exception as e:
                print(f"Error processing {video_file}: {e}")
                continue


def merge_pose_files(input_dir: str, output_dir: str):
    """
    Merge individual pose files by seal name.

    Args:
        input_dir: Directory with individual pose files
        output_dir: Directory to save merged files
    """
    os.makedirs(output_dir, exist_ok=True)

    # Group by seal name
    seal_poses = {}

    for filename in os.listdir(input_dir):
        if not filename.endswith('.pkl'):
            continue

        filepath = os.path.join(input_dir, filename)

        with open(filepath, 'rb') as f:
            poses = pickle.load(f)

        # Group by seal name
        for pose in poses:
            seal_name = pose['seal_name']
            if seal_name not in seal_poses:
                seal_poses[seal_name] = []
            seal_poses[seal_name].append(pose)

    # Save merged files
    for seal_name, poses in seal_poses.items():
        output_file = os.path.join(output_dir, f"{seal_name}.pkl")

        with open(output_file, 'wb') as f:
            pickle.dump(poses, f)

        print(f"Saved {len(poses)} poses for seal '{seal_name}' to {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Extract hand poses from videos')
    parser.add_argument('--video', type=str, help='Path to video file')
    parser.add_argument('--video_dir', type=str, help='Directory containing videos')
    parser.add_argument('--seal_name', type=str, help='Name of the seal')
    parser.add_argument('--output', type=str, required=True, help='Output file or directory')
    parser.add_argument('--calibration', type=str,
                       default='../../hand_pose_mapping/config/camera_calibration.yaml',
                       help='Camera calibration file')
    parser.add_argument('--quality_threshold', type=float, default=0.8,
                       help='Minimum quality threshold')
    parser.add_argument('--frame_skip', type=int, default=5,
                       help='Process every Nth frame')
    parser.add_argument('--merge', action='store_true',
                       help='Merge pose files by seal name')

    args = parser.parse_args()

    if args.merge:
        # Merge mode
        merge_pose_files(args.video_dir, args.output)
        return

    # Extract mode
    extractor = PoseExtractor(args.calibration)

    if args.video:
        # Single video
        extractor.extract_from_video(
            args.video,
            args.seal_name,
            args.output,
            quality_threshold=args.quality_threshold,
            frame_skip=args.frame_skip
        )
    elif args.video_dir:
        # Directory of videos
        # Create seal mapping from filenames
        # Expected format: seal_name_*.mp4
        seal_mapping = {}
        for filename in os.listdir(args.video_dir):
            if filename.endswith(('.mp4', '.avi', '.mov', '.mkv')):
                # Extract seal name from filename
                seal_name = filename.split('_')[0]
                seal_mapping[filename] = seal_name

        extractor.extract_from_directory(
            args.video_dir,
            args.output,
            seal_mapping,
            quality_threshold=args.quality_threshold,
            frame_skip=args.frame_skip
        )
    else:
        print("Error: Must specify --video or --video_dir")
        return


if __name__ == '__main__':
    main()
