"""
Coordinate Transformation Module

Handles transformation from camera space to robot base frame,
including normalization and scaling.
"""

import numpy as np
from typing import Optional


class CoordinateTransformer:
    """
    Transform hand landmarks from camera space to robot base frame.

    Handles coordinate system alignment, hand orientation normalization,
    and scaling from human hand to robot hand dimensions.
    """

    def __init__(self, T_cam_to_robot: np.ndarray, scale_factor: float):
        """
        Initialize coordinate transformer.

        Args:
            T_cam_to_robot: 4x4 homogeneous transformation matrix from camera to robot
            scale_factor: Scale factor from human hand to robot hand (typically 0.6-0.8)
        """
        self.T_cam_to_robot = T_cam_to_robot
        self.scale_factor = scale_factor

    def transform_to_robot_frame(self, landmarks_world: np.ndarray) -> np.ndarray:
        """
        Transform landmarks from world/camera frame to robot base frame.

        Args:
            landmarks_world: (21, 3) array of 3D landmarks in world coordinates

        Returns:
            landmarks_robot: (21, 3) array in robot base frame
        """
        # Convert to homogeneous coordinates
        landmarks_homo = np.hstack([landmarks_world, np.ones((21, 1))])

        # Apply transformation
        landmarks_robot_homo = (self.T_cam_to_robot @ landmarks_homo.T).T

        # Convert back to 3D
        landmarks_robot = landmarks_robot_homo[:, :3]

        # Apply scaling
        landmarks_robot = landmarks_robot * self.scale_factor

        return landmarks_robot

    def normalize_hand_orientation(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize hand to canonical orientation using anatomical landmarks.

        Computes hand coordinate frame from wrist and MCP joints, then
        transforms all landmarks to this canonical frame.

        Args:
            landmarks: (21, 3) array of 3D landmarks

        Returns:
            landmarks_normalized: (21, 3) array in canonical orientation
        """
        # Define anatomical landmarks
        wrist = landmarks[0]          # WRIST
        index_mcp = landmarks[5]      # INDEX_MCP
        pinky_mcp = landmarks[17]     # PINKY_MCP
        middle_mcp = landmarks[9]     # MIDDLE_MCP

        # Compute hand coordinate frame
        # X-axis: across palm (index to pinky)
        x_axis = pinky_mcp - index_mcp
        x_axis = x_axis / np.linalg.norm(x_axis)

        # Temporary Z-axis: along middle finger
        z_axis_temp = middle_mcp - wrist
        z_axis_temp = z_axis_temp / np.linalg.norm(z_axis_temp)

        # Y-axis: palm normal (perpendicular to X and Z)
        y_axis = np.cross(z_axis_temp, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)

        # Recompute Z-axis for orthogonality
        z_axis = np.cross(x_axis, y_axis)
        z_axis = z_axis / np.linalg.norm(z_axis)

        # Build rotation matrix (hand frame to world frame)
        R_hand = np.column_stack([x_axis, y_axis, z_axis])

        # Transform all landmarks to canonical frame
        # First center at wrist
        landmarks_centered = landmarks - wrist

        # Then rotate to canonical orientation
        landmarks_canonical = landmarks_centered @ R_hand.T

        return landmarks_canonical

    def compute_palm_normal(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Compute palm normal vector.

        Args:
            landmarks: (21, 3) array of 3D landmarks

        Returns:
            normal: (3,) unit vector perpendicular to palm
        """
        wrist = landmarks[0]
        index_mcp = landmarks[5]
        pinky_mcp = landmarks[17]

        # Two vectors in palm plane
        v1 = index_mcp - wrist
        v2 = pinky_mcp - wrist

        # Normal via cross product
        normal = np.cross(v1, v2)
        normal = normal / np.linalg.norm(normal)

        return normal

    def denormalize_landmarks(self, landmarks_canonical: np.ndarray,
                             wrist_position: np.ndarray,
                             R_hand: np.ndarray) -> np.ndarray:
        """
        Convert landmarks back from canonical frame to world frame.

        Args:
            landmarks_canonical: (21, 3) array in canonical frame
            wrist_position: (3,) wrist position in world frame
            R_hand: (3, 3) rotation matrix from canonical to world

        Returns:
            landmarks_world: (21, 3) array in world frame
        """
        # Rotate back to world frame
        landmarks_world = landmarks_canonical @ R_hand

        # Translate back to wrist position
        landmarks_world = landmarks_world + wrist_position

        return landmarks_world


class TemporalFilter:
    """
    Temporal filtering for smooth hand tracking.

    Implements exponential moving average and optional Kalman filtering
    to reduce jitter and noise in landmark positions.
    """

    def __init__(self, alpha: float = 0.3, use_kalman: bool = False):
        """
        Initialize temporal filter.

        Args:
            alpha: Smoothing factor for exponential moving average (0-1)
                  0 = no smoothing, 1 = no history
            use_kalman: Whether to use Kalman filter (not yet implemented)
        """
        self.alpha = alpha
        self.use_kalman = use_kalman
        self.previous_landmarks = None

    def filter(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply temporal filtering to landmarks.

        Args:
            landmarks: (21, 3) array of current landmarks

        Returns:
            filtered_landmarks: (21, 3) smoothed landmarks
        """
        if self.previous_landmarks is None:
            # First frame, no filtering
            self.previous_landmarks = landmarks.copy()
            return landmarks

        # Exponential moving average
        filtered = self.alpha * landmarks + (1 - self.alpha) * self.previous_landmarks

        # Update history
        self.previous_landmarks = filtered.copy()

        return filtered

    def reset(self):
        """Reset filter state."""
        self.previous_landmarks = None


def create_identity_transform() -> np.ndarray:
    """
    Create identity transformation matrix.

    Returns:
        T: 4x4 identity matrix
    """
    return np.eye(4)


def create_transform_matrix(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """
    Create 4x4 homogeneous transformation matrix.

    Args:
        rotation: 3x3 rotation matrix
        translation: (3,) translation vector

    Returns:
        T: 4x4 transformation matrix
    """
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def decompose_transform_matrix(T: np.ndarray) -> tuple:
    """
    Decompose transformation matrix into rotation and translation.

    Args:
        T: 4x4 transformation matrix

    Returns:
        rotation: 3x3 rotation matrix
        translation: (3,) translation vector
    """
    rotation = T[:3, :3]
    translation = T[:3, 3]
    return rotation, translation
