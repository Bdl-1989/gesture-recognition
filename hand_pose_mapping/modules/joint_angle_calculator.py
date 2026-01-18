"""
Joint Angle Calculator Module

Converts 3D Cartesian landmarks to joint angles for robotic hand control.
"""

import numpy as np
from typing import Dict, List, Tuple


class JointAngleCalculator:
    """
    Calculate joint angles from 3D hand landmarks.

    Converts MediaPipe's 21 3D landmarks to 16 joint angles suitable
    for aero-hand-open robotic hand control.
    """

    def __init__(self):
        """Initialize joint angle calculator with anatomical constraints."""

        # Define landmark indices for each finger
        self.finger_landmarks = {
            'thumb': [0, 1, 2, 3, 4],    # WRIST, CMC, MCP, IP, TIP
            'index': [0, 5, 6, 7, 8],    # WRIST, MCP, PIP, DIP, TIP
            'middle': [0, 9, 10, 11, 12],
            'ring': [0, 13, 14, 15, 16],
            'pinky': [0, 17, 18, 19, 20]
        }

        # Define joint angle limits (degrees) based on aero-hand specifications
        self.joint_limits = {
            'thumb_cmc_abd': (0, 100),
            'thumb_cmc_flex': (0, 55),
            'thumb_mcp': (0, 90),
            'thumb_ip': (0, 90),
            'finger_mcp': (0, 90),
            'finger_pip': (0, 90),
            'finger_dip': (0, 90)
        }

    def compute_joint_angles(self, landmarks_3d: np.ndarray) -> np.ndarray:
        """
        Convert 21 3D landmarks to 16 joint angles.

        Args:
            landmarks_3d: (21, 3) array of 3D coordinates

        Returns:
            joint_angles: (16,) array of joint angles in degrees
                [0-3]: Thumb (CMC_ABD, CMC_FLEX, MCP, IP)
                [4-6]: Index (MCP_FLEX, PIP, DIP)
                [7-9]: Middle (MCP_FLEX, PIP, DIP)
                [10-12]: Ring (MCP_FLEX, PIP, DIP)
                [13-15]: Pinky (MCP_FLEX, PIP, DIP)
        """
        joint_angles = np.zeros(16)

        # Compute thumb angles (4 joints)
        thumb_angles = self._compute_thumb_angles(landmarks_3d)
        joint_angles[0:4] = thumb_angles

        # Compute finger angles (3 joints each)
        joint_idx = 4
        for finger_name in ['index', 'middle', 'ring', 'pinky']:
            finger_angles = self._compute_finger_angles(landmarks_3d, finger_name)
            joint_angles[joint_idx:joint_idx+3] = finger_angles
            joint_idx += 3

        # Apply joint limits
        joint_angles = self._apply_joint_limits(joint_angles)

        return joint_angles

    def _compute_thumb_angles(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Compute thumb joint angles (CMC_ABD, CMC_FLEX, MCP, IP).

        Args:
            landmarks: (21, 3) array of 3D landmarks

        Returns:
            thumb_angles: (4,) array [CMC_ABD, CMC_FLEX, MCP, IP] in degrees
        """
        wrist = landmarks[0]
        cmc = landmarks[1]
        mcp = landmarks[2]
        ip = landmarks[3]
        tip = landmarks[4]

        # Reference: Index MCP for abduction calculation
        index_mcp = landmarks[5]

        # Compute palm normal
        palm_normal = self._compute_palm_normal(landmarks)

        # CMC Abduction: angle between thumb and index in palm plane
        thumb_vec = cmc - wrist
        index_vec = index_mcp - wrist

        # Project vectors onto palm plane
        thumb_proj = thumb_vec - np.dot(thumb_vec, palm_normal) * palm_normal
        index_proj = index_vec - np.dot(index_vec, palm_normal) * palm_normal

        # Normalize projected vectors
        thumb_proj = thumb_proj / (np.linalg.norm(thumb_proj) + 1e-6)
        index_proj = index_proj / (np.linalg.norm(index_proj) + 1e-6)

        cmc_abd = self._angle_between_vectors(thumb_proj, index_proj)

        # CMC Flexion: out-of-plane angle
        thumb_vec_norm = thumb_vec / (np.linalg.norm(thumb_vec) + 1e-6)
        sin_flex = np.clip(np.dot(thumb_vec_norm, palm_normal), -1.0, 1.0)
        cmc_flex = np.degrees(np.arcsin(sin_flex))

        # Ensure positive flexion angle
        cmc_flex = abs(cmc_flex)

        # MCP angle
        v1 = mcp - cmc
        v2 = ip - mcp
        mcp_angle = 180 - self._angle_between_vectors(v1, v2)

        # IP angle
        v1 = ip - mcp
        v2 = tip - ip
        ip_angle = 180 - self._angle_between_vectors(v1, v2)

        return np.array([cmc_abd, cmc_flex, mcp_angle, ip_angle])

    def _compute_finger_angles(self, landmarks: np.ndarray,
                               finger_name: str) -> np.ndarray:
        """
        Compute finger joint angles (MCP_FLEX, PIP, DIP).

        Args:
            landmarks: (21, 3) array of 3D landmarks
            finger_name: Name of finger ('index', 'middle', 'ring', 'pinky')

        Returns:
            finger_angles: (3,) array [MCP_FLEX, PIP, DIP] in degrees
        """
        indices = self.finger_landmarks[finger_name]
        wrist = landmarks[indices[0]]
        mcp = landmarks[indices[1]]
        pip = landmarks[indices[2]]
        dip = landmarks[indices[3]]
        tip = landmarks[indices[4]]

        # MCP Flexion: angle from extended position
        # Reference vector: from wrist to MCP
        v_ref = mcp - wrist
        v_proximal = pip - mcp
        mcp_flex = 180 - self._angle_between_vectors(v_ref, v_proximal)

        # PIP angle
        v1 = pip - mcp
        v2 = dip - pip
        pip_angle = 180 - self._angle_between_vectors(v1, v2)

        # DIP angle
        v1 = dip - pip
        v2 = tip - dip
        dip_angle = 180 - self._angle_between_vectors(v1, v2)

        return np.array([mcp_flex, pip_angle, dip_angle])

    def _angle_between_vectors(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """
        Compute angle between two vectors in degrees.

        Args:
            v1: First vector (3,)
            v2: Second vector (3,)

        Returns:
            angle: Angle in degrees [0, 180]
        """
        # Normalize vectors
        v1_norm = v1 / (np.linalg.norm(v1) + 1e-6)
        v2_norm = v2 / (np.linalg.norm(v2) + 1e-6)

        # Compute dot product and clamp to valid range
        cos_angle = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)

        # Compute angle
        angle = np.arccos(cos_angle)

        return np.degrees(angle)

    def _compute_palm_normal(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Compute palm normal vector using wrist and MCP joints.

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
        normal = normal / (np.linalg.norm(normal) + 1e-6)

        return normal

    def _apply_joint_limits(self, joint_angles: np.ndarray) -> np.ndarray:
        """
        Clamp joint angles to anatomical and mechanical limits.

        Args:
            joint_angles: (16,) array of joint angles

        Returns:
            clamped_angles: (16,) array with limits applied
        """
        # Define limits for each joint
        limits = [
            self.joint_limits['thumb_cmc_abd'],   # 0: THUMB_CMC_ABD
            self.joint_limits['thumb_cmc_flex'],  # 1: THUMB_CMC_FLEX
            self.joint_limits['thumb_mcp'],       # 2: THUMB_MCP
            self.joint_limits['thumb_ip'],        # 3: THUMB_IP
            self.joint_limits['finger_mcp'],      # 4: INDEX_MCP_FLEX
            self.joint_limits['finger_pip'],      # 5: INDEX_PIP
            self.joint_limits['finger_dip'],      # 6: INDEX_DIP
            self.joint_limits['finger_mcp'],      # 7: MIDDLE_MCP_FLEX
            self.joint_limits['finger_pip'],      # 8: MIDDLE_PIP
            self.joint_limits['finger_dip'],      # 9: MIDDLE_DIP
            self.joint_limits['finger_mcp'],      # 10: RING_MCP_FLEX
            self.joint_limits['finger_pip'],      # 11: RING_PIP
            self.joint_limits['finger_dip'],      # 12: RING_DIP
            self.joint_limits['finger_mcp'],      # 13: PINKY_MCP_FLEX
            self.joint_limits['finger_pip'],      # 14: PINKY_PIP
            self.joint_limits['finger_dip'],      # 15: PINKY_DIP
        ]

        clamped_angles = joint_angles.copy()
        for i, (min_val, max_val) in enumerate(limits):
            clamped_angles[i] = np.clip(joint_angles[i], min_val, max_val)

        return clamped_angles

    def get_joint_names(self) -> List[str]:
        """
        Get list of joint names in order.

        Returns:
            joint_names: List of 16 joint names
        """
        return [
            'thumb_cmc_abd', 'thumb_cmc_flex', 'thumb_mcp', 'thumb_ip',
            'index_mcp_flex', 'index_pip', 'index_dip',
            'middle_mcp_flex', 'middle_pip', 'middle_dip',
            'ring_mcp_flex', 'ring_pip', 'ring_dip',
            'pinky_mcp_flex', 'pinky_pip', 'pinky_dip'
        ]
