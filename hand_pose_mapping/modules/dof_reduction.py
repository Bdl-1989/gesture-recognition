"""
DoF Reduction Module

Converts 16 joint angles to 7 DoF compact representation for aero-hand control.
Includes temporal smoothing and joint limit enforcement.
"""

import numpy as np
from typing import Optional


class DoFReducer:
    """
    Reduce 16 joint angles to 7 DoF compact representation.

    The aero-hand-open uses a 7 DoF control scheme:
    - Thumb: 3 DoF (CMC_ABD, CMC_FLEX, combined MCP+IP)
    - Each finger: 1 DoF (combined MCP+PIP+DIP)
    """

    def __init__(self, smoothing_alpha: float = 0.3):
        """
        Initialize DoF reducer.

        Args:
            smoothing_alpha: Smoothing factor for temporal filtering (0-1)
                           0 = maximum smoothing, 1 = no smoothing
        """
        self.smoothing_alpha = smoothing_alpha
        self.previous_7dof = None

    def reduce_to_7dof(self, joint_angles_16: np.ndarray) -> np.ndarray:
        """
        Convert 16 joint angles to 7 DoF compact representation.

        Args:
            joint_angles_16: (16,) array of joint angles
                [0-3]: Thumb (CMC_ABD, CMC_FLEX, MCP, IP)
                [4-6]: Index (MCP, PIP, DIP)
                [7-9]: Middle (MCP, PIP, DIP)
                [10-12]: Ring (MCP, PIP, DIP)
                [13-15]: Pinky (MCP, PIP, DIP)

        Returns:
            joint_angles_7dof: (7,) array
                [0]: Thumb CMC_ABD
                [1]: Thumb CMC_FLEX
                [2]: Thumb flexion (combined MCP+IP)
                [3]: Index flexion (combined MCP+PIP+DIP)
                [4]: Middle flexion (combined MCP+PIP+DIP)
                [5]: Ring flexion (combined MCP+PIP+DIP)
                [6]: Pinky flexion (combined MCP+PIP+DIP)
        """
        joint_angles_7dof = np.zeros(7)

        # Thumb: Keep CMC_ABD and CMC_FLEX, average MCP+IP
        joint_angles_7dof[0] = joint_angles_16[0]  # CMC_ABD
        joint_angles_7dof[1] = joint_angles_16[1]  # CMC_FLEX
        joint_angles_7dof[2] = np.mean(joint_angles_16[2:4])  # Average MCP+IP

        # Fingers: Average MCP+PIP+DIP for each finger
        # Index
        joint_angles_7dof[3] = np.mean(joint_angles_16[4:7])
        # Middle
        joint_angles_7dof[4] = np.mean(joint_angles_16[7:10])
        # Ring
        joint_angles_7dof[5] = np.mean(joint_angles_16[10:13])
        # Pinky
        joint_angles_7dof[6] = np.mean(joint_angles_16[13:16])

        return joint_angles_7dof

    def reduce_to_7dof_weighted(self, joint_angles_16: np.ndarray) -> np.ndarray:
        """
        Convert 16 joints to 7 DoF using weighted averaging based on tendon coupling.

        Uses mechanical coupling ratios from aero-hand:
        - MCP: 12.4912 mm/rad
        - PIP: 7.3211 mm/rad
        - DIP: 9.0000 mm/rad

        Args:
            joint_angles_16: (16,) array of joint angles in degrees

        Returns:
            joint_angles_7dof: (7,) array in degrees
        """
        joint_angles_7dof = np.zeros(7)

        # Thumb: Keep CMC_ABD and CMC_FLEX, weighted average for MCP+IP
        joint_angles_7dof[0] = joint_angles_16[0]  # CMC_ABD
        joint_angles_7dof[1] = joint_angles_16[1]  # CMC_FLEX

        # Thumb MCP+IP weighted average (equal weights for simplicity)
        joint_angles_7dof[2] = 0.5 * joint_angles_16[2] + 0.5 * joint_angles_16[3]

        # Finger coupling weights (normalized from tendon coupling ratios)
        mcp_weight = 12.4912
        pip_weight = 7.3211
        dip_weight = 9.0000
        total_weight = mcp_weight + pip_weight + dip_weight

        w_mcp = mcp_weight / total_weight
        w_pip = pip_weight / total_weight
        w_dip = dip_weight / total_weight

        # Apply weighted averaging for each finger
        for i, finger_idx in enumerate([4, 7, 10, 13]):  # Index, Middle, Ring, Pinky
            mcp = joint_angles_16[finger_idx]
            pip = joint_angles_16[finger_idx + 1]
            dip = joint_angles_16[finger_idx + 2]

            joint_angles_7dof[3 + i] = w_mcp * mcp + w_pip * pip + w_dip * dip

        return joint_angles_7dof

    def apply_joint_limits(self, joint_angles_7dof: np.ndarray) -> np.ndarray:
        """
        Clamp 7 DoF joint angles to aero-hand limits.

        Args:
            joint_angles_7dof: (7,) array of joint angles

        Returns:
            clamped_angles: (7,) array with limits applied
        """
        # Define limits for 7 DoF representation
        limits = [
            (0, 100),  # Thumb CMC_ABD
            (0, 55),   # Thumb CMC_FLEX
            (0, 90),   # Thumb flexion
            (0, 90),   # Index flexion
            (0, 90),   # Middle flexion
            (0, 90),   # Ring flexion
            (0, 90),   # Pinky flexion
        ]

        clamped_angles = joint_angles_7dof.copy()
        for i, (min_val, max_val) in enumerate(limits):
            clamped_angles[i] = np.clip(joint_angles_7dof[i], min_val, max_val)

        return clamped_angles

    def apply_temporal_smoothing(self, joint_angles_7dof: np.ndarray) -> np.ndarray:
        """
        Apply exponential moving average for temporal smoothing.

        Args:
            joint_angles_7dof: (7,) array of current joint angles

        Returns:
            smoothed_angles: (7,) array of smoothed joint angles
        """
        if self.previous_7dof is None:
            # First frame, no smoothing
            self.previous_7dof = joint_angles_7dof.copy()
            return joint_angles_7dof

        # Exponential moving average
        smoothed = (self.smoothing_alpha * joint_angles_7dof +
                   (1 - self.smoothing_alpha) * self.previous_7dof)

        # Update history
        self.previous_7dof = smoothed.copy()

        return smoothed

    def reset_smoothing(self):
        """Reset temporal smoothing state."""
        self.previous_7dof = None

    def expand_to_16dof(self, joint_angles_7dof: np.ndarray) -> np.ndarray:
        """
        Expand 7 DoF back to 16 joint representation (approximate).

        This is useful for visualization or analysis. Note that this is
        an approximation since information is lost in the reduction.

        Args:
            joint_angles_7dof: (7,) array

        Returns:
            joint_angles_16: (16,) array (approximate)
        """
        joint_angles_16 = np.zeros(16)

        # Thumb
        joint_angles_16[0] = joint_angles_7dof[0]  # CMC_ABD
        joint_angles_16[1] = joint_angles_7dof[1]  # CMC_FLEX
        joint_angles_16[2] = joint_angles_7dof[2]  # MCP (use combined value)
        joint_angles_16[3] = joint_angles_7dof[2]  # IP (use combined value)

        # Fingers: Distribute combined angle across MCP, PIP, DIP
        # Use typical coupling ratios
        for i, finger_idx in enumerate([4, 7, 10, 13]):
            combined_angle = joint_angles_7dof[3 + i]

            # Distribute: MCP gets 40%, PIP gets 35%, DIP gets 25%
            joint_angles_16[finger_idx] = 0.40 * combined_angle      # MCP
            joint_angles_16[finger_idx + 1] = 0.35 * combined_angle  # PIP
            joint_angles_16[finger_idx + 2] = 0.25 * combined_angle  # DIP

        return joint_angles_16

    def get_7dof_joint_names(self) -> list:
        """
        Get list of 7 DoF joint names.

        Returns:
            joint_names: List of 7 joint names
        """
        return [
            'thumb_cmc_abd',
            'thumb_cmc_flex',
            'thumb_flexion',
            'index_flexion',
            'middle_flexion',
            'ring_flexion',
            'pinky_flexion'
        ]


class KalmanFilter:
    """
    Kalman filter for joint angle smoothing (optional advanced filtering).

    Implements a simple 1D Kalman filter for each joint angle.
    """

    def __init__(self, n_joints: int = 7, process_noise: float = 0.01,
                 measurement_noise: float = 0.1):
        """
        Initialize Kalman filter.

        Args:
            n_joints: Number of joints to filter
            process_noise: Process noise covariance (Q)
            measurement_noise: Measurement noise covariance (R)
        """
        self.n_joints = n_joints

        # State: [position, velocity] for each joint
        self.state = np.zeros((n_joints, 2))

        # State covariance
        self.P = np.eye(2) * 1.0

        # Process noise
        self.Q = np.eye(2) * process_noise

        # Measurement noise
        self.R = measurement_noise

        # State transition matrix (constant velocity model)
        self.F = np.array([[1, 1], [0, 1]])  # dt = 1

        # Measurement matrix
        self.H = np.array([[1, 0]])

    def filter(self, measurements: np.ndarray) -> np.ndarray:
        """
        Apply Kalman filtering to joint angles.

        Args:
            measurements: (n_joints,) array of measured joint angles

        Returns:
            filtered: (n_joints,) array of filtered joint angles
        """
        filtered = np.zeros(self.n_joints)

        for i in range(self.n_joints):
            # Predict
            self.state[i] = self.F @ self.state[i]
            self.P = self.F @ self.P @ self.F.T + self.Q

            # Update
            z = measurements[i]
            y = z - self.H @ self.state[i]  # Innovation
            S = self.H @ self.P @ self.H.T + self.R  # Innovation covariance
            K = self.P @ self.H.T / S  # Kalman gain

            self.state[i] = self.state[i] + K * y
            self.P = (np.eye(2) - np.outer(K, self.H)) @ self.P

            filtered[i] = self.state[i, 0]

        return filtered

    def reset(self):
        """Reset filter state."""
        self.state = np.zeros((self.n_joints, 2))
        self.P = np.eye(2) * 1.0
