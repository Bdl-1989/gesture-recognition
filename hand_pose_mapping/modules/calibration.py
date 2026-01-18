"""
Calibration Module

Utilities for camera calibration and hand-robot alignment.
"""

import cv2
import numpy as np
import yaml
from typing import List, Tuple, Dict, Optional
import glob


class StereoCameraCalibrator:
    """
    Calibrate stereo camera pair using checkerboard pattern.
    """

    def __init__(self, checkerboard_size: Tuple[int, int] = (9, 6),
                 square_size: float = 25.0):
        """
        Initialize calibrator.

        Args:
            checkerboard_size: (width, height) number of inner corners
            square_size: Size of checkerboard square in mm
        """
        self.checkerboard_size = checkerboard_size
        self.square_size = square_size

        # Prepare object points
        self.objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3),
                            np.float32)
        self.objp[:, :2] = np.mgrid[0:checkerboard_size[0],
                                     0:checkerboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size

    def calibrate_single_camera(self, image_paths: List[str]) -> Tuple:
        """
        Calibrate a single camera.

        Args:
            image_paths: List of paths to calibration images

        Returns:
            camera_matrix: 3x3 intrinsic matrix
            dist_coeffs: Distortion coefficients
            rvecs: Rotation vectors
            tvecs: Translation vectors
        """
        objpoints = []  # 3D points in real world space
        imgpoints = []  # 2D points in image plane

        for image_path in image_paths:
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # Find checkerboard corners
            ret, corners = cv2.findChessboardCorners(
                gray, self.checkerboard_size, None
            )

            if ret:
                objpoints.append(self.objp)

                # Refine corner positions
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                           30, 0.001)
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                           criteria)
                imgpoints.append(corners2)

        # Calibrate camera
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            objpoints, imgpoints, gray.shape[::-1], None, None
        )

        return camera_matrix, dist_coeffs, rvecs, tvecs

    def calibrate_stereo(self, left_images: List[str],
                        right_images: List[str]) -> Dict:
        """
        Calibrate stereo camera pair.

        Args:
            left_images: List of paths to left camera images
            right_images: List of paths to right camera images

        Returns:
            calibration_data: Dictionary with calibration parameters
        """
        # Calibrate individual cameras
        print("Calibrating left camera...")
        camera1_matrix, camera1_dist, _, _ = self.calibrate_single_camera(
            left_images
        )

        print("Calibrating right camera...")
        camera2_matrix, camera2_dist, _, _ = self.calibrate_single_camera(
            right_images
        )

        # Find corresponding points in stereo pairs
        objpoints = []
        imgpoints_left = []
        imgpoints_right = []

        for left_path, right_path in zip(left_images, right_images):
            img_left = cv2.imread(left_path)
            img_right = cv2.imread(right_path)

            gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
            gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

            # Find corners in both images
            ret_left, corners_left = cv2.findChessboardCorners(
                gray_left, self.checkerboard_size, None
            )
            ret_right, corners_right = cv2.findChessboardCorners(
                gray_right, self.checkerboard_size, None
            )

            if ret_left and ret_right:
                objpoints.append(self.objp)

                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                           30, 0.001)
                corners_left = cv2.cornerSubPix(gray_left, corners_left,
                                               (11, 11), (-1, -1), criteria)
                corners_right = cv2.cornerSubPix(gray_right, corners_right,
                                                (11, 11), (-1, -1), criteria)

                imgpoints_left.append(corners_left)
                imgpoints_right.append(corners_right)

        # Stereo calibration
        print("Performing stereo calibration...")
        image_size = gray_left.shape[::-1]

        ret, camera1_matrix, camera1_dist, camera2_matrix, camera2_dist, R, T, E, F = cv2.stereoCalibrate(
            objpoints, imgpoints_left, imgpoints_right,
            camera1_matrix, camera1_dist,
            camera2_matrix, camera2_dist,
            image_size,
            flags=cv2.CALIB_FIX_INTRINSIC
        )

        # Stereo rectification
        print("Computing stereo rectification...")
        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            camera1_matrix, camera1_dist,
            camera2_matrix, camera2_dist,
            image_size, R, T
        )

        calibration_data = {
            'camera1_matrix': camera1_matrix,
            'camera1_dist': camera1_dist,
            'camera2_matrix': camera2_matrix,
            'camera2_dist': camera2_dist,
            'R': R,
            'T': T,
            'E': E,
            'F': F,
            'R1': R1,
            'R2': R2,
            'P1': P1,
            'P2': P2,
            'Q': Q,
            'image_size': image_size,
            'reprojection_error': ret
        }

        return calibration_data

    def save_calibration(self, calibration_data: Dict, filename: str):
        """
        Save calibration data to YAML file.

        Args:
            calibration_data: Calibration parameters
            filename: Output filename
        """
        # Convert numpy arrays to lists for YAML serialization
        yaml_data = {}
        for key, value in calibration_data.items():
            if isinstance(value, np.ndarray):
                yaml_data[key] = value.tolist()
            else:
                yaml_data[key] = value

        with open(filename, 'w') as f:
            yaml.dump(yaml_data, f)

        print(f"Calibration saved to {filename}")

    @staticmethod
    def load_calibration(filename: str) -> Dict:
        """
        Load calibration data from YAML file.

        Args:
            filename: Input filename

        Returns:
            calibration_data: Dictionary with numpy arrays
        """
        with open(filename, 'r') as f:
            yaml_data = yaml.safe_load(f)

        # Convert lists back to numpy arrays
        calibration_data = {}
        for key, value in yaml_data.items():
            if isinstance(value, list):
                calibration_data[key] = np.array(value)
            else:
                calibration_data[key] = value

        return calibration_data


class HandRobotCalibrator:
    """
    Calibrate transformation from hand coordinate system to robot base.
    """

    def __init__(self):
        """Initialize hand-robot calibrator."""
        self.calibration_poses = []

    def add_calibration_pose(self, hand_landmarks: np.ndarray,
                            robot_joint_angles: np.ndarray):
        """
        Add a calibration pose pair.

        Args:
            hand_landmarks: (21, 3) array of 3D hand landmarks
            robot_joint_angles: (7,) or (16,) array of robot joint angles
        """
        self.calibration_poses.append({
            'hand_landmarks': hand_landmarks.copy(),
            'robot_joint_angles': robot_joint_angles.copy()
        })

    def compute_scale_factor(self) -> float:
        """
        Compute scale factor from human hand to robot hand.

        Uses fingertip distances to estimate scale.

        Returns:
            scale_factor: Ratio of robot hand size to human hand size
        """
        if len(self.calibration_poses) == 0:
            return 0.7  # Default scale factor

        human_spans = []
        robot_spans = []

        for pose in self.calibration_poses:
            landmarks = pose['hand_landmarks']

            # Compute human hand span (thumb tip to pinky tip)
            thumb_tip = landmarks[4]
            pinky_tip = landmarks[20]
            human_span = np.linalg.norm(thumb_tip - pinky_tip)
            human_spans.append(human_span)

            # For robot span, we would need forward kinematics
            # For now, use a typical robot hand span
            robot_span = 120.0  # mm (typical for aero-hand)
            robot_spans.append(robot_span)

        # Compute average scale factor
        scale_factor = np.mean(robot_spans) / np.mean(human_spans)

        return scale_factor

    def compute_transformation(self) -> Tuple[np.ndarray, float]:
        """
        Compute optimal transformation from hand to robot frame.

        Uses Procrustes analysis to find best-fit transformation.

        Returns:
            T_hand_to_robot: 4x4 transformation matrix
            scale_factor: Scale factor
        """
        if len(self.calibration_poses) < 3:
            print("Warning: Need at least 3 calibration poses")
            return np.eye(4), 0.7

        # Extract fingertip landmarks from all poses
        hand_points = []
        robot_points = []

        fingertip_indices = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky

        for pose in self.calibration_poses:
            landmarks = pose['hand_landmarks']
            hand_points.extend(landmarks[fingertip_indices])

            # For robot points, we would need forward kinematics
            # This is a placeholder - in practice, you'd compute actual positions
            robot_points.extend(landmarks[fingertip_indices] * 0.7)

        hand_points = np.array(hand_points)
        robot_points = np.array(robot_points)

        # Compute transformation using Umeyama algorithm
        T, scale = self._umeyama_alignment(hand_points, robot_points)

        return T, scale

    def _umeyama_alignment(self, src: np.ndarray, dst: np.ndarray) -> Tuple:
        """
        Compute optimal transformation using Umeyama algorithm.

        Args:
            src: (N, 3) source points
            dst: (N, 3) destination points

        Returns:
            T: 4x4 transformation matrix
            scale: Scale factor
        """
        # Center the points
        src_mean = np.mean(src, axis=0)
        dst_mean = np.mean(dst, axis=0)

        src_centered = src - src_mean
        dst_centered = dst - dst_mean

        # Compute scale
        src_scale = np.sqrt(np.sum(src_centered ** 2) / len(src))
        dst_scale = np.sqrt(np.sum(dst_centered ** 2) / len(dst))
        scale = dst_scale / src_scale

        # Compute rotation using SVD
        H = src_centered.T @ dst_centered
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        # Ensure proper rotation (det(R) = 1)
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        # Compute translation
        t = dst_mean - scale * R @ src_mean

        # Build transformation matrix
        T = np.eye(4)
        T[:3, :3] = scale * R
        T[:3, 3] = t

        return T, scale

    def save_calibration(self, filename: str):
        """
        Save hand-robot calibration to file.

        Args:
            filename: Output filename
        """
        T, scale = self.compute_transformation()

        calibration_data = {
            'T_hand_to_robot': T.tolist(),
            'scale_factor': float(scale),
            'num_poses': len(self.calibration_poses)
        }

        with open(filename, 'w') as f:
            yaml.dump(calibration_data, f)

        print(f"Hand-robot calibration saved to {filename}")

    @staticmethod
    def load_calibration(filename: str) -> Dict:
        """
        Load hand-robot calibration from file.

        Args:
            filename: Input filename

        Returns:
            calibration_data: Dictionary with transformation and scale
        """
        with open(filename, 'r') as f:
            yaml_data = yaml.safe_load(f)

        calibration_data = {
            'T_hand_to_robot': np.array(yaml_data['T_hand_to_robot']),
            'scale_factor': yaml_data['scale_factor']
        }

        return calibration_data
