"""
Stereo Vision Module

Handles dual camera capture, MediaPipe 2D detection, and 3D triangulation.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Tuple


class StereoHandTracker:
    """
    Stereo hand tracker using dual cameras and MediaPipe.

    Captures frames from two cameras, detects 2D hand landmarks using MediaPipe,
    and triangulates to 3D world coordinates.
    """

    def __init__(self, calibration_data: dict, camera_ids: Tuple[int, int] = (0, 1)):
        """
        Initialize stereo hand tracker.

        Args:
            calibration_data: Dictionary containing stereo calibration parameters
                - 'R': Rotation matrix between cameras (3x3)
                - 'T': Translation vector between cameras (3x1)
                - 'P1': Projection matrix for camera 1 (3x4)
                - 'P2': Projection matrix for camera 2 (3x4)
                - 'camera1_matrix': Intrinsic matrix for camera 1 (3x3)
                - 'camera2_matrix': Intrinsic matrix for camera 2 (3x3)
            camera_ids: Tuple of (left_camera_id, right_camera_id)
        """
        self.calibration = calibration_data
        self.camera_ids = camera_ids

        # Initialize cameras
        self.cap_left = cv2.VideoCapture(camera_ids[0])
        self.cap_right = cv2.VideoCapture(camera_ids[1])

        # Set camera resolution
        for cap in [self.cap_left, self.cap_right]:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

        # Initialize MediaPipe Hand detector
        self.mp_hands = mp.solutions.hands
        self.hands_left = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.hands_right = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def capture_and_detect(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray],
                                          Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Capture frames from both cameras and detect 2D hand landmarks.

        Returns:
            Tuple of (landmarks_2d_left, landmarks_2d_right, frame_left, frame_right)
            - landmarks_2d_left: (21, 2) array of 2D landmarks from left camera
            - landmarks_2d_right: (21, 2) array of 2D landmarks from right camera
            - frame_left: BGR image from left camera
            - frame_right: BGR image from right camera
            Returns (None, None, None, None) if capture or detection fails
        """
        # Capture frames
        ret_left, frame_left = self.cap_left.read()
        ret_right, frame_right = self.cap_right.read()

        if not ret_left or not ret_right:
            return None, None, None, None

        # Convert to RGB for MediaPipe
        rgb_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2RGB)
        rgb_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2RGB)

        # Process with MediaPipe
        results_left = self.hands_left.process(rgb_left)
        results_right = self.hands_right.process(rgb_right)

        # Extract landmarks
        landmarks_2d_left = None
        landmarks_2d_right = None

        if results_left.multi_hand_landmarks:
            hand_landmarks = results_left.multi_hand_landmarks[0]
            h, w = frame_left.shape[:2]
            landmarks_2d_left = np.array([
                [lm.x * w, lm.y * h] for lm in hand_landmarks.landmark
            ])

        if results_right.multi_hand_landmarks:
            hand_landmarks = results_right.multi_hand_landmarks[0]
            h, w = frame_right.shape[:2]
            landmarks_2d_right = np.array([
                [lm.x * w, lm.y * h] for lm in hand_landmarks.landmark
            ])

        return landmarks_2d_left, landmarks_2d_right, frame_left, frame_right

    def triangulate_3d(self, landmarks_2d_left: np.ndarray,
                       landmarks_2d_right: np.ndarray) -> np.ndarray:
        """
        Triangulate 3D points from stereo 2D correspondences.

        Args:
            landmarks_2d_left: (21, 2) array of 2D points from left camera
            landmarks_2d_right: (21, 2) array of 2D points from right camera

        Returns:
            landmarks_3d: (21, 3) array of 3D points in world coordinates (mm)
        """
        P1 = self.calibration['P1']
        P2 = self.calibration['P2']

        landmarks_3d = []

        for i in range(21):
            # Get 2D points
            pt_left = landmarks_2d_left[i]
            pt_right = landmarks_2d_right[i]

            # Triangulate using OpenCV
            # cv2.triangulatePoints expects 2xN arrays
            pts_left = pt_left.reshape(2, 1)
            pts_right = pt_right.reshape(2, 1)

            # Triangulate
            point_4d = cv2.triangulatePoints(P1, P2, pts_left, pts_right)

            # Convert from homogeneous to 3D
            point_3d = point_4d[:3] / point_4d[3]
            landmarks_3d.append(point_3d.flatten())

        landmarks_3d = np.array(landmarks_3d)

        # Convert to mm (assuming calibration is in meters)
        landmarks_3d = landmarks_3d * 1000.0

        return landmarks_3d

    def draw_landmarks(self, frame: np.ndarray, landmarks_2d: np.ndarray) -> np.ndarray:
        """
        Draw hand landmarks on frame for visualization.

        Args:
            frame: BGR image
            landmarks_2d: (21, 2) array of 2D landmarks

        Returns:
            frame_with_landmarks: Frame with drawn landmarks
        """
        frame_copy = frame.copy()

        # Draw landmarks
        for i, (x, y) in enumerate(landmarks_2d):
            cv2.circle(frame_copy, (int(x), int(y)), 3, (0, 255, 0), -1)
            cv2.putText(frame_copy, str(i), (int(x)+5, int(y)-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        # Draw connections (simplified)
        connections = [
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

        for start, end in connections:
            pt1 = tuple(landmarks_2d[start].astype(int))
            pt2 = tuple(landmarks_2d[end].astype(int))
            cv2.line(frame_copy, pt1, pt2, (0, 255, 0), 2)

        return frame_copy

    def release(self):
        """Release camera resources."""
        self.cap_left.release()
        self.cap_right.release()
        self.hands_left.close()
        self.hands_right.close()
