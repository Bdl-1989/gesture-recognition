"""
Test Mapping Script

Test individual modules and visualize results.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import cv2
from modules.stereo_vision import StereoHandTracker
from modules.coordinate_transform import CoordinateTransformer
from modules.joint_angle_calculator import JointAngleCalculator
from modules.dof_reduction import DoFReducer
from modules.calibration import StereoCameraCalibrator
import yaml


def load_config(config_file):
    """Load configuration from YAML file."""
    with open(config_file, 'r') as f:
        return yaml.safe_load(f)


def test_stereo_tracking():
    """Test stereo hand tracking and 3D reconstruction."""
    print("=" * 60)
    print("TEST: Stereo Hand Tracking")
    print("=" * 60)

    # Load calibration
    calib_file = "../config/camera_calibration.yaml"
    if not os.path.exists(calib_file):
        print(f"Error: Calibration file not found: {calib_file}")
        print("Please run calibration first.")
        return

    calibration = StereoCameraCalibrator.load_calibration(calib_file)

    # Initialize tracker
    tracker = StereoHandTracker(calibration, camera_ids=(0, 1))

    print("\nPress 'q' to quit, 's' to save current frame")

    while True:
        # Capture and detect
        landmarks_2d_left, landmarks_2d_right, frame_left, frame_right = tracker.capture_and_detect()

        if landmarks_2d_left is not None and landmarks_2d_right is not None:
            # Draw landmarks
            frame_left_vis = tracker.draw_landmarks(frame_left, landmarks_2d_left)
            frame_right_vis = tracker.draw_landmarks(frame_right, landmarks_2d_right)

            # Triangulate to 3D
            landmarks_3d = tracker.triangulate_3d(landmarks_2d_left, landmarks_2d_right)

            # Display info
            cv2.putText(frame_left_vis, "Left Camera", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame_right_vis, "Right Camera", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Show 3D coordinates of wrist
            wrist_3d = landmarks_3d[0]
            info_text = f"Wrist 3D: ({wrist_3d[0]:.1f}, {wrist_3d[1]:.1f}, {wrist_3d[2]:.1f}) mm"
            cv2.putText(frame_left_vis, info_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        else:
            frame_left_vis = frame_left
            frame_right_vis = frame_right
            cv2.putText(frame_left_vis, "No hand detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Display
        combined = np.hstack([frame_left_vis, frame_right_vis])
        cv2.imshow("Stereo Hand Tracking", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite("test_frame.jpg", combined)
            print("Frame saved!")

    tracker.release()
    cv2.destroyAllWindows()


def test_joint_angles():
    """Test joint angle calculation from synthetic data."""
    print("\n" + "=" * 60)
    print("TEST: Joint Angle Calculation")
    print("=" * 60)

    # Create synthetic hand pose (flat palm)
    landmarks_3d = np.array([
        [0, 0, 0],      # 0: Wrist
        [-20, 10, 0],   # 1: Thumb CMC
        [-30, 20, 0],   # 2: Thumb MCP
        [-35, 30, 0],   # 3: Thumb IP
        [-40, 40, 0],   # 4: Thumb TIP
        [10, 40, 0],    # 5: Index MCP
        [10, 60, 0],    # 6: Index PIP
        [10, 75, 0],    # 7: Index DIP
        [10, 90, 0],    # 8: Index TIP
        [0, 40, 0],     # 9: Middle MCP
        [0, 60, 0],     # 10: Middle PIP
        [0, 75, 0],     # 11: Middle DIP
        [0, 90, 0],     # 12: Middle TIP
        [-10, 40, 0],   # 13: Ring MCP
        [-10, 60, 0],   # 14: Ring PIP
        [-10, 75, 0],   # 15: Ring DIP
        [-10, 90, 0],   # 16: Ring TIP
        [-20, 35, 0],   # 17: Pinky MCP
        [-20, 55, 0],   # 18: Pinky PIP
        [-20, 70, 0],   # 19: Pinky DIP
        [-20, 85, 0],   # 20: Pinky TIP
    ], dtype=np.float32)

    # Calculate joint angles
    calculator = JointAngleCalculator()
    joint_angles_16 = calculator.compute_joint_angles(landmarks_3d)

    # Display results
    joint_names = calculator.get_joint_names()
    print("\nJoint Angles (16 DoF):")
    print("-" * 40)
    for name, angle in zip(joint_names, joint_angles_16):
        print(f"{name:20s}: {angle:6.2f}°")

    # Test DoF reduction
    reducer = DoFReducer()
    joint_angles_7dof = reducer.reduce_to_7dof(joint_angles_16)

    print("\nJoint Angles (7 DoF):")
    print("-" * 40)
    dof7_names = reducer.get_7dof_joint_names()
    for name, angle in zip(dof7_names, joint_angles_7dof):
        print(f"{name:20s}: {angle:6.2f}°")


def test_coordinate_transform():
    """Test coordinate transformation."""
    print("\n" + "=" * 60)
    print("TEST: Coordinate Transformation")
    print("=" * 60)

    # Create synthetic landmarks
    landmarks = np.random.randn(21, 3) * 50

    # Initialize transformer
    T_cam_to_robot = np.eye(4)
    scale_factor = 0.7
    transformer = CoordinateTransformer(T_cam_to_robot, scale_factor)

    # Transform
    landmarks_robot = transformer.transform_to_robot_frame(landmarks)
    landmarks_normalized = transformer.normalize_hand_orientation(landmarks_robot)

    print("\nOriginal wrist position:", landmarks[0])
    print("Transformed wrist position:", landmarks_robot[0])
    print("Normalized wrist position:", landmarks_normalized[0])

    # Compute palm normal
    palm_normal = transformer.compute_palm_normal(landmarks)
    print("Palm normal vector:", palm_normal)


def main():
    """Main test routine."""
    print("Hand Pose Mapping - Test Suite")
    print("=" * 60)

    print("\nSelect test:")
    print("1. Stereo hand tracking (requires cameras)")
    print("2. Joint angle calculation (synthetic data)")
    print("3. Coordinate transformation (synthetic data)")
    print("4. All tests")

    choice = input("\nEnter choice (1-4): ").strip()

    if choice == "1":
        test_stereo_tracking()
    elif choice == "2":
        test_joint_angles()
    elif choice == "3":
        test_coordinate_transform()
    elif choice == "4":
        test_joint_angles()
        test_coordinate_transform()
        print("\nNote: Skipping stereo tracking test (requires cameras)")
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
