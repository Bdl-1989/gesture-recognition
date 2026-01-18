"""
Calibration Script

Run stereo camera calibration and hand-robot alignment.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from modules.calibration import StereoCameraCalibrator, HandRobotCalibrator
import glob
import cv2
import numpy as np


def calibrate_cameras():
    """Run stereo camera calibration."""
    print("=" * 60)
    print("STEREO CAMERA CALIBRATION")
    print("=" * 60)

    # Initialize calibrator
    calibrator = StereoCameraCalibrator(
        checkerboard_size=(9, 6),
        square_size=25.0  # mm
    )

    # Get calibration images
    print("\nLooking for calibration images...")
    left_images = sorted(glob.glob("calibration_images/left/*.jpg"))
    right_images = sorted(glob.glob("calibration_images/right/*.jpg"))

    if len(left_images) == 0 or len(right_images) == 0:
        print("Error: No calibration images found!")
        print("Please capture calibration images and save them to:")
        print("  - calibration_images/left/")
        print("  - calibration_images/right/")
        print("\nCapture at least 20 images of a checkerboard pattern")
        print("from different angles and distances.")
        return

    print(f"Found {len(left_images)} left images and {len(right_images)} right images")

    # Perform calibration
    print("\nCalibrating stereo cameras...")
    calibration_data = calibrator.calibrate_stereo(left_images, right_images)

    # Save calibration
    output_file = "../config/camera_calibration.yaml"
    calibrator.save_calibration(calibration_data, output_file)

    print(f"\nReprojection error: {calibration_data['reprojection_error']:.3f} pixels")
    print("Calibration complete!")


def calibrate_hand_robot():
    """Run hand-robot alignment calibration."""
    print("\n" + "=" * 60)
    print("HAND-ROBOT ALIGNMENT CALIBRATION")
    print("=" * 60)

    print("\nThis calibration requires:")
    print("1. Stereo camera system capturing hand poses")
    print("2. Aero-hand robot in known poses")
    print("3. At least 5 calibration poses")

    print("\nCalibration procedure:")
    print("1. Place your hand in a known pose (e.g., flat palm)")
    print("2. Capture 3D hand landmarks from cameras")
    print("3. Manually set robot to match the hand pose")
    print("4. Record robot joint angles")
    print("5. Repeat for 5 different poses")

    # Initialize calibrator
    calibrator = HandRobotCalibrator()

    # Example: Add calibration poses
    # In practice, you would capture these from the actual system
    print("\nNote: This is a template. Implement actual pose capture.")

    # Placeholder calibration poses
    for i in range(5):
        # Generate dummy data (replace with actual capture)
        hand_landmarks = np.random.randn(21, 3) * 50
        robot_joints = np.random.rand(7) * 45

        calibrator.add_calibration_pose(hand_landmarks, robot_joints)

    # Compute and save calibration
    output_file = "../config/hand_robot_calibration.yaml"
    calibrator.save_calibration(output_file)

    print("\nHand-robot calibration complete!")


def main():
    """Main calibration routine."""
    print("Hand Pose Mapping - Calibration Tool")
    print("=" * 60)

    print("\nSelect calibration type:")
    print("1. Stereo camera calibration")
    print("2. Hand-robot alignment calibration")
    print("3. Both")

    choice = input("\nEnter choice (1-3): ").strip()

    if choice == "1":
        calibrate_cameras()
    elif choice == "2":
        calibrate_hand_robot()
    elif choice == "3":
        calibrate_cameras()
        calibrate_hand_robot()
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
