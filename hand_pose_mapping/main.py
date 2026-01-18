"""
Main Control Loop

Real-time hand pose mapping to aero-hand-open robotic hand.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'modules'))

import cv2
import numpy as np
import yaml
import time
from modules.stereo_vision import StereoHandTracker
from modules.coordinate_transform import CoordinateTransformer, TemporalFilter
from modules.joint_angle_calculator import JointAngleCalculator
from modules.dof_reduction import DoFReducer
from modules.robot_controller import AeroHandController
from modules.calibration import StereoCameraCalibrator, HandRobotCalibrator


def load_yaml(filepath):
    """Load YAML configuration file."""
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def main():
    """Main control loop for hand pose mapping."""
    print("=" * 60)
    print("Hand Pose Mapping - Real-time Control")
    print("=" * 60)

    # 1. Load calibration files
    print("\n[1/6] Loading calibration...")
    try:
        stereo_calib = StereoCameraCalibrator.load_calibration(
            'config/camera_calibration.yaml'
        )
        hand_robot_calib = HandRobotCalibrator.load_calibration(
            'config/hand_robot_calibration.yaml'
        )
        print("✓ Calibration loaded successfully")
    except FileNotFoundError as e:
        print(f"✗ Error: Calibration file not found: {e}")
        print("\nPlease run calibration first:")
        print("  python examples/calibrate_system.py")
        return
    except Exception as e:
        print(f"✗ Error loading calibration: {e}")
        return

    # 2. Initialize modules
    print("\n[2/6] Initializing modules...")
    try:
        tracker = StereoHandTracker(stereo_calib, camera_ids=(0, 1))
        transformer = CoordinateTransformer(
            hand_robot_calib['T_hand_to_robot'],
            hand_robot_calib['scale_factor']
        )
        temporal_filter = TemporalFilter(alpha=0.3)
        angle_calc = JointAngleCalculator()
        dof_reducer = DoFReducer(smoothing_alpha=0.3)
        print("✓ Modules initialized")
    except Exception as e:
        print(f"✗ Error initializing modules: {e}")
        return

    # 3. Initialize robot controller
    print("\n[3/6] Initializing robot controller...")
    try:
        # Check if hardware is available
        use_hardware = input("Connect to physical robot? (y/n): ").lower() == 'y'
        use_simulation = input("Use MuJoCo simulation? (y/n): ").lower() == 'y'

        controller = AeroHandController(
            use_hardware=use_hardware,
            use_simulation=use_simulation
        )
        print("✓ Robot controller initialized")
    except Exception as e:
        print(f"✗ Error initializing robot: {e}")
        print("Continuing without robot control...")
        controller = None

    # 4. Setup visualization
    print("\n[4/6] Setting up visualization...")
    cv2.namedWindow("Hand Tracking", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hand Tracking", 1280, 480)
    print("✓ Visualization ready")

    # 5. Performance monitoring
    print("\n[5/6] Starting performance monitoring...")
    fps_counter = 0
    fps_start_time = time.time()
    avg_fps = 0
    print("✓ Monitoring active")

    # 6. Main control loop
    print("\n[6/6] Starting main control loop...")
    print("\nControls:")
    print("  'q' - Quit")
    print("  's' - Save current frame")
    print("  'r' - Reset temporal filter")
    print("  'p' - Print current joint angles")
    print("-" * 60)

    try:
        while True:
            loop_start = time.time()

            # Capture and detect
            landmarks_2d_left, landmarks_2d_right, frame_left, frame_right = \
                tracker.capture_and_detect()

            if landmarks_2d_left is None or landmarks_2d_right is None:
                # No hand detected
                frame_left_vis = frame_left.copy()
                frame_right_vis = frame_right.copy()
                cv2.putText(frame_left_vis, "No hand detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                combined = np.hstack([frame_left_vis, frame_right_vis])
                cv2.imshow("Hand Tracking", combined)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # Triangulate to 3D
            landmarks_3d = tracker.triangulate_3d(
                landmarks_2d_left, landmarks_2d_right
            )

            # Apply temporal filtering to 3D landmarks
            landmarks_3d_filtered = temporal_filter.filter(landmarks_3d)

            # Transform to robot frame
            landmarks_robot = transformer.transform_to_robot_frame(
                landmarks_3d_filtered
            )
            landmarks_normalized = transformer.normalize_hand_orientation(
                landmarks_robot
            )

            # Compute joint angles
            joint_angles_16 = angle_calc.compute_joint_angles(landmarks_normalized)

            # Reduce to 7 DoF
            joint_angles_7dof = dof_reducer.reduce_to_7dof(joint_angles_16)
            joint_angles_7dof = dof_reducer.apply_joint_limits(joint_angles_7dof)
            joint_angles_7dof = dof_reducer.apply_temporal_smoothing(joint_angles_7dof)

            # Send to robot
            if controller is not None:
                try:
                    controller.send_joint_positions(joint_angles_7dof)
                except Exception as e:
                    print(f"Warning: Failed to send to robot: {e}")

            # Visualization
            frame_left_vis = tracker.draw_landmarks(frame_left, landmarks_2d_left)
            frame_right_vis = tracker.draw_landmarks(frame_right, landmarks_2d_right)

            # Add info overlay
            loop_time = (time.time() - loop_start) * 1000  # ms
            fps_counter += 1
            if time.time() - fps_start_time >= 1.0:
                avg_fps = fps_counter / (time.time() - fps_start_time)
                fps_counter = 0
                fps_start_time = time.time()

            # Display info
            info_lines = [
                f"FPS: {avg_fps:.1f}",
                f"Latency: {loop_time:.1f}ms",
                f"Wrist 3D: ({landmarks_3d[0, 0]:.0f}, {landmarks_3d[0, 1]:.0f}, {landmarks_3d[0, 2]:.0f}) mm",
                f"Thumb: {joint_angles_7dof[0]:.1f}° {joint_angles_7dof[1]:.1f}° {joint_angles_7dof[2]:.1f}°",
                f"Fingers: {joint_angles_7dof[3]:.1f}° {joint_angles_7dof[4]:.1f}° {joint_angles_7dof[5]:.1f}° {joint_angles_7dof[6]:.1f}°"
            ]

            y_offset = 30
            for line in info_lines:
                cv2.putText(frame_left_vis, line, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                y_offset += 25

            # Combine frames
            combined = np.hstack([frame_left_vis, frame_right_vis])
            cv2.imshow("Hand Tracking", combined)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('s'):
                filename = f"capture_{int(time.time())}.jpg"
                cv2.imwrite(filename, combined)
                print(f"Saved: {filename}")
            elif key == ord('r'):
                temporal_filter.reset()
                dof_reducer.reset_smoothing()
                print("Filters reset")
            elif key == ord('p'):
                print("\nCurrent Joint Angles (7 DoF):")
                joint_names = dof_reducer.get_7dof_joint_names()
                for name, angle in zip(joint_names, joint_angles_7dof):
                    print(f"  {name:20s}: {angle:6.2f}°")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\nError in main loop: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        print("\nCleaning up...")
        tracker.release()
        if controller is not None:
            controller.close()
        cv2.destroyAllWindows()
        print("Done!")


if __name__ == '__main__':
    main()
