# Hand Pose Mapping to Aero-Hand-Open

Real-time 3D hand pose estimation and mapping to aero-hand-open robotic hand control.

## Overview

This project maps 3D hand coordinates from a dual-camera MediaPipe system to control an aero-hand-open robotic hand in MuJoCo simulation or physical hardware.

**Key Features:**
- Stereo vision-based 3D hand tracking (21 landmarks)
- Coordinate transformation from camera to robot frame
- Joint angle calculation from 3D Cartesian coordinates
- 16 joints → 7 DoF compact representation
- Temporal smoothing for stable control
- Real-time performance (>20 FPS)

## System Architecture

```
Dual Cameras → MediaPipe 2D → Triangulation → 3D Landmarks (21×3)
                                                      ↓
                                          Coordinate Transform
                                                      ↓
                                            Joint Angle Calculation
                                                      ↓
                                          16 Joints → 7 DoF Compact
                                                      ↓
                                    Aero-Hand SDK (set_joint_positions)
                                                      ↓
                                          MuJoCo Simulation
```

## Installation

### 1. Clone Repository

```bash
cd hand_pose_mapping
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Aero-Hand SDK (Optional, for hardware control)

```bash
# Clone aero-hand-open repository
git clone https://github.com/TetherIA/aero-hand-open.git

# Install SDK
cd aero-hand-open/sdk
pip install -e .
```

### 4. Setup MuJoCo Model (Optional, for simulation)

```bash
# Download or clone aero-hand-open simulation models
# Update path in modules/robot_controller.py line 45
```

## Quick Start

### Step 1: Calibrate Cameras

Capture 20+ images of a checkerboard pattern from different angles:

```bash
# Create calibration image directories
mkdir -p calibration_images/left calibration_images/right

# Capture images (use your preferred method)
# Save to calibration_images/left/*.jpg and calibration_images/right/*.jpg

# Run calibration
python examples/calibrate_system.py
```

### Step 2: Calibrate Hand-Robot Alignment

```bash
# Follow interactive calibration procedure
python examples/calibrate_system.py
# Select option 2 for hand-robot calibration
```

### Step 3: Test Individual Modules

```bash
python examples/test_mapping.py
```

### Step 4: Run Real-time Control

```bash
python main.py
```

**Controls:**
- `q` - Quit
- `s` - Save current frame
- `r` - Reset temporal filter
- `p` - Print current joint angles

## Project Structure

```
hand_pose_mapping/
├── modules/
│   ├── stereo_vision.py          # Dual camera + triangulation
│   ├── coordinate_transform.py   # Coordinate transformations
│   ├── joint_angle_calculator.py # 3D → joint angles
│   ├── dof_reduction.py          # 16 → 7 DoF
│   ├── robot_controller.py       # Aero-hand interface
│   └── calibration.py            # Calibration utilities
├── config/
│   ├── camera_calibration.yaml   # Stereo calibration params
│   └── hand_robot_calibration.yaml # Transform & scale
├── examples/
│   ├── calibrate_system.py       # Run calibration
│   └── test_mapping.py           # Test individual modules
├── main.py                        # Main control loop
├── requirements.txt
└── README.md
```

## Module Documentation

### Module 1: Stereo Vision (`stereo_vision.py`)

Handles dual camera capture, MediaPipe 2D detection, and 3D triangulation.

**Key Class:** `StereoHandTracker`

```python
tracker = StereoHandTracker(calibration_data, camera_ids=(0, 1))
landmarks_2d_left, landmarks_2d_right, frame_left, frame_right = tracker.capture_and_detect()
landmarks_3d = tracker.triangulate_3d(landmarks_2d_left, landmarks_2d_right)
```

### Module 2: Coordinate Transformation (`coordinate_transform.py`)

Transforms from camera space to robot base frame with normalization.

**Key Class:** `CoordinateTransformer`

```python
transformer = CoordinateTransformer(T_cam_to_robot, scale_factor)
landmarks_robot = transformer.transform_to_robot_frame(landmarks_world)
landmarks_normalized = transformer.normalize_hand_orientation(landmarks_robot)
```

### Module 3: Joint Angle Calculator (`joint_angle_calculator.py`)

Converts 3D Cartesian landmarks to joint angles.

**Key Class:** `JointAngleCalculator`

```python
calculator = JointAngleCalculator()
joint_angles_16 = calculator.compute_joint_angles(landmarks_3d)
```

**Output:** 16 joint angles in degrees
- [0-3]: Thumb (CMC_ABD, CMC_FLEX, MCP, IP)
- [4-6]: Index (MCP_FLEX, PIP, DIP)
- [7-9]: Middle (MCP_FLEX, PIP, DIP)
- [10-12]: Ring (MCP_FLEX, PIP, DIP)
- [13-15]: Pinky (MCP_FLEX, PIP, DIP)

### Module 4: DoF Reduction (`dof_reduction.py`)

Converts 16 joints to 7 DoF compact representation.

**Key Class:** `DoFReducer`

```python
reducer = DoFReducer(smoothing_alpha=0.3)
joint_angles_7dof = reducer.reduce_to_7dof(joint_angles_16)
joint_angles_7dof = reducer.apply_joint_limits(joint_angles_7dof)
joint_angles_7dof = reducer.apply_temporal_smoothing(joint_angles_7dof)
```

**Output:** 7 DoF angles
- [0]: Thumb CMC_ABD
- [1]: Thumb CMC_FLEX
- [2]: Thumb flexion (combined MCP+IP)
- [3-6]: Finger flexions (Index, Middle, Ring, Pinky)

### Module 5: Robot Controller (`robot_controller.py`)

Interface with aero-hand SDK and MuJoCo simulation.

**Key Class:** `AeroHandController`

```python
controller = AeroHandController(use_hardware=True, use_simulation=True)
controller.send_joint_positions(joint_angles_7dof)
```

### Module 6: Calibration (`calibration.py`)

Camera calibration and hand-robot alignment utilities.

**Key Classes:** `StereoCameraCalibrator`, `HandRobotCalibrator`

## Configuration Files

### `camera_calibration.yaml`

Contains stereo camera calibration parameters:
- Intrinsic matrices (camera1_matrix, camera2_matrix)
- Distortion coefficients
- Rotation and translation between cameras (R, T)
- Projection matrices (P1, P2)
- Disparity-to-depth mapping (Q)

### `hand_robot_calibration.yaml`

Contains hand-robot alignment parameters:
- Transformation matrix (T_cam_to_robot)
- Scale factor (human hand → robot hand)

## Performance

**Target Metrics:**
- Frame rate: >20 FPS
- Latency: <50ms
- Joint angle error: <10 degrees
- Fingertip position error: <20mm

**Typical Performance:**
- MediaPipe detection: ~15-20ms per camera
- Triangulation: ~1-2ms
- Coordinate transform: ~0.5ms
- Joint angle calculation: ~2-3ms
- Total latency: ~40-60ms (16-25 FPS)

## Troubleshooting

### Camera Not Found
```
Error: Failed to open camera
```
**Solution:** Check camera IDs in `main.py` line 47. Try different IDs (0, 1, 2, etc.)

### Calibration File Not Found
```
Error: Calibration file not found
```
**Solution:** Run calibration first: `python examples/calibrate_system.py`

### MediaPipe Not Detecting Hand
- Ensure good lighting
- Hand should be clearly visible in both cameras
- Try adjusting `min_detection_confidence` in `stereo_vision.py`

### Poor Tracking Quality
- Increase temporal smoothing: adjust `alpha` in `main.py`
- Improve camera calibration quality
- Ensure cameras are synchronized

### Robot Not Responding
- Check aero-hand SDK installation
- Verify USB connection to robot
- Check serial port permissions

## Advanced Usage

### Custom Joint Mapping

Modify `joint_angle_calculator.py` to customize joint angle calculations.

### Different Camera Setup

Update camera IDs and calibration in `main.py`:

```python
tracker = StereoHandTracker(stereo_calib, camera_ids=(2, 3))
```

### Adjust Smoothing

Modify temporal filtering parameters:

```python
temporal_filter = TemporalFilter(alpha=0.5)  # Less smoothing
dof_reducer = DoFReducer(smoothing_alpha=0.1)  # More smoothing
```

### Use Kalman Filter

Enable advanced filtering in `dof_reduction.py`:

```python
from modules.dof_reduction import KalmanFilter
kalman = KalmanFilter(n_joints=7)
filtered_angles = kalman.filter(joint_angles_7dof)
```

## References

### Papers
1. Hand Pose Estimation: A Survey (arXiv:1903.01013)
2. InterHand2.6M Dataset (arXiv:2008.09309)
3. Model-based Deep Hand Pose Estimation (arXiv:1606.06854)

### Projects
1. MediaPipe Hands: https://google.github.io/mediapipe/solutions/hands
2. Aero-Hand-Open: https://github.com/TetherIA/aero-hand-open
3. handpose3d: https://github.com/TemugeB/handpose3d

## License

This project is provided as-is for research and educational purposes.

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## Support

For issues and questions:
- Check the troubleshooting section
- Review example scripts
- Open an issue on GitHub

## Acknowledgments

- MediaPipe team for hand tracking
- TetherIA for aero-hand-open
- OpenCV community for computer vision tools

---

**Author:** Research Project
**Date:** 2026-01-18
**Version:** 0.1.0
