"""
Robot Controller Module

Interface with aero-hand-open SDK and MuJoCo simulation.
"""

import numpy as np
from typing import Optional
import time


class AeroHandController:
    """
    Controller for aero-hand-open robotic hand.

    Interfaces with the aero-hand SDK to send joint commands and
    optionally visualize in MuJoCo simulation.
    """

    def __init__(self, use_hardware: bool = False, use_simulation: bool = True):
        """
        Initialize aero-hand controller.

        Args:
            use_hardware: Whether to connect to physical hardware
            use_simulation: Whether to use MuJoCo simulation
        """
        self.use_hardware = use_hardware
        self.use_simulation = use_simulation
        self.hand = None
        self.mujoco_model = None
        self.mujoco_data = None

        if use_hardware:
            self._init_hardware()

        if use_simulation:
            self._init_simulation()

    def _init_hardware(self):
        """Initialize connection to physical aero-hand hardware."""
        try:
            from aero_open_sdk import AeroHand
            self.hand = AeroHand()
            print("Connected to aero-hand hardware")
        except ImportError:
            print("Warning: aero_open_sdk not found. Install from aero-hand-open repo.")
            self.use_hardware = False
        except Exception as e:
            print(f"Warning: Failed to connect to hardware: {e}")
            self.use_hardware = False

    def _init_simulation(self):
        """Initialize MuJoCo simulation."""
        try:
            import mujoco
            import os

            # Try to load MuJoCo model
            # Assumes aero-hand-open repo is cloned and model path is known
            model_path = "path/to/aero-hand-open/sim_rl/simulation/right_hand.xml"

            if os.path.exists(model_path):
                self.mujoco_model = mujoco.MjModel.from_xml_path(model_path)
                self.mujoco_data = mujoco.MjData(self.mujoco_model)
                print("Loaded MuJoCo simulation model")
            else:
                print(f"Warning: MuJoCo model not found at {model_path}")
                print("Please update the path or disable simulation")
                self.use_simulation = False

        except ImportError:
            print("Warning: mujoco not installed. Install with: pip install mujoco")
            self.use_simulation = False
        except Exception as e:
            print(f"Warning: Failed to initialize simulation: {e}")
            self.use_simulation = False

    def send_joint_positions(self, joint_angles_7dof: np.ndarray):
        """
        Send joint positions to robot (hardware and/or simulation).

        Args:
            joint_angles_7dof: (7,) array of joint angles in degrees
        """
        # Send to hardware
        if self.use_hardware and self.hand is not None:
            try:
                self.hand.set_joint_positions(joint_angles_7dof.tolist())
            except Exception as e:
                print(f"Error sending to hardware: {e}")

        # Update simulation
        if self.use_simulation and self.mujoco_model is not None:
            self._update_simulation(joint_angles_7dof)

    def _update_simulation(self, joint_angles_7dof: np.ndarray):
        """
        Update MuJoCo simulation with joint angles.

        Args:
            joint_angles_7dof: (7,) array of joint angles in degrees
        """
        try:
            import mujoco

            # Convert degrees to radians
            joint_angles_rad = np.deg2rad(joint_angles_7dof)

            # Map to MuJoCo actuators
            # This mapping depends on the specific MuJoCo model
            # Adjust indices based on actual model
            actuator_names = [
                'thumb_cmc_abd_act',
                'thumb_cmc_flex_act',
                'thumb_tendon_act',
                'index_tendon_act',
                'middle_tendon_act',
                'ring_tendon_act',
                'pinky_tendon_act'
            ]

            for i, name in enumerate(actuator_names):
                try:
                    actuator_id = mujoco.mj_name2id(
                        self.mujoco_model,
                        mujoco.mjtObj.mjOBJ_ACTUATOR,
                        name
                    )
                    self.mujoco_data.ctrl[actuator_id] = joint_angles_rad[i]
                except:
                    pass  # Actuator not found, skip

            # Step simulation
            mujoco.mj_step(self.mujoco_model, self.mujoco_data)

        except Exception as e:
            print(f"Error updating simulation: {e}")

    def visualize_in_mujoco(self, joint_angles_7dof: np.ndarray):
        """
        Visualize hand pose in MuJoCo viewer.

        Args:
            joint_angles_7dof: (7,) array of joint angles in degrees
        """
        if not self.use_simulation or self.mujoco_model is None:
            return

        try:
            import mujoco
            import mujoco.viewer

            # Update simulation state
            self._update_simulation(joint_angles_7dof)

            # Launch viewer (this is blocking, use carefully)
            # For non-blocking visualization, use passive viewer
            with mujoco.viewer.launch_passive(
                self.mujoco_model,
                self.mujoco_data
            ) as viewer:
                viewer.sync()
                time.sleep(0.01)

        except Exception as e:
            print(f"Error in visualization: {e}")

    def get_joint_positions(self) -> Optional[np.ndarray]:
        """
        Read current joint positions from hardware.

        Returns:
            joint_angles: (7,) array of current joint angles in degrees,
                         or None if not available
        """
        if self.use_hardware and self.hand is not None:
            try:
                positions = self.hand.get_joint_positions_compact()
                return np.array(positions)
            except Exception as e:
                print(f"Error reading joint positions: {e}")
                return None
        return None

    def close(self):
        """Close connections and cleanup resources."""
        if self.use_hardware and self.hand is not None:
            try:
                self.hand.close()
            except:
                pass

        self.hand = None
        self.mujoco_model = None
        self.mujoco_data = None


class SimulationVisualizer:
    """
    Standalone MuJoCo visualizer for hand poses.

    Provides a non-blocking visualization window for real-time hand tracking.
    """

    def __init__(self, model_path: str):
        """
        Initialize visualizer.

        Args:
            model_path: Path to MuJoCo XML model file
        """
        import mujoco

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.viewer = None

    def update(self, joint_angles_7dof: np.ndarray):
        """
        Update visualization with new joint angles.

        Args:
            joint_angles_7dof: (7,) array of joint angles in degrees
        """
        import mujoco

        # Convert to radians
        joint_angles_rad = np.deg2rad(joint_angles_7dof)

        # Update actuator controls
        for i in range(min(7, len(self.data.ctrl))):
            self.data.ctrl[i] = joint_angles_rad[i]

        # Step simulation
        mujoco.mj_step(self.model, self.data)

        # Update viewer if active
        if self.viewer is not None:
            self.viewer.sync()

    def launch_viewer(self):
        """Launch interactive viewer window."""
        import mujoco.viewer

        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def close(self):
        """Close viewer."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
