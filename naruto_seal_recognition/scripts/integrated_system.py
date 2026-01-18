"""
Integrated System: Naruto Hand Seal Generation + Robot Control

Combines the seal generator with the existing hand pose mapping system.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '../../hand_pose_mapping'))

import torch
import numpy as np
import cv2
import time
import argparse
from typing import List, Optional

# Import seal generator
from models.diffusion_model import NarutoHandSealGenerator
from models.text_encoder import create_text_encoder, get_seal_sequence

# Import robot control system
from modules.coordinate_transform import CoordinateTransformer
from modules.joint_angle_calculator import JointAngleCalculator
from modules.dof_reduction import DoFReducer
from modules.robot_controller import AeroHandController
from modules.calibration import HandRobotCalibrator


class IntegratedNarutoSystem:
    """
    Integrated system combining seal generation and robot control.

    Modes:
    1. Tracking mode: Track real hand and control robot
    2. Generation mode: Generate seal poses and control robot
    3. Imitation mode: Execute seal sequences
    """

    def __init__(
        self,
        generator_checkpoint: str,
        generator_config: str,
        hand_robot_calibration: str,
        use_hardware: bool = False,
        use_simulation: bool = True,
        device: str = 'cuda'
    ):
        """
        Args:
            generator_checkpoint: Path to trained generator checkpoint
            generator_config: Path to generator config
            hand_robot_calibration: Path to hand-robot calibration
            use_hardware: Whether to use physical robot
            use_simulation: Whether to use MuJoCo simulation
            device: Device for generator
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Load seal generator
        print("Loading seal generator...")
        self.generator = self._load_generator(generator_checkpoint, generator_config)

        # Load hand-robot calibration
        print("Loading hand-robot calibration...")
        hand_robot_calib = HandRobotCalibrator.load_calibration(hand_robot_calibration)

        # Initialize coordinate transformer
        self.transformer = CoordinateTransformer(
            hand_robot_calib['T_hand_to_robot'],
            hand_robot_calib['scale_factor']
        )

        # Initialize joint angle calculator
        self.angle_calc = JointAngleCalculator()

        # Initialize DoF reducer
        self.dof_reducer = DoFReducer(smoothing_alpha=0.3)

        # Initialize robot controller
        print("Initializing robot controller...")
        self.controller = AeroHandController(
            use_hardware=use_hardware,
            use_simulation=use_simulation
        )

        print("System initialized successfully!")

    def _load_generator(self, checkpoint_path: str, config_path: str) -> NarutoHandSealGenerator:
        """Load trained generator model."""
        import yaml

        # Load config
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        # Create text encoder
        text_encoder = create_text_encoder(
            encoder_type=config['model']['text_encoder_type']
        )

        # Create generator
        model = NarutoHandSealGenerator(
            text_encoder_type=config['model']['text_encoder_type'],
            pose_dim=config['model']['pose_dim'],
            condition_dim=config['model']['condition_dim'],
            timesteps=config['model']['timesteps']
        )

        # Set text encoder
        model.set_text_encoder(text_encoder)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])

        # Move to device and set to eval mode
        model = model.to(self.device)
        model.eval()

        return model

    def generate_and_execute_seal(
        self,
        seal_name: str,
        num_inference_steps: int = 50,
        hold_duration: float = 2.0
    ):
        """
        Generate a seal pose and execute on robot.

        Args:
            seal_name: Name of the seal (e.g., "子")
            num_inference_steps: Number of diffusion steps
            hold_duration: How long to hold the pose (seconds)
        """
        print(f"\n{'='*60}")
        print(f"Executing seal: {seal_name}")
        print(f"{'='*60}")

        # Generate pose
        print("Generating pose...")
        start_time = time.time()
        landmarks_3d = self.generator.generate(
            seal_name,
            num_inference_steps=num_inference_steps,
            device=self.device
        )
        gen_time = time.time() - start_time
        print(f"Generation time: {gen_time:.2f}s")

        # Transform to robot frame
        landmarks_robot = self.transformer.transform_to_robot_frame(landmarks_3d)
        landmarks_normalized = self.transformer.normalize_hand_orientation(landmarks_robot)

        # Compute joint angles
        joint_angles_16 = self.angle_calc.compute_joint_angles(landmarks_normalized)

        # Reduce to 7 DoF
        joint_angles_7dof = self.dof_reducer.reduce_to_7dof(joint_angles_16)
        joint_angles_7dof = self.dof_reducer.apply_joint_limits(joint_angles_7dof)

        # Send to robot
        print("Sending to robot...")
        self.controller.send_joint_positions(joint_angles_7dof)

        # Display joint angles
        print("\nJoint Angles (7 DoF):")
        joint_names = self.dof_reducer.get_7dof_joint_names()
        for name, angle in zip(joint_names, joint_angles_7dof):
            print(f"  {name:20s}: {angle:6.2f}°")

        # Hold pose
        print(f"\nHolding pose for {hold_duration}s...")
        time.sleep(hold_duration)

    def execute_seal_sequence(
        self,
        seal_sequence: List[str],
        num_inference_steps: int = 50,
        hold_duration: float = 1.5,
        transition_duration: float = 0.5
    ):
        """
        Execute a sequence of seals (jutsu).

        Args:
            seal_sequence: List of seal names
            num_inference_steps: Number of diffusion steps per seal
            hold_duration: How long to hold each seal
            transition_duration: Time for transition between seals
        """
        print(f"\n{'='*60}")
        print(f"Executing seal sequence: {' → '.join(seal_sequence)}")
        print(f"{'='*60}")

        for i, seal_name in enumerate(seal_sequence):
            print(f"\n[{i+1}/{len(seal_sequence)}] {seal_name}")

            # Generate and execute
            self.generate_and_execute_seal(
                seal_name,
                num_inference_steps=num_inference_steps,
                hold_duration=hold_duration
            )

            # Transition to next seal
            if i < len(seal_sequence) - 1:
                print(f"Transitioning to next seal...")
                time.sleep(transition_duration)

        print(f"\n{'='*60}")
        print("Sequence complete!")
        print(f"{'='*60}")

    def execute_jutsu(
        self,
        jutsu_name: str,
        num_inference_steps: int = 50,
        hold_duration: float = 1.5
    ):
        """
        Execute a jutsu by name.

        Args:
            jutsu_name: Name of the jutsu (e.g., "影分身之术")
            num_inference_steps: Number of diffusion steps
            hold_duration: How long to hold each seal
        """
        # Get seal sequence
        seal_sequence = get_seal_sequence(jutsu_name)

        if seal_sequence is None:
            print(f"Error: Unknown jutsu '{jutsu_name}'")
            print("\nAvailable jutsu:")
            from models.text_encoder import JUTSU_SEQUENCES
            for name in JUTSU_SEQUENCES.keys():
                print(f"  - {name}")
            return

        # Execute sequence
        self.execute_seal_sequence(
            seal_sequence,
            num_inference_steps=num_inference_steps,
            hold_duration=hold_duration
        )

    def interactive_mode(self):
        """
        Interactive mode for testing seals.

        User can input seal names or jutsu names to execute.
        """
        print("\n" + "="*60)
        print("INTERACTIVE MODE")
        print("="*60)
        print("\nCommands:")
        print("  seal <name>     - Execute a single seal (e.g., 'seal 子')")
        print("  jutsu <name>    - Execute a jutsu (e.g., 'jutsu 影分身之术')")
        print("  sequence <s1> <s2> ... - Execute custom sequence")
        print("  list            - List available seals and jutsu")
        print("  quit            - Exit")
        print()

        while True:
            try:
                command = input(">>> ").strip()

                if not command:
                    continue

                parts = command.split()
                cmd = parts[0].lower()

                if cmd == 'quit' or cmd == 'exit':
                    print("Exiting...")
                    break

                elif cmd == 'seal':
                    if len(parts) < 2:
                        print("Usage: seal <name>")
                        continue

                    seal_name = parts[1]
                    self.generate_and_execute_seal(seal_name)

                elif cmd == 'jutsu':
                    if len(parts) < 2:
                        print("Usage: jutsu <name>")
                        continue

                    jutsu_name = ' '.join(parts[1:])
                    self.execute_jutsu(jutsu_name)

                elif cmd == 'sequence':
                    if len(parts) < 2:
                        print("Usage: sequence <seal1> <seal2> ...")
                        continue

                    seal_sequence = parts[1:]
                    self.execute_seal_sequence(seal_sequence)

                elif cmd == 'list':
                    from models.text_encoder import SEAL_NAMES_ZH, JUTSU_SEQUENCES

                    print("\nAvailable Seals:")
                    for seal in SEAL_NAMES_ZH:
                        print(f"  - {seal}")

                    print("\nAvailable Jutsu:")
                    for jutsu_name, seals in JUTSU_SEQUENCES.items():
                        print(f"  - {jutsu_name}: {' → '.join(seals)}")

                else:
                    print(f"Unknown command: {cmd}")

            except KeyboardInterrupt:
                print("\nInterrupted. Type 'quit' to exit.")
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()

    def close(self):
        """Cleanup resources."""
        if self.controller:
            self.controller.close()


def main():
    parser = argparse.ArgumentParser(description='Integrated Naruto hand seal system')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to generator checkpoint')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to generator config')
    parser.add_argument('--calibration', type=str,
                       default='../../hand_pose_mapping/config/hand_robot_calibration.yaml',
                       help='Path to hand-robot calibration')
    parser.add_argument('--hardware', action='store_true',
                       help='Use physical robot hardware')
    parser.add_argument('--simulation', action='store_true', default=True,
                       help='Use MuJoCo simulation')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device for generator')

    # Execution modes
    parser.add_argument('--seal', type=str, default=None,
                       help='Execute a single seal')
    parser.add_argument('--jutsu', type=str, default=None,
                       help='Execute a jutsu')
    parser.add_argument('--sequence', type=str, nargs='+', default=None,
                       help='Execute custom seal sequence')
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode')

    # Generation parameters
    parser.add_argument('--steps', type=int, default=50,
                       help='Number of inference steps')
    parser.add_argument('--hold', type=float, default=2.0,
                       help='Hold duration per seal (seconds)')

    args = parser.parse_args()

    # Create integrated system
    system = IntegratedNarutoSystem(
        generator_checkpoint=args.checkpoint,
        generator_config=args.config,
        hand_robot_calibration=args.calibration,
        use_hardware=args.hardware,
        use_simulation=args.simulation,
        device=args.device
    )

    try:
        if args.interactive:
            # Interactive mode
            system.interactive_mode()

        elif args.seal:
            # Single seal
            system.generate_and_execute_seal(
                args.seal,
                num_inference_steps=args.steps,
                hold_duration=args.hold
            )

        elif args.jutsu:
            # Jutsu
            system.execute_jutsu(
                args.jutsu,
                num_inference_steps=args.steps,
                hold_duration=args.hold
            )

        elif args.sequence:
            # Custom sequence
            system.execute_seal_sequence(
                args.sequence,
                num_inference_steps=args.steps,
                hold_duration=args.hold
            )

        else:
            print("No execution mode specified. Use --interactive, --seal, --jutsu, or --sequence")

    finally:
        system.close()


if __name__ == '__main__':
    main()
