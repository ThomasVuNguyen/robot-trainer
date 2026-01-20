#!/usr/bin/env python3
"""
Train - Main entry point for robot training.

Usage:
    python train.py --robot bipedal_lower --env flat_ground --train ppo_pico
    
This will:
    1. Load the robot MJCF from generated/mjcf/
    2. Create the training environment
    3. Train using PPO
    4. Open dashboard on port 1306 (if enabled)
    5. Save checkpoints to checkpoints/
"""

import os
import argparse
from pathlib import Path
import sys

# Set OSMesa for headless rendering BEFORE importing MuJoCo
if "DISPLAY" not in os.environ:
    os.environ["MUJOCO_GL"] = "osmesa"

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.envs import RobotEnv, make_robot_env
from src.training import Trainer
import yaml


def main():
    parser = argparse.ArgumentParser(
        description="Train a robot using PPO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python train.py --robot bipedal_lower
    python train.py --robot bipedal_lower --env flat_ground --train ppo_pico
    python train.py --robot bipedal_lower --steps 500000 --num-envs 32
        """,
    )
    
    parser.add_argument(
        "-r", "--robot",
        type=str,
        required=True,
        help="Name of robot config (without .yaml)",
    )
    
    parser.add_argument(
        "-e", "--env",
        type=str,
        default="flat_ground",
        help="Name of environment config (without .yaml)",
    )
    
    parser.add_argument(
        "-t", "--train",
        type=str,
        default="ppo_pico",
        help="Name of training config (without .yaml)",
    )
    
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Total training timesteps (overrides config)",
    )
    
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Number of parallel environments (overrides config)",
    )
    
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to checkpoint to resume from",
    )
    
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for checkpoints",
    )
    
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable web dashboard",
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for training",
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    
    args = parser.parse_args()
    
    # Paths
    config_dir = Path("configs")
    generated_dir = Path("generated/mjcf")
    
    mjcf_path = generated_dir / f"{args.robot}.xml"
    env_config_path = config_dir / "environments" / f"{args.env}.yaml"
    train_config_path = config_dir / "training" / f"{args.train}.yaml"
    
    # Check MJCF exists
    if not mjcf_path.exists():
        print(f"Error: Robot MJCF not found: {mjcf_path}")
        print(f"Run: python build_robot.py --config configs/robots/{args.robot}.yaml")
        sys.exit(1)
        
    # Load training config
    if train_config_path.exists():
        with open(train_config_path) as f:
            train_config = yaml.safe_load(f)
    else:
        print(f"Warning: Training config not found: {train_config_path}")
        train_config = {}
        
    # Override config with CLI args
    if args.num_envs is not None:
        train_config.setdefault("training", {}).setdefault("environment", {})["num_envs"] = args.num_envs
        
    if args.no_dashboard:
        train_config.setdefault("training", {}).setdefault("dashboard", {})["enabled"] = False
        
    train_config.setdefault("training", {}).setdefault("environment", {})["seed"] = args.seed
    
    # Checkpoint directory
    checkpoint_dir = args.checkpoint_dir or Path("checkpoints") / args.robot
    
    # Create environment factory
    def make_env():
        return RobotEnv(
            mjcf_path=mjcf_path,
            env_config_path=env_config_path if env_config_path.exists() else None,
            render_mode=None,  # No rendering during training
        )
    
    print(f"Robot: {args.robot}")
    print(f"Environment: {args.env}")
    print(f"Training config: {args.train}")
    print()
    
    # Create trainer
    trainer = Trainer(
        env_fn=make_env,
        config=train_config,
        checkpoint_dir=checkpoint_dir,
        device=args.device,
    )
    
    # Load checkpoint if specified
    if args.checkpoint is not None:
        trainer.load_checkpoint(args.checkpoint)
        
    # Train
    try:
        trainer.train(total_timesteps=args.steps)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        trainer._save_checkpoint(name="interrupted")
    finally:
        trainer.close()
        
    return 0


if __name__ == "__main__":
    sys.exit(main())
