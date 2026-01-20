"""
Robot Trainer Environments Module.

MuJoCo-based Gymnasium environments for robot training.
"""

from .robot_env import RobotEnv, make_robot_env
from .rewards import RewardComposer, BaseReward
from .terrain import TerrainType, TerrainGenerator, generate_terrain_mjcf

__all__ = [
    "RobotEnv",
    "make_robot_env",
    "RewardComposer",
    "BaseReward",
    "TerrainType",
    "TerrainGenerator",
    "generate_terrain_mjcf",
]
