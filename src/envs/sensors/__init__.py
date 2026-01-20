"""
Robot Trainer Sensors Module.

Provides simulated sensors for MuJoCo environments.
"""

from .base import BaseSensor, SensorConfig
from .imu import IMUSensor, IMUSensorSimple
from .distance import DistanceSensor, DistanceSensorSimple
from .force import ForceSensor, ForceSensorSimple
from .encoder import EncoderSensor, JointPositionSensor, JointVelocitySensor

__all__ = [
    "BaseSensor",
    "SensorConfig",
    "IMUSensor",
    "IMUSensorSimple",
    "DistanceSensor",
    "DistanceSensorSimple",
    "ForceSensor",
    "ForceSensorSimple",
    "EncoderSensor",
    "JointPositionSensor",
    "JointVelocitySensor",
]
