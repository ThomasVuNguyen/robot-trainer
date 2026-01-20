"""
Encoder Sensor Simulation.

Simulates rotary encoders (AS5600, potentiometers) by reading
joint positions from MuJoCo state.
"""

import numpy as np
from typing import Any, Optional

from .base import BaseSensor, SensorConfig


class EncoderSensor(BaseSensor):
    """
    Simulated rotary encoder for joint position measurement.
    
    Provides:
        - Joint angle in radians
        - Optionally: joint velocity
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
        joint_name: Optional[str] = None,
        include_velocity: bool = False,
    ):
        self.joint_name = joint_name or config.id
        self.include_velocity = include_velocity
        super().__init__(config, model, data, apply_noise)
        
        self._joint_id = self._find_joint()
        
    def _find_joint(self) -> int:
        """Find joint ID by name."""
        import mujoco
        try:
            return mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                self.joint_name
            )
        except Exception:
            return -1
            
    def read(self) -> np.ndarray:
        """
        Read joint position (and optionally velocity).
        
        Returns:
            Array of shape (1,) or (2,): [angle] or [angle, velocity]
        """
        if self._joint_id < 0:
            return np.zeros(self.obs_dims)
        
        # Get joint position
        angle = self.data.qpos[self._joint_id]
        
        result = [angle]
        
        if self.include_velocity:
            velocity = self.data.qvel[self._joint_id]
            result.append(velocity)
        
        result = np.array(result)
        return self._add_noise(result, "angle_noise_std")


class JointPositionSensor(BaseSensor):
    """
    Read all joint positions at once.
    
    This is more efficient than having individual encoder sensors
    for each joint when you need all joint positions.
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
        joint_names: Optional[list[str]] = None,
    ):
        self.joint_names = joint_names or []
        super().__init__(config, model, data, apply_noise)
        
        self._joint_ids = [self._find_joint(name) for name in self.joint_names]
        
    def _find_joint(self, name: str) -> int:
        """Find joint ID by name."""
        import mujoco
        try:
            return mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name
            )
        except Exception:
            return -1
            
    def read(self) -> np.ndarray:
        """
        Read all joint positions.
        
        Returns:
            Array of joint positions, one per joint
        """
        positions = []
        for joint_id in self._joint_ids:
            if joint_id >= 0:
                positions.append(self.data.qpos[joint_id])
            else:
                positions.append(0.0)
                
        result = np.array(positions)
        return self._add_noise(result, "angle_noise_std")


class JointVelocitySensor(BaseSensor):
    """
    Read all joint velocities at once.
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
        joint_names: Optional[list[str]] = None,
    ):
        self.joint_names = joint_names or []
        super().__init__(config, model, data, apply_noise)
        
        self._joint_ids = [self._find_joint(name) for name in self.joint_names]
        
    def _find_joint(self, name: str) -> int:
        """Find joint ID by name."""
        import mujoco
        try:
            return mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name
            )
        except Exception:
            return -1
            
    def read(self) -> np.ndarray:
        """Read all joint velocities."""
        velocities = []
        for joint_id in self._joint_ids:
            if joint_id >= 0:
                velocities.append(self.data.qvel[joint_id])
            else:
                velocities.append(0.0)
                
        result = np.array(velocities)
        return self._add_noise(result, "velocity_noise_std")
