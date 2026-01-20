"""
Force Sensor Simulation.

Simulates force sensors (FSR402, load cells) by extracting
contact forces from MuJoCo state.
"""

import numpy as np
from typing import Any

from .base import BaseSensor, SensorConfig


class ForceSensor(BaseSensor):
    """
    Simulated force/contact sensor.
    
    Provides:
        - Force magnitude (normalized 0-1) or contact boolean
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
        max_force: float = 100.0,  # Newtons
        contact_threshold: float = 0.1,  # Normalized threshold for binary contact
    ):
        self.max_force = max_force
        self.contact_threshold = contact_threshold
        super().__init__(config, model, data, apply_noise)
        
    def read(self) -> np.ndarray:
        """
        Read contact force from MuJoCo state.
        
        Returns:
            Array of shape (1,): [normalized_force]
        """
        if self._body_id < 0:
            return np.array([0.0])
        
        # Get external contact forces on body
        # cfrc_ext contains (torque, force) for each body
        force = self.data.cfrc_ext[self._body_id][3:6]  # Linear force
        
        # Calculate force magnitude
        force_mag = np.linalg.norm(force)
        
        # Normalize to [0, 1] range
        normalized = np.clip(force_mag / self.max_force, 0.0, 1.0)
        
        result = np.array([normalized])
        return self._add_noise(result, "force_noise_std")
    
    def read_contact(self) -> bool:
        """
        Read binary contact state.
        
        Returns:
            True if contact force exceeds threshold
        """
        force = self.read()[0]
        return force > self.contact_threshold


class ForceSensorSimple(BaseSensor):
    """
    Simplified force sensor that reads from MuJoCo touch sensor.
    
    Requires a properly configured touch sensor in the MJCF file.
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
        max_force: float = 100.0,
    ):
        self.max_force = max_force
        super().__init__(config, model, data, apply_noise)
        
        self._sensor_id = self._find_sensor(f"{config.id}_touch")
        
    def _find_sensor(self, name: str) -> int:
        """Find sensor ID by name."""
        import mujoco
        try:
            return mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_SENSOR,
                name
            )
        except Exception:
            return -1
            
    def read(self) -> np.ndarray:
        """Read from MuJoCo touch sensor."""
        if self._sensor_id >= 0:
            force = self.data.sensordata[self._sensor_id]
            normalized = np.clip(force / self.max_force, 0.0, 1.0)
        else:
            normalized = 0.0
            
        result = np.array([normalized])
        return self._add_noise(result, "force_noise_std")
