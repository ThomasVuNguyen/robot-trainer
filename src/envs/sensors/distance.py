"""
Distance Sensor Simulation.

Simulates distance sensors (VL53L0X, HC-SR04, etc.) using
MuJoCo raycasting to detect obstacles.
"""

import numpy as np
from typing import Any

from .base import BaseSensor, SensorConfig


class DistanceSensor(BaseSensor):
    """
    Simulated distance/range sensor using raycasting.
    
    Provides:
        - Distance to nearest obstacle in meters
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
        max_range: float = 4.0,
        min_range: float = 0.02,
    ):
        self.max_range = max_range
        self.min_range = min_range
        super().__init__(config, model, data, apply_noise)
        
        # Ray direction (default: forward along sensor orientation)
        self._ray_direction = np.array([0, 1, 0])  # +Y forward
        
    def read(self) -> np.ndarray:
        """
        Read distance using raycast.
        
        Returns:
            Array of shape (1,): [distance]
        """
        import mujoco
        
        if self._body_id < 0:
            return np.array([self.max_range])
        
        # Get sensor position in world frame
        body_pos = self.data.xpos[self._body_id]
        sensor_offset = np.array(self.config.position)
        
        # Get body rotation matrix
        body_rot = self.data.xmat[self._body_id].reshape(3, 3)
        
        # Transform sensor position to world frame
        sensor_pos = body_pos + body_rot @ sensor_offset
        
        # Transform ray direction to world frame
        ray_dir = body_rot @ self._ray_direction
        
        # Perform raycast
        geom_id = np.zeros(1, dtype=np.int32)
        distance = mujoco.mj_ray(
            self.model,
            self.data,
            sensor_pos,
            ray_dir,
            None,  # geomgroup (all)
            1,     # flg_static
            self._body_id,  # bodyexclude (exclude self)
            geom_id
        )
        
        # Clamp to valid range
        if distance < 0:
            distance = self.max_range
        distance = np.clip(distance, self.min_range, self.max_range)
        
        result = np.array([distance])
        return self._add_noise(result, "distance_noise_std")


class DistanceSensorSimple(BaseSensor):
    """
    Simplified distance sensor that reads from MuJoCo rangefinder.
    
    Requires a properly configured rangefinder in the MJCF file.
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
        max_range: float = 4.0,
    ):
        self.max_range = max_range
        super().__init__(config, model, data, apply_noise)
        
        self._sensor_id = self._find_sensor(f"{config.id}_range")
        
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
        """Read from MuJoCo rangefinder sensor."""
        if self._sensor_id >= 0:
            distance = self.data.sensordata[self._sensor_id]
            if distance < 0:
                distance = self.max_range
        else:
            distance = self.max_range
            
        result = np.array([distance])
        return self._add_noise(result, "distance_noise_std")
