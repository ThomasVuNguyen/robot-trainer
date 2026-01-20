"""
Base sensor class for simulated sensors.

All sensor types inherit from BaseSensor and implement
the read() method to extract data from MuJoCo state.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class SensorConfig:
    """Configuration for a sensor instance."""
    id: str
    type: str
    link: str
    position: list[float]
    orientation: list[float]
    provides: list[str]
    obs_dims: int
    noise: dict


class BaseSensor(ABC):
    """
    Base class for simulated sensors.
    
    Sensors read data from MuJoCo simulation state and return
    numpy arrays that form part of the observation space.
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
    ):
        """
        Initialize the sensor.
        
        Args:
            config: Sensor configuration
            model: MuJoCo model
            data: MuJoCo data
            apply_noise: Whether to add noise to readings
        """
        self.config = config
        self.model = model
        self.data = data
        self.apply_noise = apply_noise
        
        # Cache body ID for performance
        self._body_id: Optional[int] = None
        self._site_id: Optional[int] = None
        
        self._initialize()
        
    def _initialize(self) -> None:
        """Initialize sensor-specific state."""
        import mujoco
        
        # Get body ID from link name
        try:
            self._body_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                self.config.link
            )
        except Exception:
            self._body_id = -1
            
        # Get site ID if exists
        site_name = f"{self.config.id}_site"
        try:
            self._site_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_SITE,
                site_name
            )
        except Exception:
            self._site_id = -1
            
    @abstractmethod
    def read(self) -> np.ndarray:
        """
        Read sensor data from MuJoCo state.
        
        Returns:
            Numpy array of sensor readings
        """
        pass
    
    @property
    def obs_dims(self) -> int:
        """Number of observation dimensions this sensor provides."""
        return self.config.obs_dims
    
    def _add_noise(self, values: np.ndarray, noise_key: str) -> np.ndarray:
        """
        Add Gaussian noise to sensor readings.
        
        Args:
            values: Raw sensor values
            noise_key: Key in config.noise dict for std dev
            
        Returns:
            Noisy sensor values
        """
        if not self.apply_noise:
            return values
            
        noise_std = self.config.noise.get(noise_key, 0.0)
        if noise_std > 0:
            noise = np.random.normal(0, noise_std, values.shape)
            values = values + noise
            
        return values
    
    def reset(self) -> None:
        """Reset sensor state (e.g., clear buffers)."""
        pass
