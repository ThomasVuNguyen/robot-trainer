"""
IMU Sensor Simulation.

Simulates IMU sensors (MPU6050, BNO055, etc.) by extracting
orientation, angular velocity, and acceleration from MuJoCo state.
"""

import numpy as np
from typing import Any

from .base import BaseSensor, SensorConfig


def quat_to_euler(quat: np.ndarray) -> np.ndarray:
    """
    Convert quaternion (w, x, y, z) to euler angles (roll, pitch, yaw).
    
    Args:
        quat: Quaternion [w, x, y, z]
        
    Returns:
        Euler angles [roll, pitch, yaw] in radians
    """
    w, x, y, z = quat
    
    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    
    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)
    
    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    
    return np.array([roll, pitch, yaw])


class IMUSensor(BaseSensor):
    """
    Simulated IMU sensor (accelerometer + gyroscope).
    
    Provides:
        - Orientation (roll, pitch, yaw) in radians
        - Angular velocity (x, y, z) in rad/s
        - Linear acceleration (x, y, z) in m/s^2
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
    ):
        super().__init__(config, model, data, apply_noise)
        
        # Previous velocity for acceleration calculation
        self._prev_velocity = np.zeros(3)
        self._dt = model.opt.timestep
        
    def read(self) -> np.ndarray:
        """
        Read IMU data from MuJoCo state.
        
        Returns:
            Array of shape (9,): [roll, pitch, yaw, gx, gy, gz, ax, ay, az]
        """
        if self._body_id < 0:
            return np.zeros(self.obs_dims)
        
        # Get body orientation (quaternion)
        quat = self.data.xquat[self._body_id].copy()
        orientation = quat_to_euler(quat)
        
        # Get angular velocity from body
        # cvel contains (angular_vel, linear_vel) stacked
        body_vel = self.data.cvel[self._body_id]
        angular_vel = body_vel[:3].copy()
        linear_vel = body_vel[3:].copy()
        
        # Calculate acceleration from velocity difference
        acceleration = (linear_vel - self._prev_velocity) / self._dt
        self._prev_velocity = linear_vel.copy()
        
        # Add gravity component based on orientation
        # This simulates what a real accelerometer would measure
        gravity = np.array([0, 0, -9.81])
        # Rotate gravity into body frame (simplified)
        acceleration = acceleration - gravity
        
        # Apply noise
        orientation = self._add_noise(orientation, "orientation_noise_std")
        angular_vel = self._add_noise(angular_vel, "gyro_noise_std")
        acceleration = self._add_noise(acceleration, "accel_noise_std")
        
        return np.concatenate([orientation, angular_vel, acceleration])
    
    def reset(self) -> None:
        """Reset velocity buffer."""
        self._prev_velocity = np.zeros(3)


class IMUSensorSimple(BaseSensor):
    """
    Simplified IMU that reads directly from MuJoCo sensors.
    
    Requires properly configured sensors in the MJCF file.
    """
    
    def __init__(
        self,
        config: SensorConfig,
        model: Any,
        data: Any,
        apply_noise: bool = True,
    ):
        super().__init__(config, model, data, apply_noise)
        
        # Find sensor IDs in MuJoCo
        self._quat_sensor_id = self._find_sensor(f"{config.id}_quat")
        self._gyro_sensor_id = self._find_sensor(f"{config.id}_gyro")
        self._accel_sensor_id = self._find_sensor(f"{config.id}_accel")
        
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
        """Read from MuJoCo sensor data."""
        readings = []
        
        # Orientation from quaternion
        if self._quat_sensor_id >= 0:
            quat = self.data.sensordata[self._quat_sensor_id:self._quat_sensor_id + 4]
            orientation = quat_to_euler(quat)
            readings.extend(orientation)
        else:
            readings.extend([0, 0, 0])
            
        # Angular velocity
        if self._gyro_sensor_id >= 0:
            gyro = self.data.sensordata[self._gyro_sensor_id:self._gyro_sensor_id + 3]
            readings.extend(gyro)
        else:
            readings.extend([0, 0, 0])
            
        # Acceleration
        if self._accel_sensor_id >= 0:
            accel = self.data.sensordata[self._accel_sensor_id:self._accel_sensor_id + 3]
            readings.extend(accel)
        else:
            readings.extend([0, 0, 0])
            
        result = np.array(readings)
        return self._add_noise(result, "sensor_noise_std")
