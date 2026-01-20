"""
Robot Environment - Gymnasium-compatible MuJoCo environment.

Main training environment that combines robot, sensors, rewards,
and terrain into a complete RL environment.
"""

from pathlib import Path
from typing import Any, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml

try:
    import mujoco
except ImportError:
    mujoco = None

from .rewards import RewardComposer
from .sensors.base import SensorConfig
from .sensors.imu import IMUSensor
from .sensors.force import ForceSensor
from .sensors.distance import DistanceSensor
from .sensors.encoder import JointPositionSensor, JointVelocitySensor


class RobotEnv(gym.Env):
    """
    Gymnasium environment for robot training in MuJoCo.
    
    Loads a robot from MJCF and an environment config,
    then provides standard Gym interface for RL training.
    """
    
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }
    
    def __init__(
        self,
        mjcf_path: str | Path,
        env_config_path: Optional[str | Path] = None,
        env_config: Optional[dict] = None,
        render_mode: Optional[str] = None,
        frame_skip: int = 5,
        apply_noise: bool = True,
    ):
        """
        Initialize the robot environment.
        
        Args:
            mjcf_path: Path to MuJoCo MJCF XML file
            env_config_path: Path to environment config YAML
            env_config: Environment config dict (alternative to path)
            render_mode: "human" or "rgb_array"
            frame_skip: Number of simulation steps per environment step
            apply_noise: Whether to add sensor noise
        """
        super().__init__()
        
        if mujoco is None:
            raise ImportError("MuJoCo is required. Install with: pip install mujoco")
        
        self.mjcf_path = Path(mjcf_path)
        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.apply_noise = apply_noise
        
        # Load environment config
        if env_config is not None:
            self.env_config = env_config
        elif env_config_path is not None:
            with open(env_config_path) as f:
                self.env_config = yaml.safe_load(f)
        else:
            self.env_config = {}
            
        self.env_config = self.env_config.get("environment", self.env_config)
        
        # Load MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(str(self.mjcf_path))
        self.data = mujoco.MjData(self.model)
        
        # Simulation parameters
        self.dt = self.model.opt.timestep * frame_skip
        
        # Get action and observation dimensions
        self.n_actions = self.model.nu  # Number of actuators
        
        # Initialize sensors
        self.sensors = self._init_sensors()
        self.n_observations = sum(s.obs_dims for s in self.sensors)
        
        # Add joint positions to observations
        self.joint_names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(self.model.njnt)
            if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        self.n_observations += len(self.joint_names)  # Joint positions
        self.n_observations += len(self.joint_names)  # Joint velocities
        
        # Define action and observation spaces
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_actions,),
            dtype=np.float32,
        )
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.n_observations,),
            dtype=np.float32,
        )
        
        # Initialize reward composer
        reward_config = self.env_config.get("rewards", {})
        self.reward_composer = RewardComposer(reward_config, self.model, self.data)
        
        # Termination config
        self.termination_config = self.env_config.get("termination", {})
        self.fall_height = self.termination_config.get("fall_height", 0.2)
        self.max_steps = self.termination_config.get("max_steps", 1000)
        self.max_tilt_deg = self.termination_config.get("max_tilt_deg", 60)
        
        # Get reference body for termination checks
        ref_link = self.termination_config.get("reference_link", "pelvis")
        try:
            self._ref_body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, ref_link
            )
        except Exception:
            self._ref_body_id = 1
            
        # State tracking
        self.step_count = 0
        self.prev_action: Optional[np.ndarray] = None
        self.initial_qpos: Optional[np.ndarray] = None
        self.initial_qvel: Optional[np.ndarray] = None
        
        # Rendering
        self._renderer: Optional[mujoco.Renderer] = None
        self._viewer = None
        
        # Store initial state
        self._store_initial_state()
        
    def _init_sensors(self) -> list:
        """Initialize sensor objects based on config."""
        sensors = []
        sensor_config = self.env_config.get("sensors", [])
        
        for sens_conf in sensor_config:
            config = SensorConfig(
                id=sens_conf.get("id", "sensor"),
                type=sens_conf.get("type", "imu"),
                link=sens_conf.get("link", "pelvis"),
                position=sens_conf.get("position", [0, 0, 0]),
                orientation=sens_conf.get("orientation", [0, 0, 0]),
                provides=sens_conf.get("provides", []),
                obs_dims=sens_conf.get("obs_dims", 1),
                noise=sens_conf.get("noise", {}),
            )
            
            sensor_type = config.type.lower()
            
            if sensor_type in ["mpu6050", "mpu9250", "bno055", "icm20948"]:
                sensor = IMUSensor(config, self.model, self.data, self.apply_noise)
            elif sensor_type in ["fsr402", "loadcell_hx711"]:
                sensor = ForceSensor(config, self.model, self.data, self.apply_noise)
            elif sensor_type in ["vl53l0x", "hcsr04", "vl53l1x"]:
                sensor = DistanceSensor(config, self.model, self.data, self.apply_noise)
            else:
                continue
                
            sensors.append(sensor)
            
        return sensors
    
    def _store_initial_state(self) -> None:
        """Store initial joint positions and velocities."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        
        self.initial_qpos = self.data.qpos.copy()
        self.initial_qvel = self.data.qvel.copy()
        
    def _get_obs(self) -> np.ndarray:
        """Get current observation from sensors and joints."""
        obs_parts = []
        
        # Sensor readings
        for sensor in self.sensors:
            obs_parts.append(sensor.read())
            
        # Joint positions (for hinge joints only)
        joint_pos = []
        joint_vel = []
        for name in self.joint_names:
            try:
                joint_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, name
                )
                qpos_addr = self.model.jnt_qposadr[joint_id]
                qvel_addr = self.model.jnt_dofadr[joint_id]
                joint_pos.append(self.data.qpos[qpos_addr])
                joint_vel.append(self.data.qvel[qvel_addr])
            except Exception:
                joint_pos.append(0.0)
                joint_vel.append(0.0)
                
        obs_parts.append(np.array(joint_pos))
        obs_parts.append(np.array(joint_vel))
        
        return np.concatenate(obs_parts).astype(np.float32)
    
    def _check_termination(self) -> Tuple[bool, bool]:
        """
        Check if episode should terminate.
        
        Returns:
            Tuple of (terminated, truncated)
        """
        terminated = False
        truncated = False
        
        # Check height (fallen)
        height = self.data.xpos[self._ref_body_id][2]
        if height < self.fall_height:
            terminated = True
            
        # Check orientation (tilted too much)
        rot_mat = self.data.xmat[self._ref_body_id].reshape(3, 3)
        up_vector = rot_mat[:, 2]
        cos_angle = np.dot(up_vector, [0, 0, 1])
        angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        if angle_deg > self.max_tilt_deg:
            terminated = True
            
        # Check max steps (truncation)
        if self.step_count >= self.max_steps:
            truncated = True
            
        return terminated, truncated
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Run one environment step.
        
        Args:
            action: Action array of shape (n_actions,)
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Clip action to valid range
        action = np.clip(action, -1.0, 1.0)
        
        # Apply action to actuators
        self.data.ctrl[:] = action
        
        # Step simulation
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            
        self.step_count += 1
        
        # Get observation
        obs = self._get_obs()
        
        # Compute reward
        reward, reward_info = self.reward_composer.compute(action, self.prev_action)
        self.prev_action = action.copy()
        
        # Check termination
        terminated, truncated = self._check_termination()
        
        # Build info dict
        info = {
            "step": self.step_count,
            "height": self.data.xpos[self._ref_body_id][2],
            "reward_breakdown": reward_info,
        }
        
        return obs, reward, terminated, truncated, info
    
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed
            options: Additional reset options
            
        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)
        
        # Reset MuJoCo state
        mujoco.mj_resetData(self.model, self.data)
        
        # Restore initial positions
        if self.initial_qpos is not None:
            self.data.qpos[:] = self.initial_qpos.copy()
        if self.initial_qvel is not None:
            self.data.qvel[:] = self.initial_qvel.copy()
            
        # Add noise if configured
        reset_config = self.env_config.get("reset", {})
        joint_noise = reset_config.get("joint_noise", 0.0)
        if joint_noise > 0:
            noise = self.np_random.uniform(-joint_noise, joint_noise, self.data.qpos.shape)
            # Only add noise to non-freejoint positions (skip first 7 for floating base)
            if len(self.data.qpos) > 7:
                self.data.qpos[7:] += noise[7:]
        
        mujoco.mj_forward(self.model, self.data)
        
        # Reset state tracking
        self.step_count = 0
        self.prev_action = None
        
        # Reset sensors
        for sensor in self.sensors:
            sensor.reset()
            
        obs = self._get_obs()
        info = {"step": 0}
        
        return obs, info
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment.
        
        Returns:
            RGB array if render_mode is "rgb_array", else None
        """
        if self.render_mode is None:
            return None
            
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
            
        self._renderer.update_scene(self.data)
        
        if self.render_mode == "rgb_array":
            return self._renderer.render()
        elif self.render_mode == "human":
            # For human rendering, we'd use mujoco.viewer
            # but that's more complex - returning frame for now
            return self._renderer.render()
            
        return None
    
    def close(self) -> None:
        """Clean up resources."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


def make_robot_env(
    robot_name: str,
    env_name: str = "flat_ground",
    render_mode: Optional[str] = None,
    config_dir: Optional[Path] = None,
    generated_dir: Optional[Path] = None,
) -> RobotEnv:
    """
    Create a robot environment from config names.
    
    Args:
        robot_name: Name of robot config (without .yaml)
        env_name: Name of environment config (without .yaml)
        render_mode: Rendering mode
        config_dir: Directory containing configs
        generated_dir: Directory containing generated MJCF files
        
    Returns:
        Configured RobotEnv instance
    """
    # Default paths
    if config_dir is None:
        config_dir = Path("configs")
    if generated_dir is None:
        generated_dir = Path("generated/mjcf")
        
    mjcf_path = generated_dir / f"{robot_name}.xml"
    env_config_path = config_dir / "environments" / f"{env_name}.yaml"
    
    if not mjcf_path.exists():
        raise FileNotFoundError(
            f"Robot MJCF not found: {mjcf_path}\n"
            f"Run: python build_robot.py --config configs/robots/{robot_name}.yaml"
        )
        
    return RobotEnv(
        mjcf_path=mjcf_path,
        env_config_path=env_config_path if env_config_path.exists() else None,
        render_mode=render_mode,
    )
