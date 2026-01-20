"""
Composable Reward Functions.

Each reward component can be configured via YAML and combined
into a weighted sum for the total reward.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass
class RewardConfig:
    """Configuration for a reward component."""
    name: str
    weight: float
    params: dict


class BaseReward(ABC):
    """Base class for reward components."""
    
    def __init__(self, config: RewardConfig, model: Any, data: Any):
        self.config = config
        self.model = model
        self.data = data
        self.weight = config.weight
        
    @abstractmethod
    def compute(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        """Compute the reward value (unweighted)."""
        pass
        
    def get_reward(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        """Compute weighted reward."""
        return self.weight * self.compute(action, prev_action)


class ForwardVelocityReward(BaseReward):
    """Reward for moving forward at target velocity."""
    
    def __init__(self, config: RewardConfig, model: Any, data: Any):
        super().__init__(config, model, data)
        self.target_velocity = config.params.get("target_velocity", 0.5)
        self.direction = np.array(config.params.get("direction", [0, 1, 0]))
        self.reference_link = config.params.get("reference_link", None)
        
        # Cache body ID
        self._body_id = self._find_body(self.reference_link) if self.reference_link else 1
        
    def _find_body(self, name: str) -> int:
        import mujoco
        try:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        except Exception:
            return 1
            
    def compute(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        # Get body velocity
        body_vel = self.data.cvel[self._body_id][3:6]  # Linear velocity
        
        # Project onto forward direction
        forward_vel = np.dot(body_vel, self.direction)
        
        # Direct velocity reward: positive for forward motion, zero for standing
        # Capped at target velocity to avoid rewarding too-fast movement
        reward = np.clip(forward_vel / self.target_velocity, -0.5, 1.0)
        
        return reward


class UprightBonus(BaseReward):
    """Reward for staying upright."""
    
    def __init__(self, config: RewardConfig, model: Any, data: Any):
        super().__init__(config, model, data)
        self.reference_link = config.params.get("reference_link", "pelvis")
        self.target_up = np.array(config.params.get("target_up", [0, 0, 1]))
        self.tolerance_deg = config.params.get("tolerance_deg", 30)
        
        self._body_id = self._find_body(self.reference_link)
        
    def _find_body(self, name: str) -> int:
        import mujoco
        try:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        except Exception:
            return 1
            
    def compute(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        # Get body orientation matrix
        rot_mat = self.data.xmat[self._body_id].reshape(3, 3)
        
        # Get body's up vector (local Z in world frame)
        body_up = rot_mat[:, 2]
        
        # Compute cosine of angle between body up and target up
        cos_angle = np.clip(np.dot(body_up, self.target_up), -1, 1)
        angle_deg = np.degrees(np.arccos(cos_angle))
        
        # Reward decays as angle increases
        if angle_deg < self.tolerance_deg:
            return 1.0
        else:
            return np.exp(-(angle_deg - self.tolerance_deg) / 30.0)


class HeightBonus(BaseReward):
    """Reward for maintaining target height."""
    
    def __init__(self, config: RewardConfig, model: Any, data: Any):
        super().__init__(config, model, data)
        self.reference_link = config.params.get("reference_link", "pelvis")
        self.target_height = config.params.get("target_height", 0.5)
        self.tolerance = config.params.get("tolerance", 0.1)
        
        self._body_id = self._find_body(self.reference_link)
        
    def _find_body(self, name: str) -> int:
        import mujoco
        try:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        except Exception:
            return 1
            
    def compute(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        # Get body height (Z position)
        height = self.data.xpos[self._body_id][2]
        
        # Reward based on distance from target
        error = abs(height - self.target_height)
        
        if error < self.tolerance:
            return 1.0
        else:
            return np.exp(-(error - self.tolerance) / self.tolerance)


class EnergyPenalty(BaseReward):
    """Penalty for energy consumption (action magnitude)."""
    
    def __init__(self, config: RewardConfig, model: Any, data: Any):
        super().__init__(config, model, data)
        self.measure = config.params.get("measure", "action_squared")
        
    def compute(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        if self.measure == "action_squared":
            return np.sum(action ** 2)
        elif self.measure == "action_abs":
            return np.sum(np.abs(action))
        else:
            return np.sum(action ** 2)


class SmoothnessPenalty(BaseReward):
    """Penalty for jerky motions (action changes)."""
    
    def __init__(self, config: RewardConfig, model: Any, data: Any):
        super().__init__(config, model, data)
        
    def compute(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        if prev_action is None:
            return 0.0
        
        # Penalty for large action changes
        delta = action - prev_action
        return np.sum(delta ** 2)


class AliveBonus(BaseReward):
    """Constant reward for not terminating."""
    
    def compute(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        return 1.0


class FootContactReward(BaseReward):
    """Reward for maintaining ground contact."""
    
    def __init__(self, config: RewardConfig, model: Any, data: Any):
        super().__init__(config, model, data)
        self.foot_links = config.params.get("foot_links", ["foot_left", "foot_right"])
        self.require_one_contact = config.params.get("require_one_contact", True)
        
        self._foot_body_ids = [self._find_body(name) for name in self.foot_links]
        
    def _find_body(self, name: str) -> int:
        import mujoco
        try:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        except Exception:
            return -1
            
    def compute(self, action: np.ndarray, prev_action: Optional[np.ndarray]) -> float:
        # Check contact forces on feet
        contacts = []
        for body_id in self._foot_body_ids:
            if body_id >= 0:
                force = np.linalg.norm(self.data.cfrc_ext[body_id][3:6])
                contacts.append(force > 0.1)
            else:
                contacts.append(False)
                
        if self.require_one_contact:
            # Reward if at least one foot is on ground
            return 1.0 if any(contacts) else 0.0
        else:
            # Reward based on number of contacts
            return sum(contacts) / len(contacts)


class RewardComposer:
    """
    Compose multiple reward components into a single reward.
    
    Loads reward configuration from YAML and creates appropriate
    reward component instances.
    """
    
    REWARD_CLASSES = {
        "forward_velocity": ForwardVelocityReward,
        "upright_bonus": UprightBonus,
        "height_bonus": HeightBonus,
        "energy_penalty": EnergyPenalty,
        "smoothness_penalty": SmoothnessPenalty,
        "alive_bonus": AliveBonus,
        "foot_contact_reward": FootContactReward,
    }
    
    def __init__(self, config: dict, model: Any, data: Any):
        """
        Initialize the reward composer.
        
        Args:
            config: Reward configuration dictionary from YAML
            model: MuJoCo model
            data: MuJoCo data
        """
        self.model = model
        self.data = data
        self.components: list[BaseReward] = []
        
        self._load_components(config)
        
    def _load_components(self, config: dict) -> None:
        """Load reward components from config."""
        for name, params in config.items():
            if name not in self.REWARD_CLASSES:
                print(f"Warning: Unknown reward component '{name}'")
                continue
                
            reward_config = RewardConfig(
                name=name,
                weight=params.get("weight", 1.0),
                params=params,
            )
            
            reward_class = self.REWARD_CLASSES[name]
            component = reward_class(reward_config, self.model, self.data)
            self.components.append(component)
            
    def compute(
        self,
        action: np.ndarray,
        prev_action: Optional[np.ndarray] = None
    ) -> tuple[float, dict]:
        """
        Compute total reward and component breakdown.
        
        Args:
            action: Current action
            prev_action: Previous action (for smoothness)
            
        Returns:
            Tuple of (total_reward, reward_breakdown_dict)
        """
        total = 0.0
        breakdown = {}
        
        for component in self.components:
            reward = component.get_reward(action, prev_action)
            total += reward
            breakdown[component.config.name] = reward
            
        return total, breakdown
