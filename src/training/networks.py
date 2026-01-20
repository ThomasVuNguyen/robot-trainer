"""
Neural Network Architectures for Robot Control.

Implements small MLP networks suitable for deployment on
Raspberry Pi Pico (~2KB int8).
"""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0):
    """Initialize layer weights with orthogonal initialization."""
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class PolicyNetwork(nn.Module):
    """
    Policy network (actor) for continuous control.
    
    Uses small MLP architecture suitable for Pico deployment.
    Outputs mean and log_std for Gaussian action distribution.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [32, 32],
        activation: str = "relu",
        log_std_init: float = 0.0,
    ):
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_sizes = hidden_sizes
        
        # Build layers
        layers = []
        prev_size = obs_dim
        
        for hidden_size in hidden_sizes:
            layers.append(layer_init(nn.Linear(prev_size, hidden_size)))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            else:
                layers.append(nn.ReLU())
            prev_size = hidden_size
            
        self.net = nn.Sequential(*layers)
        
        # Mean output
        self.mean_layer = layer_init(nn.Linear(prev_size, action_dim), std=0.01)
        
        # Log standard deviation (learnable parameter)
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)
        
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            obs: Observations [batch, obs_dim]
            
        Returns:
            Tuple of (action_mean, action_log_std)
        """
        hidden = self.net(obs)
        mean = self.mean_layer(hidden)
        log_std = self.log_std.expand_as(mean)
        
        return mean, log_std
    
    def get_action(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.
        
        Args:
            obs: Observations [batch, obs_dim]
            deterministic: If True, return mean action
            
        Returns:
            Tuple of (action, log_prob, entropy)
        """
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        
        if deterministic:
            action = mean
        else:
            dist = Normal(mean, std)
            action = dist.rsample()  # Reparameterization trick
            
        # Clamp action to [-1, 1]
        action = torch.tanh(action)
        
        # Calculate log probability with tanh correction
        log_prob = self._log_prob_tanh(mean, std, action)
        
        # Entropy of the distribution
        entropy = (0.5 + 0.5 * np.log(2 * np.pi) + log_std).sum(dim=-1)
        
        return action, log_prob, entropy
    
    def _log_prob_tanh(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate log probability accounting for tanh squashing."""
        dist = Normal(mean, std)
        
        # Inverse tanh to get pre-squash action
        # Clamp to avoid numerical issues
        action_clipped = torch.clamp(action, -0.999, 0.999)
        pre_tanh = 0.5 * (torch.log1p(action_clipped) - torch.log1p(-action_clipped))
        
        # Log prob of pre-squash action
        log_prob = dist.log_prob(pre_tanh)
        
        # Correction for tanh squashing
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        
        return log_prob.sum(dim=-1)
    
    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability and entropy of given actions.
        
        Used during PPO update.
        """
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        
        log_prob = self._log_prob_tanh(mean, std, actions)
        entropy = (0.5 + 0.5 * np.log(2 * np.pi) + log_std).sum(dim=-1)
        
        return log_prob, entropy
    
    def count_parameters(self) -> int:
        """Count total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def estimate_size_bytes(self, dtype: str = "float32") -> int:
        """Estimate model size in bytes."""
        n_params = self.count_parameters()
        if dtype == "float32":
            return n_params * 4
        elif dtype == "int8":
            return n_params
        else:
            return n_params * 4


class ValueNetwork(nn.Module):
    """
    Value network (critic) for state value estimation.
    
    Can be larger than policy since it's not deployed to Pico.
    """
    
    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: List[int] = [64, 64],
        activation: str = "relu",
    ):
        super().__init__()
        
        layers = []
        prev_size = obs_dim
        
        for hidden_size in hidden_sizes:
            layers.append(layer_init(nn.Linear(prev_size, hidden_size)))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            else:
                layers.append(nn.ReLU())
            prev_size = hidden_size
            
        layers.append(layer_init(nn.Linear(prev_size, 1), std=1.0))
        
        self.net = nn.Sequential(*layers)
        
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            obs: Observations [batch, obs_dim]
            
        Returns:
            State values [batch, 1]
        """
        return self.net(obs)


class ActorCritic(nn.Module):
    """
    Combined actor-critic network.
    
    Shares some layers between policy and value for efficiency.
    """
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        policy_hidden: List[int] = [32, 32],
        value_hidden: List[int] = [64, 64],
        activation: str = "relu",
    ):
        super().__init__()
        
        self.policy = PolicyNetwork(obs_dim, action_dim, policy_hidden, activation)
        self.value = ValueNetwork(obs_dim, value_hidden, activation)
        
    def forward(
        self,
        obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for both policy and value.
        
        Args:
            obs: Observations [batch, obs_dim]
            
        Returns:
            Tuple of (action_mean, action_log_std, value)
        """
        mean, log_std = self.policy(obs)
        value = self.value(obs)
        
        return mean, log_std, value
    
    def get_action_and_value(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ):
        """Get action, log_prob, entropy, and value."""
        action, log_prob, entropy = self.policy.get_action(obs, deterministic)
        value = self.value(obs)
        
        return action, log_prob, entropy, value
    
    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Get state value only."""
        return self.value(obs)
    
    def policy_parameters(self):
        """Return policy parameters only (for export)."""
        return self.policy.parameters()
    
    def value_parameters(self):
        """Return value parameters only."""
        return self.value.parameters()
    
    def count_policy_parameters(self) -> int:
        """Count policy network parameters."""
        return self.policy.count_parameters()


def create_actor_critic(
    obs_dim: int,
    action_dim: int,
    config: dict,
) -> ActorCritic:
    """
    Create actor-critic from config.
    
    Args:
        obs_dim: Observation dimension
        action_dim: Action dimension
        config: Training config dict
        
    Returns:
        ActorCritic model
    """
    network_config = config.get("network", {})
    
    policy_hidden = network_config.get("hidden_layers", [32, 32])
    value_hidden = network_config.get("value_hidden_layers", [64, 64])
    activation = network_config.get("activation", "relu")
    
    model = ActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        policy_hidden=policy_hidden,
        value_hidden=value_hidden,
        activation=activation,
    )
    
    # Print model info
    policy_params = model.count_policy_parameters()
    policy_size_kb = policy_params * 4 / 1024  # float32
    policy_size_int8_kb = policy_params / 1024  # int8
    
    print(f"Policy network:")
    print(f"  Architecture: {obs_dim} -> {policy_hidden} -> {action_dim}")
    print(f"  Parameters: {policy_params:,}")
    print(f"  Size (float32): {policy_size_kb:.2f} KB")
    print(f"  Size (int8): {policy_size_int8_kb:.2f} KB")
    
    return model
