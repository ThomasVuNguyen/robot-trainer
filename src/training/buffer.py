"""
Rollout Buffer for PPO.

Stores experience during rollouts and computes advantages
using Generalized Advantage Estimation (GAE).
"""

from typing import Generator, NamedTuple, Optional

import numpy as np
import torch


class RolloutBatch(NamedTuple):
    """Batch of rollout data for training."""
    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    values: torch.Tensor


class RolloutBuffer:
    """
    Buffer to store rollout data for PPO training.
    
    Supports vectorized environments (multiple parallel envs).
    """
    
    def __init__(
        self,
        buffer_size: int,
        n_envs: int,
        obs_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ):
        """
        Initialize the rollout buffer.
        
        Args:
            buffer_size: Number of steps per environment to store
            n_envs: Number of parallel environments
            obs_dim: Observation dimension
            action_dim: Action dimension
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            device: Device for tensors
        """
        self.buffer_size = buffer_size
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        
        # Storage arrays
        self.observations = np.zeros((buffer_size, n_envs, obs_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, n_envs, action_dim), dtype=np.float32)
        self.rewards = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.dones = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.values = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.log_probs = np.zeros((buffer_size, n_envs), dtype=np.float32)
        
        # Computed advantages and returns
        self.advantages = np.zeros((buffer_size, n_envs), dtype=np.float32)
        self.returns = np.zeros((buffer_size, n_envs), dtype=np.float32)
        
        self.pos = 0
        self.full = False
        
    def reset(self):
        """Reset the buffer."""
        self.pos = 0
        self.full = False
        
    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        value: np.ndarray,
        log_prob: np.ndarray,
    ):
        """
        Add a transition to the buffer.
        
        Args:
            obs: Observations [n_envs, obs_dim]
            action: Actions [n_envs, action_dim]
            reward: Rewards [n_envs]
            done: Done flags [n_envs]
            value: State values [n_envs]
            log_prob: Log probabilities [n_envs]
        """
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            
    def compute_returns_and_advantages(
        self,
        last_values: np.ndarray,
        last_dones: np.ndarray,
    ):
        """
        Compute returns and advantages using GAE.
        
        Args:
            last_values: Values for final state [n_envs]
            last_dones: Done flags for final state [n_envs]
        """
        last_gae_lam = 0
        
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - last_dones
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_values = self.values[step + 1]
                
            delta = (
                self.rewards[step]
                + self.gamma * next_values * next_non_terminal
                - self.values[step]
            )
            
            last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
            
        self.returns = self.advantages + self.values
        
    def get(
        self,
        batch_size: Optional[int] = None
    ) -> Generator[RolloutBatch, None, None]:
        """
        Generate batches for training.
        
        Args:
            batch_size: Size of minibatches. If None, return all data.
            
        Yields:
            RolloutBatch instances
        """
        # Flatten the buffer
        total_size = self.buffer_size * self.n_envs
        
        indices = np.arange(total_size)
        np.random.shuffle(indices)
        
        # Flatten all arrays
        obs = self.observations.reshape(total_size, self.obs_dim)
        actions = self.actions.reshape(total_size, self.action_dim)
        log_probs = self.log_probs.reshape(total_size)
        advantages = self.advantages.reshape(total_size)
        returns = self.returns.reshape(total_size)
        values = self.values.reshape(total_size)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        if batch_size is None:
            batch_size = total_size
            
        start = 0
        while start < total_size:
            end = min(start + batch_size, total_size)
            batch_indices = indices[start:end]
            
            yield RolloutBatch(
                observations=torch.tensor(obs[batch_indices], device=self.device),
                actions=torch.tensor(actions[batch_indices], device=self.device),
                old_log_probs=torch.tensor(log_probs[batch_indices], device=self.device),
                advantages=torch.tensor(advantages[batch_indices], device=self.device),
                returns=torch.tensor(returns[batch_indices], device=self.device),
                values=torch.tensor(values[batch_indices], device=self.device),
            )
            
            start = end
            
    def get_all(self) -> RolloutBatch:
        """Get all data as a single batch."""
        total_size = self.buffer_size * self.n_envs
        
        obs = self.observations.reshape(total_size, self.obs_dim)
        actions = self.actions.reshape(total_size, self.action_dim)
        log_probs = self.log_probs.reshape(total_size)
        advantages = self.advantages.reshape(total_size)
        returns = self.returns.reshape(total_size)
        values = self.values.reshape(total_size)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return RolloutBatch(
            observations=torch.tensor(obs, device=self.device),
            actions=torch.tensor(actions, device=self.device),
            old_log_probs=torch.tensor(log_probs, device=self.device),
            advantages=torch.tensor(advantages, device=self.device),
            returns=torch.tensor(returns, device=self.device),
            values=torch.tensor(values, device=self.device),
        )
