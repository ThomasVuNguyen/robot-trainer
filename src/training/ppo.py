"""
PPO Algorithm Implementation.

Proximal Policy Optimization with clipped surrogate objective.
"""

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .networks import ActorCritic
from .buffer import RolloutBuffer, RolloutBatch


class PPO:
    """
    Proximal Policy Optimization algorithm.
    
    Implements the clipped surrogate objective with
    value function loss and entropy bonus.
    """
    
    def __init__(
        self,
        model: ActorCritic,
        learning_rate: float = 3e-4,
        clip_epsilon: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        n_epochs: int = 10,
        batch_size: int = 64,
        device: str = "cpu",
    ):
        """
        Initialize PPO.
        
        Args:
            model: ActorCritic model
            learning_rate: Learning rate
            clip_epsilon: PPO clipping parameter
            value_loss_coef: Coefficient for value loss
            entropy_coef: Coefficient for entropy bonus
            max_grad_norm: Maximum gradient norm for clipping
            n_epochs: Number of epochs per update
            batch_size: Minibatch size
            device: Device for training
        """
        self.model = model
        self.clip_epsilon = clip_epsilon
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = device
        
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Learning rate scheduler
        self._initial_lr = learning_rate
        self._current_lr = learning_rate
        
    def update_learning_rate(self, progress: float):
        """
        Update learning rate based on training progress.
        
        Args:
            progress: Training progress (0 to 1)
        """
        # Linear decay
        self._current_lr = self._initial_lr * (1 - progress)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self._current_lr
            
    def update(self, buffer: RolloutBuffer) -> Dict[str, float]:
        """
        Perform PPO update.
        
        Args:
            buffer: Filled rollout buffer
            
        Returns:
            Dictionary of training metrics
        """
        # Track metrics
        policy_losses = []
        value_losses = []
        entropy_losses = []
        clip_fractions = []
        approx_kls = []
        
        for epoch in range(self.n_epochs):
            for batch in buffer.get(self.batch_size):
                metrics = self._update_batch(batch)
                
                policy_losses.append(metrics["policy_loss"])
                value_losses.append(metrics["value_loss"])
                entropy_losses.append(metrics["entropy"])
                clip_fractions.append(metrics["clip_fraction"])
                approx_kls.append(metrics["approx_kl"])
                
        return {
            "policy_loss": np.mean(policy_losses),
            "value_loss": np.mean(value_losses),
            "entropy": np.mean(entropy_losses),
            "clip_fraction": np.mean(clip_fractions),
            "approx_kl": np.mean(approx_kls),
            "learning_rate": self._current_lr,
        }
        
    def _update_batch(self, batch: RolloutBatch) -> Dict[str, float]:
        """Update on a single batch."""
        obs = batch.observations
        actions = batch.actions
        old_log_probs = batch.old_log_probs
        advantages = batch.advantages
        returns = batch.returns
        
        # Get current policy outputs
        new_log_probs, entropy = self.model.policy.evaluate_actions(obs, actions)
        values = self.model.get_value(obs).squeeze(-1)
        
        # Policy loss with clipping
        ratio = torch.exp(new_log_probs - old_log_probs)
        
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Value loss
        value_loss = nn.functional.mse_loss(values, returns)
        
        # Entropy loss (negative because we want to maximize entropy)
        entropy_loss = -entropy.mean()
        
        # Total loss
        loss = (
            policy_loss
            + self.value_loss_coef * value_loss
            + self.entropy_coef * entropy_loss
        )
        
        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        
        self.optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            clip_fraction = (torch.abs(ratio - 1) > self.clip_epsilon).float().mean().item()
            approx_kl = (old_log_probs - new_log_probs).mean().item()
            
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": -entropy_loss.item(),
            "clip_fraction": clip_fraction,
            "approx_kl": approx_kl,
        }
        
    def get_action(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get action from policy.
        
        Args:
            obs: Observations [batch, obs_dim]
            deterministic: Use deterministic action
            
        Returns:
            Tuple of (action, log_prob, value)
        """
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
            
            action, log_prob, _, value = self.model.get_action_and_value(
                obs_tensor, deterministic
            )
            
            return (
                action.cpu().numpy(),
                log_prob.cpu().numpy(),
                value.cpu().numpy().squeeze(-1),
            )
            
    def get_value(self, obs: np.ndarray) -> np.ndarray:
        """Get state value."""
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
            value = self.model.get_value(obs_tensor)
            return value.cpu().numpy().squeeze(-1)
            
    def save(self, path: str):
        """Save model and optimizer state."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)
        
    def load(self, path: str):
        """Load model and optimizer state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
