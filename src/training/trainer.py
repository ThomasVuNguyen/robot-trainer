"""
Training Orchestrator.

Main training loop that coordinates environments, PPO, and dashboard.
"""

import time
from pathlib import Path
from typing import Optional, Callable
from collections import deque

import numpy as np
import yaml
import torch

from .networks import ActorCritic, create_actor_critic
from .ppo import PPO
from .buffer import RolloutBuffer
from .vec_env import DummyVecEnv, make_vec_env


class Trainer:
    """
    Main training orchestrator.
    
    Manages the training loop, checkpointing, logging, and dashboard.
    """
    
    def __init__(
        self,
        env_fn: Callable,
        config_path: Optional[Path] = None,
        config: Optional[dict] = None,
        checkpoint_dir: Optional[Path] = None,
        log_dir: Optional[Path] = None,
        device: str = "auto",
    ):
        """
        Initialize the trainer.
        
        Args:
            env_fn: Callable that creates an environment
            config_path: Path to training config YAML
            config: Training config dict (alternative to path)
            checkpoint_dir: Directory for checkpoints
            log_dir: Directory for logs
            device: Device for training (auto/cpu/cuda)
        """
        # Load config
        if config is not None:
            self.config = config
        elif config_path is not None:
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}
            
        self.config = self.config.get("training", self.config)
        
        # Set device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        print(f"Using device: {self.device}")
        
        # Hyperparameters
        hp = self.config.get("hyperparameters", {})
        self.learning_rate = hp.get("learning_rate", 3e-4)
        self.n_steps = hp.get("n_steps", 2048)
        self.batch_size = hp.get("batch_size", 64)
        self.n_epochs = hp.get("n_epochs", 10)
        self.gamma = hp.get("gamma", 0.99)
        self.gae_lambda = hp.get("gae_lambda", 0.95)
        self.clip_epsilon = hp.get("clip_epsilon", 0.2)
        self.value_loss_coef = hp.get("value_loss_coef", 0.5)
        self.entropy_coef = hp.get("entropy_coef", 0.01)
        self.max_grad_norm = hp.get("max_grad_norm", 0.5)
        
        # Environment settings
        env_config = self.config.get("environment", {})
        self.n_envs = env_config.get("num_envs", 4)
        self.seed = env_config.get("seed", 42)
        
        # Schedule
        schedule = self.config.get("schedule", {})
        self.total_timesteps = schedule.get("total_timesteps", 1_000_000)
        self.eval_frequency = schedule.get("eval_frequency", 10_000)
        self.save_frequency = schedule.get("save_frequency", 50_000)
        self.log_frequency = schedule.get("log_frequency", 1000)
        
        # Directories
        self.checkpoint_dir = Path(checkpoint_dir or "checkpoints")
        self.log_dir = Path(log_dir or "logs")
        self.recording_dir = Path("recordings")
        
        # Create environments
        print(f"Creating {self.n_envs} parallel environments...")
        self.env_fn = env_fn
        self.envs = make_vec_env(env_fn, self.n_envs, self.seed, use_subprocess=False)
        
        # Get dimensions
        self.obs_dim = self.envs.observation_space.shape[0]
        self.action_dim = self.envs.action_space.shape[0]
        
        print(f"Observation dim: {self.obs_dim}")
        print(f"Action dim: {self.action_dim}")
        
        # Create model
        self.model = create_actor_critic(self.obs_dim, self.action_dim, self.config)
        self.model.to(self.device)
        
        # Create PPO
        self.ppo = PPO(
            model=self.model,
            learning_rate=self.learning_rate,
            clip_epsilon=self.clip_epsilon,
            value_loss_coef=self.value_loss_coef,
            entropy_coef=self.entropy_coef,
            max_grad_norm=self.max_grad_norm,
            n_epochs=self.n_epochs,
            batch_size=self.batch_size,
            device=self.device,
        )
        
        # Create rollout buffer
        self.buffer = RolloutBuffer(
            buffer_size=self.n_steps,
            n_envs=self.n_envs,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            device=self.device,
        )
        
        # Training state
        self.global_step = 0
        self.episode_count = 0
        self.best_reward = float("-inf")
        
        # Episode tracking
        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        
        # Dashboard (enabled by default)
        self.dashboard = None
        self.dashboard_enabled = self.config.get("dashboard", {}).get("enabled", True)
        
        # Render environment for video streaming (separate from training envs)
        self.render_env = None
        self.render_obs = None
        self.video_frame_interval = 10  # Render every N steps (reduces overhead)
        self.last_render_step = 0
        
    def _collect_rollout(self, obs: np.ndarray) -> np.ndarray:
        """
        Collect a rollout of experience.
        
        Args:
            obs: Current observations [n_envs, obs_dim]
            
        Returns:
            Final observations after rollout
        """
        self.buffer.reset()
        
        for step in range(self.n_steps):
            # Get action from policy
            action, log_prob, value = self.ppo.get_action(obs)
            
            # Step environments
            next_obs, rewards, terminateds, truncateds, infos = self.envs.step(action)
            dones = np.logical_or(terminateds, truncateds).astype(np.float32)
            
            # Store transition
            self.buffer.add(obs, action, rewards, dones, value, log_prob)
            
            # Track episodes
            for i, info in enumerate(infos):
                if info.get("episode_done", False):
                    final_info = info.get("final_info", {})
                    ep_reward = final_info.get("episode_reward", sum(rewards))
                    ep_length = final_info.get("step", self.n_steps)
                    
                    self.episode_rewards.append(ep_reward)
                    self.episode_lengths.append(ep_length)
                    self.episode_count += 1
                    
            obs = next_obs
            self.global_step += self.n_envs
            
            # Render video frame during rollout for continuous updates
            if self.dashboard is not None and step % 10 == 0:
                self._render_frame()
                # Send live progress update
                if step % 100 == 0:
                    self.dashboard.update_metrics({
                        "step": self.global_step,
                        "episode": self.episode_count,
                        "mean_reward": np.mean(self.episode_rewards) if self.episode_rewards else 0,
                        "mean_length": np.mean(self.episode_lengths) if self.episode_lengths else 0,
                        "fps": 0,  # Updated at log time
                    })
            
        # Compute advantages
        last_values = self.ppo.get_value(obs)
        last_dones = dones
        self.buffer.compute_returns_and_advantages(last_values, last_dones)
        
        return obs
        
    def train(self, total_timesteps: Optional[int] = None):
        """
        Run the main training loop.
        
        Args:
            total_timesteps: Override total timesteps from config
        """
        if total_timesteps is not None:
            self.total_timesteps = total_timesteps
            
        # Create directories
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.recording_dir.mkdir(parents=True, exist_ok=True)
        
        # Start dashboard if enabled
        if self.dashboard_enabled:
            self._start_dashboard()
            
        print(f"\nStarting training for {self.total_timesteps:,} timesteps...")
        print(f"  Parallel envs: {self.n_envs}")
        print(f"  Steps per rollout: {self.n_steps}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Epochs per update: {self.n_epochs}")
        print()
        
        # Initialize
        obs, _ = self.envs.reset(seed=self.seed)
        start_time = time.time()
        num_updates = max(1, self.total_timesteps // (self.n_steps * self.n_envs))
        
        for update in range(num_updates):
            # Update learning rate
            progress = update / num_updates
            self.ppo.update_learning_rate(progress)
            
            # Collect rollout
            obs = self._collect_rollout(obs)
            
            # PPO update
            train_metrics = self.ppo.update(self.buffer)
            
            # Logging
            if self.global_step % self.log_frequency < self.n_steps * self.n_envs:
                elapsed = time.time() - start_time
                fps = self.global_step / elapsed
                
                mean_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0
                mean_length = np.mean(self.episode_lengths) if self.episode_lengths else 0
                
                print(f"Step {self.global_step:,} | "
                      f"Episodes: {self.episode_count} | "
                      f"Reward: {mean_reward:.2f} | "
                      f"Length: {mean_length:.1f} | "
                      f"FPS: {fps:.0f} | "
                      f"Loss: {train_metrics['policy_loss']:.4f}")
                
                # Send to dashboard
                if self.dashboard is not None:
                    self._update_dashboard({
                        "step": self.global_step,
                        "episode": self.episode_count,
                        "mean_reward": mean_reward,
                        "mean_length": mean_length,
                        "fps": fps,
                        **train_metrics,
                    })
                    
            # Checkpointing
            if self.global_step % self.save_frequency < self.n_steps * self.n_envs:
                self._save_checkpoint()
                
        # Final save
        self._save_checkpoint(name="final")
        
        # Cleanup
        if self.dashboard is not None:
            self._stop_dashboard()
            
        elapsed = time.time() - start_time
        print(f"\nTraining complete!")
        print(f"  Total steps: {self.global_step:,}")
        print(f"  Total episodes: {self.episode_count}")
        print(f"  Total time: {elapsed:.1f}s")
        print(f"  Final reward: {np.mean(self.episode_rewards):.2f}")
        
    def _save_checkpoint(self, name: Optional[str] = None):
        """Save a training checkpoint."""
        if name is None:
            name = f"step_{self.global_step}"
            
        path = self.checkpoint_dir / f"{name}.pt"
        
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.ppo.optimizer.state_dict(),
            "global_step": self.global_step,
            "episode_count": self.episode_count,
            "best_reward": self.best_reward,
        }, path)
        
        print(f"  Saved checkpoint: {path}")
        
        # Save best model
        mean_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0
        if mean_reward > self.best_reward:
            self.best_reward = mean_reward
            best_path = self.checkpoint_dir / "best.pt"
            torch.save({
                "model_state_dict": self.model.state_dict(),
                "global_step": self.global_step,
                "best_reward": self.best_reward,
            }, best_path)
            print(f"  New best model! Reward: {mean_reward:.2f}")
            
    def load_checkpoint(self, path: Path):
        """Load a training checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.ppo.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint.get("global_step", 0)
        self.episode_count = checkpoint.get("episode_count", 0)
        self.best_reward = checkpoint.get("best_reward", float("-inf"))
        
        print(f"Loaded checkpoint: {path}")
        print(f"  Step: {self.global_step}")
        print(f"  Best reward: {self.best_reward:.2f}")
        
    def _start_dashboard(self):
        """Start the web dashboard."""
        try:
            from ..dashboard import DashboardServer
            
            dashboard_config = self.config.get("dashboard", {})
            port = dashboard_config.get("port", 1306)
            
            self.dashboard = DashboardServer(port=port)
            self.dashboard.start()
            
            print(f"Dashboard started at http://localhost:{port}")
            
            # Initialize render environment for video
            self._init_render_env()
        except ImportError:
            print("Dashboard not available (missing dependencies)")
            self.dashboard = None
    
    def _init_render_env(self):
        """Initialize a separate environment for rendering."""
        import os
        
        # Use OSMesa for software rendering (no GPU/X11 required)
        if "DISPLAY" not in os.environ:
            os.environ["MUJOCO_GL"] = "osmesa"
        
        try:
            # Create render env with rgb_array mode
            env = self.env_fn()
            # Set render mode to rgb_array
            env.render_mode = "rgb_array"
            self.render_env = env
            self.render_obs, _ = self.render_env.reset()
            
            # Test rendering
            test_frame = self.render_env.render()
            if test_frame is not None:
                print("  Video streaming enabled")
            else:
                print("  Warning: Render returned None, video disabled")
                self.render_env.close()
                self.render_env = None
        except Exception as e:
            print(f"  Warning: Could not initialize render environment: {e}")
            print("  Video streaming disabled (try: apt install libegl1-mesa libgl1-mesa-glx)")
            self.render_env = None
            
    def _render_frame(self):
        """Render a frame and send to dashboard."""
        if self.render_env is None or self.dashboard is None:
            return
        
        try:
            # Step render environment multiple times for smoother motion
            for _ in range(5):
                # Get action from policy (deterministic for visualization)
                obs_tensor = torch.FloatTensor(self.render_obs).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action, _, _ = self.model.policy.get_action(obs_tensor, deterministic=True)
                action = action.cpu().numpy().squeeze()
                
                # Step the render environment
                self.render_obs, _, terminated, truncated, _ = self.render_env.step(action)
                
                if terminated or truncated:
                    self.render_obs, _ = self.render_env.reset()
                
            # Render frame
            frame = self.render_env.render()
            if frame is not None:
                self.dashboard.update_frame(frame)
        except Exception:
            pass  # Silently ignore render errors
            
    def _stop_dashboard(self):
        """Stop the web dashboard."""
        if self.dashboard is not None:
            self.dashboard.stop()
            
    def _update_dashboard(self, metrics: dict):
        """Send metrics to dashboard."""
        if self.dashboard is not None:
            self.dashboard.update_metrics(metrics)
            self._render_frame()  # Render video frame with each metrics update
            
    def close(self):
        """Clean up resources."""
        self.envs.close()
        if self.render_env is not None:
            self.render_env.close()
        if self.dashboard is not None:
            self._stop_dashboard()
