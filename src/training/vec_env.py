"""
Vectorized Environment Wrapper.

Run multiple environments in parallel for efficient training.
"""

from typing import List, Optional, Tuple, Callable
import multiprocessing as mp
from multiprocessing import Process, Pipe

import numpy as np
import gymnasium as gym


def _worker(
    remote,
    parent_remote,
    env_fn: Callable,
):
    """Worker process for running an environment."""
    parent_remote.close()
    env = env_fn()
    
    while True:
        try:
            cmd, data = remote.recv()
            
            if cmd == "step":
                obs, reward, terminated, truncated, info = env.step(data)
                # Auto-reset on done
                if terminated or truncated:
                    final_obs = obs
                    final_info = info
                    obs, info = env.reset()
                    info["final_observation"] = final_obs
                    info["final_info"] = final_info
                    info["episode_done"] = True
                else:
                    info["episode_done"] = False
                remote.send((obs, reward, terminated, truncated, info))
                
            elif cmd == "reset":
                obs, info = env.reset(seed=data)
                remote.send((obs, info))
                
            elif cmd == "render":
                remote.send(env.render())
                
            elif cmd == "close":
                env.close()
                remote.close()
                break
                
            elif cmd == "get_spaces":
                remote.send((env.observation_space, env.action_space))
                
        except EOFError:
            break


class VecEnv:
    """
    Vectorized environment running multiple envs in parallel.
    
    Uses multiprocessing for true parallelism.
    """
    
    def __init__(
        self,
        env_fns: List[Callable],
        start_method: str = "forkserver",
    ):
        """
        Initialize vectorized environment.
        
        Args:
            env_fns: List of callables that create environments
            start_method: Multiprocessing start method
        """
        self.n_envs = len(env_fns)
        self.waiting = False
        self.closed = False
        
        # Set up multiprocessing
        ctx = mp.get_context(start_method)
        
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.n_envs)])
        
        self.processes = []
        for work_remote, remote, env_fn in zip(self.work_remotes, self.remotes, env_fns):
            process = ctx.Process(target=_worker, args=(work_remote, remote, env_fn))
            process.daemon = True
            process.start()
            self.processes.append(process)
            work_remote.close()
            
        # Get spaces
        self.remotes[0].send(("get_spaces", None))
        self.observation_space, self.action_space = self.remotes[0].recv()
        
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List]:
        """
        Step all environments.
        
        Args:
            actions: Actions array [n_envs, action_dim]
            
        Returns:
            Tuple of (obs, rewards, terminateds, truncateds, infos)
        """
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
            
        results = [remote.recv() for remote in self.remotes]
        
        obs, rewards, terminateds, truncateds, infos = zip(*results)
        
        return (
            np.array(obs),
            np.array(rewards),
            np.array(terminateds),
            np.array(truncateds),
            list(infos),
        )
        
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, List]:
        """
        Reset all environments.
        
        Args:
            seed: Optional seed (incremented for each env)
            
        Returns:
            Tuple of (obs, infos)
        """
        for i, remote in enumerate(self.remotes):
            env_seed = seed + i if seed is not None else None
            remote.send(("reset", env_seed))
            
        results = [remote.recv() for remote in self.remotes]
        obs, infos = zip(*results)
        
        return np.array(obs), list(infos)
        
    def render(self) -> List[np.ndarray]:
        """Render all environments."""
        for remote in self.remotes:
            remote.send(("render", None))
            
        return [remote.recv() for remote in self.remotes]
        
    def close(self):
        """Close all environments."""
        if self.closed:
            return
            
        for remote in self.remotes:
            remote.send(("close", None))
            
        for process in self.processes:
            process.join()
            
        self.closed = True


class DummyVecEnv:
    """
    Dummy vectorized environment that runs sequentially.
    
    Useful for debugging or when multiprocessing isn't available.
    """
    
    def __init__(self, env_fns: List[Callable]):
        """
        Initialize dummy vectorized environment.
        
        Args:
            env_fns: List of callables that create environments
        """
        self.envs = [fn() for fn in env_fns]
        self.n_envs = len(self.envs)
        
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        
    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List]:
        """Step all environments sequentially."""
        obs_list = []
        reward_list = []
        terminated_list = []
        truncated_list = []
        info_list = []
        
        for env, action in zip(self.envs, actions):
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                final_obs = obs
                final_info = info
                obs, info = env.reset()
                info["final_observation"] = final_obs
                info["final_info"] = final_info
                info["episode_done"] = True
            else:
                info["episode_done"] = False
                
            obs_list.append(obs)
            reward_list.append(reward)
            terminated_list.append(terminated)
            truncated_list.append(truncated)
            info_list.append(info)
            
        return (
            np.array(obs_list),
            np.array(reward_list),
            np.array(terminated_list),
            np.array(truncated_list),
            info_list,
        )
        
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, List]:
        """Reset all environments."""
        obs_list = []
        info_list = []
        
        for i, env in enumerate(self.envs):
            env_seed = seed + i if seed is not None else None
            obs, info = env.reset(seed=env_seed)
            obs_list.append(obs)
            info_list.append(info)
            
        return np.array(obs_list), info_list
        
    def render(self) -> List[Optional[np.ndarray]]:
        """Render all environments."""
        return [env.render() for env in self.envs]
        
    def close(self):
        """Close all environments."""
        for env in self.envs:
            env.close()


def make_vec_env(
    env_fn: Callable,
    n_envs: int,
    seed: int = 0,
    use_subprocess: bool = True,
) -> VecEnv | DummyVecEnv:
    """
    Create a vectorized environment.
    
    Args:
        env_fn: Callable that creates an environment
        n_envs: Number of environments
        seed: Base random seed
        use_subprocess: Whether to use multiprocessing
        
    Returns:
        Vectorized environment
    """
    env_fns = [lambda: env_fn() for _ in range(n_envs)]
    
    if use_subprocess and n_envs > 1:
        try:
            return VecEnv(env_fns, start_method="forkserver")
        except Exception:
            # Fall back to spawn if forkserver fails
            try:
                return VecEnv(env_fns, start_method="spawn")
            except Exception:
                pass
                
    return DummyVecEnv(env_fns)
