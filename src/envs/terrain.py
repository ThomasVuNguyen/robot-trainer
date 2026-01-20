"""
Terrain Generation.

Generate various terrain types for training environments.
"""

from enum import Enum
from typing import Optional
import numpy as np


class TerrainType(Enum):
    """Available terrain types."""
    PLANE = "plane"
    HEIGHTFIELD = "heightfield"
    STAIRS = "stairs"
    SLOPE = "slope"


def generate_terrain_mjcf(config: dict) -> str:
    """
    Generate MJCF XML for terrain.
    
    Args:
        config: Terrain configuration dict
        
    Returns:
        MJCF XML string for the terrain geom
    """
    terrain_type = config.get("type", "plane")
    
    if terrain_type == "plane":
        return _generate_plane(config)
    elif terrain_type == "heightfield":
        return _generate_heightfield(config)
    elif terrain_type == "stairs":
        return _generate_stairs(config)
    elif terrain_type == "slope":
        return _generate_slope(config)
    else:
        return _generate_plane(config)


def _generate_plane(config: dict) -> str:
    """Generate flat plane terrain."""
    size = config.get("size", [10, 10])
    friction = config.get("friction", 1.0)
    
    return f'''<geom name="ground" type="plane" size="{size[0]} {size[1]} 0.1" 
               material="grid" condim="3" friction="{friction} 0.5 0.5"/>'''


def _generate_heightfield(config: dict) -> str:
    """Generate rough terrain using heightfield."""
    size = config.get("size", [10, 10])
    rows = config.get("rows", 100)
    cols = config.get("cols", 100)
    max_height = config.get("max_height", 0.1)
    roughness = config.get("roughness", 0.5)
    
    # Generate height data
    heights = _generate_rough_heights(rows, cols, max_height, roughness)
    
    # Convert to space-separated string for MJCF
    height_str = " ".join(str(h) for h in heights.flatten())
    
    # Return heightfield asset and geom
    return f'''<hfield name="terrain" nrow="{rows}" ncol="{cols}" 
               size="{size[0]} {size[1]} {max_height} 0.1"/>
              <geom name="ground" type="hfield" hfield="terrain" 
               condim="3" friction="1.0 0.5 0.5"/>'''


def _generate_rough_heights(
    rows: int,
    cols: int,
    max_height: float,
    roughness: float
) -> np.ndarray:
    """
    Generate rough terrain heights using Perlin-like noise.
    
    Simple implementation using multiple octaves of sine waves.
    """
    x = np.linspace(0, 4 * np.pi, cols)
    y = np.linspace(0, 4 * np.pi, rows)
    xx, yy = np.meshgrid(x, y)
    
    # Multiple frequency components
    heights = np.zeros((rows, cols))
    for i in range(4):
        freq = 2 ** i
        amp = (1 / freq) * roughness
        heights += amp * np.sin(freq * xx) * np.cos(freq * yy + 0.5)
        heights += amp * np.sin(freq * yy * 0.7) * np.cos(freq * xx * 0.9)
    
    # Normalize to max height
    heights = (heights - heights.min()) / (heights.max() - heights.min())
    heights *= max_height
    
    return heights


def _generate_stairs(config: dict) -> str:
    """Generate stair terrain."""
    num_steps = config.get("num_steps", 10)
    step_width = config.get("step_width", 0.3)
    step_height = config.get("step_height", 0.05)
    total_width = config.get("total_width", 1.0)
    
    geoms = []
    for i in range(num_steps):
        y_pos = i * step_width
        z_pos = (i + 1) * step_height / 2
        height = (i + 1) * step_height
        
        geom = f'''<geom name="step_{i}" type="box" 
                   pos="0 {y_pos} {z_pos}" 
                   size="{total_width/2} {step_width/2} {height/2}"
                   rgba="0.3 0.3 0.3 1" condim="3"/>'''
        geoms.append(geom)
    
    return "\n".join(geoms)


def _generate_slope(config: dict) -> str:
    """Generate sloped terrain."""
    length = config.get("length", 5.0)
    width = config.get("width", 2.0)
    angle_deg = config.get("angle_deg", 10)
    
    # Convert angle to radians
    angle_rad = np.radians(angle_deg)
    
    # Calculate slope dimensions
    height = length * np.tan(angle_rad)
    
    return f'''<geom name="slope" type="box" 
               pos="0 {length/2} {height/2}" 
               euler="{angle_deg} 0 0"
               size="{width/2} {length/2/np.cos(angle_rad)} 0.05"
               rgba="0.3 0.3 0.3 1" condim="3"/>'''


class TerrainGenerator:
    """
    Dynamic terrain generator for runtime variation.
    
    Can be used during training to vary terrain for domain randomization.
    """
    
    def __init__(self, config: dict):
        self.config = config
        self.terrain_type = TerrainType(config.get("type", "plane"))
        
    def generate_heightfield(
        self,
        rows: int = 100,
        cols: int = 100,
        seed: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate a random heightfield.
        
        Args:
            rows: Number of rows
            cols: Number of columns
            seed: Random seed for reproducibility
            
        Returns:
            Height values as 2D numpy array
        """
        if seed is not None:
            np.random.seed(seed)
            
        max_height = self.config.get("max_height", 0.1)
        roughness = self.config.get("roughness", 0.5)
        
        return _generate_rough_heights(rows, cols, max_height, roughness)
    
    def randomize_friction(self) -> float:
        """Get randomized friction coefficient."""
        base = self.config.get("friction", 1.0)
        variation = self.config.get("friction_variation", 0.2)
        
        return base + np.random.uniform(-variation, variation)
