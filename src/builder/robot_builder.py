"""
Robot Builder - Convert YAML robot configurations to MuJoCo MJCF XML.

This module loads robot definitions from YAML files and generates
valid MJCF XML that can be loaded by MuJoCo for simulation.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class ServoSpec:
    """Specification for a servo actuator."""
    id: str
    type: str
    link: str
    axis: list[float]
    channel: int
    angle_range: list[float]
    initial_angle: float = 0.0
    
    # Resolved from catalog
    torque_kg_cm: float = 0.0
    speed_sec_60deg: float = 0.0
    mass_g: float = 0.0
    kp: float = 50.0
    kd: float = 5.0


@dataclass
class SensorSpec:
    """Specification for a sensor."""
    id: str
    type: str
    link: str
    position: list[float] = field(default_factory=lambda: [0, 0, 0])
    orientation: list[float] = field(default_factory=lambda: [0, 0, 0])
    pin: Optional[str] = None
    
    # Resolved from catalog
    provides: list[str] = field(default_factory=list)
    obs_dims: int = 0
    noise: dict = field(default_factory=dict)


@dataclass
class LinkSpec:
    """Specification for a body link."""
    id: str
    parent: Optional[str]
    shape: str
    size: list[float]
    mass: float
    color: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5, 1.0])
    position: list[float] = field(default_factory=lambda: [0, 0, 0])


@dataclass
class RobotSpec:
    """Complete robot specification."""
    name: str
    description: str
    links: list[LinkSpec]
    servos: list[ServoSpec]
    sensors: list[SensorSpec]
    hardware: dict = field(default_factory=dict)
    
    @property
    def num_actions(self) -> int:
        """Number of action dimensions (servo count)."""
        return len(self.servos)
    
    @property
    def num_observations(self) -> int:
        """Total observation dimensions from all sensors."""
        obs = sum(s.obs_dims for s in self.sensors)
        # Add joint positions (one per servo)
        obs += len(self.servos)
        return obs


class RobotBuilder:
    """
    Build robot specifications from YAML configuration files.
    
    Loads the robot config and resolves servo/sensor types from
    the component catalogs.
    """
    
    def __init__(self, catalog_dir: Optional[Path] = None):
        """
        Initialize the robot builder.
        
        Args:
            catalog_dir: Directory containing servos.yaml and sensors.yaml
        """
        if catalog_dir is None:
            # Default to package catalog
            catalog_dir = Path(__file__).parent / "catalog"
        
        self.catalog_dir = Path(catalog_dir)
        self.servo_catalog = self._load_catalog("servos.yaml")
        self.sensor_catalog = self._load_catalog("sensors.yaml")
        
    def _load_catalog(self, filename: str) -> dict:
        """Load a component catalog YAML file."""
        path = self.catalog_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Catalog not found: {path}")
        
        with open(path) as f:
            return yaml.safe_load(f)
    
    def _resolve_servo(self, servo_config: dict) -> ServoSpec:
        """Resolve a servo configuration with catalog specs."""
        servo_type = servo_config["type"]
        catalog_entry = self.servo_catalog.get("servos", {}).get(servo_type)
        
        if catalog_entry is None:
            raise ValueError(f"Unknown servo type: {servo_type}")
        
        # Get simulation defaults
        sim_defaults = self.servo_catalog.get("simulation_defaults", {})
        
        return ServoSpec(
            id=servo_config["id"],
            type=servo_type,
            link=servo_config["link"],
            axis=servo_config.get("axis", [1, 0, 0]),
            channel=servo_config["channel"],
            angle_range=servo_config.get("angle_range", catalog_entry.get("angle_range", [-90, 90])),
            initial_angle=servo_config.get("initial_angle", 0.0),
            torque_kg_cm=catalog_entry.get("torque_kg_cm", 10.0),
            speed_sec_60deg=catalog_entry.get("speed_sec_60deg", 0.15),
            mass_g=catalog_entry.get("mass_g", 50.0),
            kp=sim_defaults.get("kp", 50.0),
            kd=sim_defaults.get("kd", 5.0),
        )
    
    def _resolve_sensor(self, sensor_config: dict) -> SensorSpec:
        """Resolve a sensor configuration with catalog specs."""
        sensor_type = sensor_config["type"]
        catalog_entry = self.sensor_catalog.get("sensors", {}).get(sensor_type)
        
        if catalog_entry is None:
            raise ValueError(f"Unknown sensor type: {sensor_type}")
        
        return SensorSpec(
            id=sensor_config["id"],
            type=sensor_type,
            link=sensor_config["link"],
            position=sensor_config.get("position", [0, 0, 0]),
            orientation=sensor_config.get("orientation", [0, 0, 0]),
            pin=sensor_config.get("pin"),
            provides=catalog_entry.get("provides", []),
            obs_dims=catalog_entry.get("obs_dims", 1),
            noise=catalog_entry.get("noise", {}),
        )
    
    def _parse_link(self, link_config: dict) -> LinkSpec:
        """Parse a link configuration."""
        return LinkSpec(
            id=link_config["id"],
            parent=link_config.get("parent"),
            shape=link_config["shape"],
            size=link_config["size"],
            mass=link_config["mass"],
            color=link_config.get("color", [0.5, 0.5, 0.5, 1.0]),
            position=link_config.get("position", [0, 0, 0]),
        )
    
    def build(self, config_path: Path) -> RobotSpec:
        """
        Build a RobotSpec from a YAML configuration file.
        
        Args:
            config_path: Path to the robot YAML config
            
        Returns:
            Complete RobotSpec with resolved components
        """
        config_path = Path(config_path)
        
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        robot_config = config.get("robot", config)
        
        # Parse links
        links = [
            self._parse_link(link)
            for link in robot_config.get("links", [])
        ]
        
        # Resolve servos from catalog
        servos = [
            self._resolve_servo(servo)
            for servo in robot_config.get("servos", [])
        ]
        
        # Resolve sensors from catalog
        sensors = [
            self._resolve_sensor(sensor)
            for sensor in robot_config.get("sensors", [])
        ]
        
        return RobotSpec(
            name=robot_config.get("name", "unnamed_robot"),
            description=robot_config.get("description", ""),
            links=links,
            servos=servos,
            sensors=sensors,
            hardware=config.get("hardware", {}),
        )
    
    def build_from_dict(self, config: dict) -> RobotSpec:
        """
        Build a RobotSpec from a configuration dictionary.
        
        Args:
            config: Robot configuration dictionary
            
        Returns:
            Complete RobotSpec with resolved components
        """
        robot_config = config.get("robot", config)
        
        links = [
            self._parse_link(link)
            for link in robot_config.get("links", [])
        ]
        
        servos = [
            self._resolve_servo(servo)
            for servo in robot_config.get("servos", [])
        ]
        
        sensors = [
            self._resolve_sensor(sensor)
            for sensor in robot_config.get("sensors", [])
        ]
        
        return RobotSpec(
            name=robot_config.get("name", "unnamed_robot"),
            description=robot_config.get("description", ""),
            links=links,
            servos=servos,
            sensors=sensors,
            hardware=config.get("hardware", {}),
        )
