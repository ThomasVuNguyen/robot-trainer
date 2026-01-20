"""
MJCF Generator - Generate MuJoCo XML from robot specifications.

Converts RobotSpec objects into valid MJCF XML that MuJoCo can load.
"""

import math
from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET
from xml.dom import minidom

from .robot_builder import RobotSpec, LinkSpec, ServoSpec, SensorSpec


class MJCFGenerator:
    """
    Generate MuJoCo MJCF XML from robot specifications.
    
    Creates a complete MJCF file with bodies, joints, actuators,
    and sensors based on the provided RobotSpec.
    """
    
    def __init__(self, robot_spec: RobotSpec):
        """
        Initialize the MJCF generator.
        
        Args:
            robot_spec: The robot specification to convert
        """
        self.robot = robot_spec
        self._link_map: dict[str, LinkSpec] = {
            link.id: link for link in robot_spec.links
        }
        self._servo_map: dict[str, ServoSpec] = {
            servo.link: servo for servo in robot_spec.servos
        }
        
    def generate(self) -> str:
        """
        Generate the complete MJCF XML string.
        
        Returns:
            Formatted MJCF XML string
        """
        root = ET.Element("mujoco", model=self.robot.name)
        
        # Add compiler settings
        self._add_compiler(root)
        
        # Add default settings
        self._add_defaults(root)
        
        # Add visual settings
        self._add_visual(root)
        
        # Add assets (textures, materials)
        self._add_assets(root)
        
        # Add worldbody with robot structure
        worldbody = ET.SubElement(root, "worldbody")
        self._add_ground(worldbody)
        self._add_robot_bodies(worldbody)
        
        # Add actuators
        self._add_actuators(root)
        
        # Add sensors
        self._add_sensors(root)
        
        # Format and return
        return self._prettify(root)
    
    def _add_compiler(self, root: ET.Element) -> None:
        """Add compiler settings."""
        ET.SubElement(root, "compiler", {
            "angle": "degree",
            "coordinate": "local",
            "inertiafromgeom": "true",
        })
        
    def _add_defaults(self, root: ET.Element) -> None:
        """Add default settings for joints, geoms, etc."""
        default = ET.SubElement(root, "default")
        
        # Joint defaults
        ET.SubElement(default, "joint", {
            "armature": "0.01",
            "damping": "0.1",
            "limited": "true",
        })
        
        # Geom defaults
        ET.SubElement(default, "geom", {
            "condim": "3",
            "friction": "1.0 0.5 0.5",
            "margin": "0.001",
        })
        
        # Motor defaults
        ET.SubElement(default, "motor", {
            "ctrllimited": "true",
            "ctrlrange": "-1 1",
        })
        
    def _add_visual(self, root: ET.Element) -> None:
        """Add visual settings."""
        visual = ET.SubElement(root, "visual")
        
        ET.SubElement(visual, "headlight", {
            "ambient": "0.3 0.3 0.3",
            "diffuse": "0.6 0.6 0.6",
            "specular": "0.1 0.1 0.1",
        })
        
        ET.SubElement(visual, "rgba", {
            "haze": "0.15 0.25 0.35 1",
        })
        
    def _add_assets(self, root: ET.Element) -> None:
        """Add textures and materials."""
        asset = ET.SubElement(root, "asset")
        
        # Ground texture
        ET.SubElement(asset, "texture", {
            "name": "grid",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.1 0.2 0.3",
            "rgb2": "0.2 0.3 0.4",
            "width": "512",
            "height": "512",
        })
        
        ET.SubElement(asset, "material", {
            "name": "grid",
            "texture": "grid",
            "texrepeat": "5 5",
            "reflectance": "0.2",
        })
        
        # Robot materials
        ET.SubElement(asset, "material", {
            "name": "robot_body",
            "rgba": "0.3 0.3 0.8 1",
        })
        
        ET.SubElement(asset, "material", {
            "name": "robot_limb",
            "rgba": "0.4 0.4 0.4 1",
        })
        
    def _add_ground(self, worldbody: ET.Element) -> None:
        """Add ground plane."""
        ET.SubElement(worldbody, "geom", {
            "name": "ground",
            "type": "plane",
            "size": "10 10 0.1",
            "material": "grid",
            "condim": "3",
        })
        
        # Add lighting
        ET.SubElement(worldbody, "light", {
            "name": "spotlight",
            "mode": "targetbodycom",
            "target": self._get_root_link().id,
            "pos": "0 -1 2",
            "diffuse": "0.8 0.8 0.8",
        })
        
    def _get_root_link(self) -> LinkSpec:
        """Get the root link (no parent)."""
        for link in self.robot.links:
            if link.parent is None:
                return link
        raise ValueError("No root link found (link with parent=None)")
    
    def _add_robot_bodies(self, worldbody: ET.Element) -> None:
        """Add all robot bodies recursively."""
        root_link = self._get_root_link()
        self._add_body_recursive(worldbody, root_link, is_root=True)
        
    def _add_body_recursive(
        self,
        parent: ET.Element,
        link: LinkSpec,
        is_root: bool = False
    ) -> None:
        """Add a body and its children recursively."""
        # Create body element
        body = ET.SubElement(parent, "body", name=link.id)
        
        # Set position
        pos = " ".join(str(p) for p in link.position)
        body.set("pos", pos)
        
        # Add freejoint for root body
        if is_root:
            ET.SubElement(body, "freejoint", name=f"{link.id}_root")
        
        # Add geometry based on shape
        geom_attrs = {
            "name": f"{link.id}_geom",
            "mass": str(link.mass),
            "rgba": " ".join(str(c) for c in link.color),
        }
        
        if link.shape == "box":
            geom_attrs["type"] = "box"
            geom_attrs["size"] = " ".join(str(s / 2) for s in link.size)  # MuJoCo uses half-sizes
        elif link.shape == "sphere":
            geom_attrs["type"] = "sphere"
            geom_attrs["size"] = str(link.size[0])
        elif link.shape == "capsule":
            geom_attrs["type"] = "capsule"
            geom_attrs["size"] = f"{link.size[0]} {link.size[1]}"
            geom_attrs["fromto"] = f"0 0 {-link.size[1]} 0 0 {link.size[1]}"
        elif link.shape == "cylinder":
            geom_attrs["type"] = "cylinder"
            geom_attrs["size"] = " ".join(str(s) for s in link.size[:2])
        else:
            geom_attrs["type"] = "box"
            geom_attrs["size"] = " ".join(str(s / 2) for s in link.size)
            
        ET.SubElement(body, "geom", geom_attrs)
        
        # Add sites for sensors attached to this link
        for sens in self.robot.sensors:
            if sens.link == link.id:
                site_pos = " ".join(str(p) for p in sens.position)
                ET.SubElement(body, "site", {
                    "name": f"{sens.id}_site",
                    "pos": site_pos,
                    "size": "0.01",
                })
        
        # Add joint if this link has a servo
        if link.id in self._servo_map:
            servo = self._servo_map[link.id]
            
            # Convert angle range to radians
            range_rad = [math.radians(a) for a in servo.angle_range]
            
            ET.SubElement(body, "joint", {
                "name": servo.id,
                "type": "hinge",
                "axis": " ".join(str(a) for a in servo.axis),
                "range": f"{range_rad[0]:.4f} {range_rad[1]:.4f}",
                "ref": str(math.radians(servo.initial_angle)),
            })
        
        # Add child bodies
        for child_link in self.robot.links:
            if child_link.parent == link.id:
                self._add_body_recursive(body, child_link)
                
    def _add_actuators(self, root: ET.Element) -> None:
        """Add motor actuators for all servos."""
        actuator = ET.SubElement(root, "actuator")
        
        for servo in self.robot.servos:
            # Calculate gear ratio from torque spec
            # MuJoCo torque = gear * ctrl, ctrl in [-1, 1]
            # servo torque in kg*cm, convert to N*m: * 0.0981
            max_torque_nm = servo.torque_kg_cm * 0.0981
            
            ET.SubElement(actuator, "motor", {
                "name": f"{servo.id}_motor",
                "joint": servo.id,
                "gear": str(max_torque_nm),
                "ctrllimited": "true",
                "ctrlrange": "-1 1",
            })
            
    def _add_sensors(self, root: ET.Element) -> None:
        """Add sensor elements."""
        sensor = ET.SubElement(root, "sensor")
        
        for sens in self.robot.sensors:
            if "orientation" in sens.provides or "angular_velocity" in sens.provides:
                # IMU sensors
                ET.SubElement(sensor, "framequat", {
                    "name": f"{sens.id}_quat",
                    "objtype": "body",
                    "objname": sens.link,
                })
                
                ET.SubElement(sensor, "gyro", {
                    "name": f"{sens.id}_gyro",
                    "site": f"{sens.id}_site",
                })
                
                ET.SubElement(sensor, "accelerometer", {
                    "name": f"{sens.id}_accel",
                    "site": f"{sens.id}_site",
                })
                
            if "force" in sens.provides or "contact" in sens.provides:
                # Force sensor
                ET.SubElement(sensor, "touch", {
                    "name": f"{sens.id}_touch",
                    "site": f"{sens.id}_site",
                })
                
            if "distance" in sens.provides:
                # Range sensor
                ET.SubElement(sensor, "rangefinder", {
                    "name": f"{sens.id}_range",
                    "site": f"{sens.id}_site",
                })
                
        # Add joint position sensors for all servos
        for servo in self.robot.servos:
            ET.SubElement(sensor, "jointpos", {
                "name": f"{servo.id}_pos",
                "joint": servo.id,
            })
            
            ET.SubElement(sensor, "jointvel", {
                "name": f"{servo.id}_vel",
                "joint": servo.id,
            })
            
    def _prettify(self, elem: ET.Element) -> str:
        """Return a pretty-printed XML string."""
        rough_string = ET.tostring(elem, encoding="unicode")
        reparsed = minidom.parseString(rough_string)
        return reparsed.toprettyxml(indent="  ")
    
    def save(self, output_path: Path) -> None:
        """
        Generate and save the MJCF XML to a file.
        
        Args:
            output_path: Path to save the XML file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        xml_string = self.generate()
        
        with open(output_path, "w") as f:
            f.write(xml_string)
            
        print(f"Saved MJCF to: {output_path}")


def generate_mjcf(robot_spec: RobotSpec, output_path: Optional[Path] = None) -> str:
    """
    Convenience function to generate MJCF from a robot spec.
    
    Args:
        robot_spec: The robot specification
        output_path: Optional path to save the XML
        
    Returns:
        The generated MJCF XML string
    """
    generator = MJCFGenerator(robot_spec)
    xml_string = generator.generate()
    
    if output_path:
        generator.save(output_path)
        
    return xml_string
