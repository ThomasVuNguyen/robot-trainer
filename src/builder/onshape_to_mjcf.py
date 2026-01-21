#!/usr/bin/env python3
"""
Native Onshape → MuJoCo Converter

Converts an Onshape assembly to MuJoCo MJCF by:
1. Fetching all parts and mates from Onshape API
2. Auto-detecting joints from CYLINDRICAL/REVOLUTE mates
3. Building kinematic tree and generating MJCF

Usage:
    python onshape_to_mjcf.py --url "https://cad.onshape.com/..." --output ./output_dir/
"""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

# Add onshape-to-robot for API client
sys.path.insert(0, '/root/robot-trainer/onshape-to-robot')
from onshape_to_robot.onshape_api.client import Client

# PLA density for mass estimation
PLA_DENSITY = 1250  # kg/m³


@dataclass
class Part:
    """A part in the assembly."""
    id: str
    name: str
    position: np.ndarray  # World position [x, y, z]
    rotation: np.ndarray  # Rotation matrix 3x3
    mesh_path: Optional[str] = None
    mass: float = 0.001  # Default 1g if unknown
    

@dataclass 
class Joint:
    """A joint between two parts."""
    name: str
    joint_type: str  # "hinge" or "slide"
    parent_id: str
    child_id: str
    position: np.ndarray  # Joint position in world frame
    axis: np.ndarray  # Joint axis in world frame
    

@dataclass
class Body:
    """A body in the kinematic tree (may contain multiple merged parts)."""
    name: str
    parts: list = field(default_factory=list)
    parent: Optional['Body'] = None
    children: list = field(default_factory=list)
    joint: Optional[Joint] = None


class OnshapeToMJCF:
    """Converts Onshape assembly to MuJoCo MJCF."""
    
    def __init__(self, config_path: str):
        """Initialize with path to Onshape credentials config."""
        self.client = Client(creds=config_path)
        self.parts: dict[str, Part] = {}
        self.joints: list[Joint] = []
        self.bodies: dict[str, Body] = {}
        
    def parse_url(self, url: str) -> tuple[str, str, str]:
        """Parse Onshape URL into document_id, workspace_id, element_id."""
        pattern = r"documents/([^/]+)/w/([^/]+)/e/([^/]+)"
        match = re.search(pattern, url)
        if not match:
            raise ValueError(f"Invalid Onshape URL: {url}")
        return match.groups()
    
    def fetch_assembly(self, url: str):
        """Fetch assembly data from Onshape."""
        doc_id, workspace_id, element_id = self.parse_url(url)
        
        print(f"Fetching assembly from Onshape...")
        assembly = self.client.get_assembly(
            doc_id, workspace_id, element_id,
            wmv="w", configuration="default"
        )
        
        root = assembly["rootAssembly"]
        
        # Parse instances (parts)
        print(f"  Found {len(root['instances'])} parts")
        for inst in root["instances"]:
            if inst["type"] != "Part" or inst["suppressed"]:
                continue
                
            # Get occurrence to find world transform
            occ_path = (inst["id"],)
            occ = None
            for o in root.get("occurrences", []):
                if tuple(o["path"]) == occ_path:
                    occ = o
                    break
            
            if occ:
                transform = np.array(occ["transform"]).reshape(4, 4)
                position = transform[:3, 3]
                rotation = transform[:3, :3]
            else:
                position = np.zeros(3)
                rotation = np.eye(3)
            
            self.parts[inst["id"]] = Part(
                id=inst["id"],
                name=self._clean_name(inst["name"]),
                position=position,
                rotation=rotation
            )
        
        # Parse features (mates)
        print(f"  Found {len(root['features'])} mates")
        for feat in root["features"]:
            if feat["featureType"] != "mate" or feat["suppressed"]:
                continue
                
            data = feat.get("featureData", {})
            mate_type = data.get("mateType", "")
            entities = data.get("matedEntities", [])
            
            if len(entities) != 2:
                continue
                
            part_a_id = entities[0]["matedOccurrence"][0] if entities[0]["matedOccurrence"] else None
            part_b_id = entities[1]["matedOccurrence"][0] if entities[1]["matedOccurrence"] else None
            
            if not part_a_id or not part_b_id:
                continue
            
            # Determine joint type from mate type
            if mate_type in ("CYLINDRICAL", "REVOLUTE"):
                joint_type = "hinge"
            elif mate_type == "SLIDER":
                joint_type = "slide"
            elif mate_type == "FASTENED":
                # Merge parts into same body (handled later)
                self._merge_parts(part_a_id, part_b_id)
                continue
            else:
                # PLANAR and others are constraints, not joints
                continue
            
            # Extract joint position and axis from mate CS
            cs = entities[0]["matedCS"]
            joint_pos = np.array(cs["origin"])
            joint_axis = np.array(cs["zAxis"])  # Z is typically rotation axis
            
            # Determine parent/child (simpler: first occurrence is parent)
            joint_name = self._make_joint_name(data.get("name", "joint"), part_a_id, part_b_id)
            
            self.joints.append(Joint(
                name=joint_name,
                joint_type=joint_type,
                parent_id=part_a_id,
                child_id=part_b_id,
                position=joint_pos,
                axis=joint_axis
            ))
            
            print(f"    + Joint: {joint_name} ({joint_type}) - {mate_type}")
        
        return assembly
    
    def _clean_name(self, name: str) -> str:
        """Clean part name for use in MJCF."""
        # Remove <1>, <2> etc suffixes
        name = re.sub(r'\s*<\d+>\s*$', '', name)
        # Replace spaces and special chars
        name = re.sub(r'[^a-zA-Z0-9_]', '_', name)
        return name.lower()
    
    def _make_joint_name(self, mate_name: str, part_a: str, part_b: str) -> str:
        """Generate a joint name."""
        name = self._clean_name(mate_name)
        if not name or name == "unnamed":
            # Use part names
            a_name = self.parts.get(part_a, Part(part_a, "a", np.zeros(3), np.eye(3))).name
            b_name = self.parts.get(part_b, Part(part_b, "b", np.zeros(3), np.eye(3))).name
            name = f"joint_{a_name}_{b_name}"
        return name
    
    def _merge_parts(self, part_a_id: str, part_b_id: str):
        """Mark two parts as belonging to the same rigid body."""
        # For now, just track which parts should be merged
        # This will be used when building the kinematic tree
        pass
    
    def download_meshes(self, assembly_data: dict, output_dir: str):
        """Download STL meshes for all parts."""
        meshes_dir = os.path.join(output_dir, "meshes")
        os.makedirs(meshes_dir, exist_ok=True)
        
        root = assembly_data["rootAssembly"]
        doc_id = root["documentId"]
        microversion = root["documentMicroversion"]
        
        print(f"Downloading meshes to {meshes_dir}...")
        
        for inst in root["instances"]:
            if inst["type"] != "Part" or inst["suppressed"]:
                continue
                
            part_id = inst["id"]
            if part_id not in self.parts:
                continue
                
            part = self.parts[part_id]
            filename = f"{part.name}.stl"
            filepath = os.path.join(meshes_dir, filename)
            
            try:
                stl_data = self.client.part_studio_stl_m(
                    did=inst["documentId"],
                    wmvid=inst["documentMicroversion"],
                    eid=inst["elementId"],
                    partid=inst["partId"],
                    wmv="m",
                    configuration=inst.get("configuration", "default"),
                    linked_document_id=doc_id
                )
                
                with open(filepath, "wb") as f:
                    f.write(stl_data)
                
                part.mesh_path = f"meshes/{filename}"
                print(f"    ✓ {filename}")
                
                # Try to get mass from volume
                try:
                    mass_props = self.client.part_mass_properties(
                        did=inst["documentId"],
                        wmvid=inst["documentMicroversion"],
                        eid=inst["elementId"],
                        partid=inst["partId"],
                        wmv="m",
                        configuration=inst.get("configuration", "default"),
                        linked_document_id=doc_id
                    )
                    if inst["partId"] in mass_props.get("bodies", {}):
                        body_props = mass_props["bodies"][inst["partId"]]
                        mass = body_props.get("mass", [0])[0]
                        if mass < 1e-9:
                            # Use volume with PLA density
                            volume = body_props.get("volume", [0])[0]
                            if volume > 0:
                                mass = volume * PLA_DENSITY
                        part.mass = max(mass, 0.001)  # Minimum 1g
                except Exception:
                    pass
                    
            except Exception as e:
                print(f"    ✗ {filename}: {e}")
    
    def build_kinematic_tree(self):
        """Build kinematic tree from joints."""
        # Create a body for each part initially
        for part_id, part in self.parts.items():
            self.bodies[part_id] = Body(name=part.name, parts=[part])
        
        # Find root (part with no joint making it a child)
        child_ids = {j.child_id for j in self.joints}
        root_ids = [pid for pid in self.parts.keys() if pid not in child_ids]
        
        if not root_ids:
            # No clear root, use first part
            root_ids = [list(self.parts.keys())[0]] if self.parts else []
        
        # Build tree structure
        for joint in self.joints:
            if joint.parent_id in self.bodies and joint.child_id in self.bodies:
                parent_body = self.bodies[joint.parent_id]
                child_body = self.bodies[joint.child_id]
                child_body.parent = parent_body
                child_body.joint = joint
                parent_body.children.append(child_body)
        
        return root_ids
    
    def generate_mjcf(self, output_dir: str, model_name: str = "robot"):
        """Generate MuJoCo MJCF file."""
        root_ids = self.build_kinematic_tree()
        
        mjcf_path = os.path.join(output_dir, f"{model_name}.xml")
        
        print(f"Generating MJCF: {mjcf_path}")
        
        xml_lines = [
            '<?xml version="1.0" ?>',
            f'<mujoco model="{model_name}">',
            '  <compiler angle="degree" coordinate="local" meshdir="meshes"/>',
            '  <default>',
            '    <joint armature="0.01" damping="1.0" limited="true"/>',
            '    <geom condim="3" friction="1.0 0.5 0.5"/>',
            '    <motor ctrllimited="true" ctrlrange="-1 1"/>',
            '  </default>',
            '',
            '  <asset>',
        ]
        
        # Add mesh assets
        for part in self.parts.values():
            if part.mesh_path:
                mesh_file = os.path.basename(part.mesh_path)
                xml_lines.append(f'    <mesh name="{part.name}" file="{mesh_file}"/>')
        
        xml_lines.extend([
            '    <texture name="grid" type="2d" builtin="checker" rgb1="0.1 0.2 0.3" rgb2="0.2 0.3 0.4" width="512" height="512"/>',
            '    <material name="grid" texture="grid" texrepeat="5 5" reflectance="0.2"/>',
            '  </asset>',
            '',
            '  <worldbody>',
            '    <geom name="ground" type="plane" size="2 2 0.1" material="grid"/>',
            '    <light name="light" pos="0 0 2" dir="0 0 -1"/>',
            '',
        ])
        
        # Add bodies recursively
        if root_ids:
            root_body = self.bodies.get(root_ids[0])
            if root_body:
                self._add_body_xml(xml_lines, root_body, indent=4, is_root=True)
        
        xml_lines.extend([
            '  </worldbody>',
            '',
            '  <actuator>',
        ])
        
        # Add actuators for each joint
        for joint in self.joints:
            if joint.joint_type == "hinge":
                xml_lines.append(f'    <motor name="motor_{joint.name}" joint="{joint.name}" gear="1"/>')
        
        xml_lines.extend([
            '  </actuator>',
            '</mujoco>',
        ])
        
        with open(mjcf_path, "w") as f:
            f.write("\n".join(xml_lines))
        
        print(f"  ✓ Generated {mjcf_path}")
        return mjcf_path
    
    def _add_body_xml(self, lines: list, body: Body, indent: int, is_root: bool = False):
        """Recursively add body XML."""
        ind = " " * indent
        
        # Get first part for position
        part = body.parts[0] if body.parts else None
        if not part:
            return
        
        pos_str = " ".join(f"{p:.6f}" for p in part.position)
        
        lines.append(f'{ind}<body name="{body.name}" pos="{pos_str}">')
        
        # Add freejoint for root
        if is_root:
            lines.append(f'{ind}  <freejoint name="root"/>')
        
        # Add joint if this body has one
        if body.joint:
            joint = body.joint
            # Joint position relative to body
            joint_pos = joint.position - part.position
            pos_str = " ".join(f"{p:.6f}" for p in joint_pos)
            axis_str = " ".join(f"{a:.6f}" for a in joint.axis)
            
            if joint.joint_type == "hinge":
                lines.append(f'{ind}  <joint name="{joint.name}" type="hinge" pos="{pos_str}" axis="{axis_str}" range="-120 120"/>')
            elif joint.joint_type == "slide":
                lines.append(f'{ind}  <joint name="{joint.name}" type="slide" pos="{pos_str}" axis="{axis_str}" range="-0.1 0.1"/>')
        
        # Add geometry for each part in this body
        for p in body.parts:
            if p.mesh_path:
                lines.append(f'{ind}  <geom name="{p.name}_geom" type="mesh" mesh="{p.name}" mass="{p.mass:.6f}"/>')
        
        # Recursively add children
        for child in body.children:
            self._add_body_xml(lines, child, indent + 2)
        
        lines.append(f'{ind}</body>')
    
    def convert(self, url: str, output_dir: str):
        """Full conversion pipeline."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Fetch assembly
        assembly = self.fetch_assembly(url)
        
        # Download meshes
        self.download_meshes(assembly, output_dir)
        
        # Generate MJCF
        self.generate_mjcf(output_dir)
        
        print(f"\n✅ Conversion complete!")
        print(f"   Output: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Convert Onshape assembly to MuJoCo MJCF")
    parser.add_argument("--url", required=True, help="Onshape assembly URL")
    parser.add_argument("--output", default="./output", help="Output directory")
    parser.add_argument("--config", default="/root/robot-trainer/generated/beewalker_onshape/config.json",
                        help="Path to Onshape credentials config")
    args = parser.parse_args()
    
    converter = OnshapeToMJCF(args.config)
    converter.convert(args.url, args.output)


if __name__ == "__main__":
    main()
