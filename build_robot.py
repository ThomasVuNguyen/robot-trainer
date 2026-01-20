#!/usr/bin/env python3
"""
Build Robot - Generate MuJoCo MJCF from robot configuration.

Usage:
    python build_robot.py --config configs/robots/bipedal_lower.yaml
    
This will generate:
    generated/mjcf/bipedal_lower.xml
"""

import argparse
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.builder import RobotBuilder, MJCFGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Generate MuJoCo MJCF from robot configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python build_robot.py --config configs/robots/bipedal_lower.yaml
    python build_robot.py -c configs/robots/quadruped.yaml -o custom_output.xml
        """,
    )
    
    parser.add_argument(
        "-c", "--config",
        type=Path,
        required=True,
        help="Path to robot configuration YAML file",
    )
    
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output MJCF file path (default: generated/mjcf/<robot_name>.xml)",
    )
    
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        default=None,
        help="Directory containing component catalogs (default: src/builder/catalog)",
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print verbose output",
    )
    
    args = parser.parse_args()
    
    # Validate config file exists
    if not args.config.exists():
        print(f"Error: Config file not found: {args.config}")
        sys.exit(1)
        
    # Build robot spec
    print(f"Loading robot configuration: {args.config}")
    builder = RobotBuilder(catalog_dir=args.catalog_dir)
    
    try:
        robot_spec = builder.build(args.config)
    except Exception as e:
        print(f"Error building robot spec: {e}")
        sys.exit(1)
        
    if args.verbose:
        print(f"\nRobot: {robot_spec.name}")
        print(f"  Description: {robot_spec.description}")
        print(f"  Links: {len(robot_spec.links)}")
        print(f"  Servos: {len(robot_spec.servos)} ({robot_spec.num_actions} actions)")
        print(f"  Sensors: {len(robot_spec.sensors)} ({robot_spec.num_observations} observations)")
        
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        output_path = Path("generated/mjcf") / f"{robot_spec.name}.xml"
        
    # Generate MJCF
    print(f"Generating MJCF...")
    generator = MJCFGenerator(robot_spec)
    generator.save(output_path)
    
    print(f"\n✅ Generated MJCF: {output_path}")
    print(f"   Actions: {robot_spec.num_actions}")
    print(f"   Observations: {robot_spec.num_observations}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
