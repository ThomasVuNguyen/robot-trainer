#!/usr/bin/env python3
"""
Explore Onshape assembly data to understand what's available.
"""

import os
import json
import sys

# Add onshape-to-robot to path
sys.path.insert(0, '/root/robot-trainer/onshape-to-robot')

from onshape_to_robot.onshape_api.client import Client

# Test assembly URL
# https://cad.onshape.com/documents/78e7c7b08debadaead44fb90/w/ae51d62d8d1d45a0fba9bc2e/e/71a70b681bf9c883e8d637a6
DOCUMENT_ID = "78e7c7b08debadaead44fb90"
WORKSPACE_ID = "ae51d62d8d1d45a0fba9bc2e"
ELEMENT_ID = "71a70b681bf9c883e8d637a6"

# Config with credentials
CONFIG_PATH = "/root/robot-trainer/generated/beewalker_onshape/config.json"


def main():
    print("Connecting to Onshape API...")
    client = Client(creds=CONFIG_PATH)
    
    print(f"\nFetching assembly: {ELEMENT_ID}")
    assembly = client.get_assembly(
        DOCUMENT_ID, WORKSPACE_ID, ELEMENT_ID, 
        wmv="w", configuration="default"
    )
    
    # Print basic structure
    print("\n" + "="*60)
    print("ASSEMBLY STRUCTURE")
    print("="*60)
    
    root = assembly["rootAssembly"]
    
    # Instances (parts)
    print(f"\n📦 INSTANCES ({len(root['instances'])} total):")
    for inst in root["instances"]:
        print(f"  - {inst['name']} (type: {inst['type']}, id: {inst['id'][:8]}...)")
    
    # Features (mates)
    print(f"\n🔗 FEATURES/MATES ({len(root['features'])} total):")
    for feat in root["features"]:
        ftype = feat["featureType"]
        data = feat.get("featureData", {})
        name = data.get("name", "unnamed")
        mtype = data.get("mateType", "N/A")
        suppressed = feat.get("suppressed", False)
        
        status = "❌" if suppressed else "✅"
        print(f"  {status} {name}")
        print(f"      type: {ftype}, mateType: {mtype}")
        
        # Show mated entities
        if "matedEntities" in data:
            for i, entity in enumerate(data["matedEntities"]):
                occ = entity.get("matedOccurrence", [])
                print(f"      entity[{i}]: {occ}")
    
    # Save full JSON for inspection
    output_path = "/root/robot-trainer/generated/test_assembly_data.json"
    with open(output_path, "w") as f:
        json.dump(assembly, f, indent=2)
    print(f"\n💾 Full assembly data saved to: {output_path}")


if __name__ == "__main__":
    main()
