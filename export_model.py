#!/usr/bin/env python3
"""
Export Model - Convert trained models for Pico deployment.

Usage:
    python export_model.py --checkpoint checkpoints/bipedal_lower/best.pt
    
This will generate:
    generated/models/policy.onnx
    generated/models/model_weights.h
    pico/src/model_weights.h (copied)
"""

import argparse
from pathlib import Path
import sys
import shutil

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

import torch


def main():
    parser = argparse.ArgumentParser(
        description="Export trained model for Pico deployment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python export_model.py --checkpoint checkpoints/bipedal_lower/best.pt
    python export_model.py -c best.pt --output generated/models --no-quantize
        """,
    )
    
    parser.add_argument(
        "-c", "--checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint (.pt file)",
    )
    
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("generated/models"),
        help="Output directory for exported models",
    )
    
    parser.add_argument(
        "--obs-dim",
        type=int,
        default=None,
        help="Observation dimension (auto-detected if not specified)",
    )
    
    parser.add_argument(
        "--action-dim",
        type=int,
        default=None,
        help="Action dimension (auto-detected if not specified)",
    )
    
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Don't quantize to int8 (keep float32)",
    )
    
    parser.add_argument(
        "--no-onnx",
        action="store_true",
        help="Skip ONNX export",
    )
    
    parser.add_argument(
        "--copy-to-pico",
        action="store_true",
        default=True,
        help="Copy header to pico/src/ directory",
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output",
    )
    
    args = parser.parse_args()
    
    # Validate checkpoint exists
    if not args.checkpoint.exists():
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
        
    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading checkpoint: {args.checkpoint}")
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    
    # Detect if this is a full checkpoint or just model weights
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        print(f"  Loaded from full checkpoint (step {checkpoint.get('global_step', 'unknown')})")
    else:
        state_dict = checkpoint
        print("  Loaded raw state dict")
        
    # Try to infer model architecture from state dict
    obs_dim, action_dim, hidden_sizes = _infer_architecture(state_dict)
    
    if args.obs_dim:
        obs_dim = args.obs_dim
    if args.action_dim:
        action_dim = args.action_dim
        
    if obs_dim is None or action_dim is None:
        print("Error: Could not infer model dimensions. Please specify --obs-dim and --action-dim")
        sys.exit(1)
        
    print(f"  Observation dim: {obs_dim}")
    print(f"  Action dim: {action_dim}")
    print(f"  Hidden layers: {hidden_sizes}")
    
    # Recreate model
    from src.training.networks import ActorCritic
    
    model = ActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        policy_hidden=hidden_sizes,
        value_hidden=[64, 64],  # Value network not exported
    )
    
    # Load weights (handle partial loading)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        # Try loading just policy weights
        policy_state = {
            k.replace("policy.", ""): v 
            for k, v in state_dict.items() 
            if k.startswith("policy.")
        }
        model.policy.load_state_dict(policy_state)
        
    model.eval()
    
    # Export to ONNX
    if not args.no_onnx:
        print("\nExporting to ONNX...")
        from src.export.onnx_export import export_to_onnx, verify_onnx_output, get_onnx_model_size
        
        onnx_path = args.output / "policy.onnx"
        export_to_onnx(model, obs_dim, action_dim, onnx_path)
        
        if args.verbose:
            verify_onnx_output(model, onnx_path, obs_dim)
            
        file_size, n_params = get_onnx_model_size(onnx_path)
        print(f"  ONNX size: {file_size / 1024:.2f} KB ({n_params:,} parameters)")
        
        # Quantize ONNX
        if not args.no_quantize:
            print("\nQuantizing ONNX model...")
            from src.export.quantize import quantize_model
            
            quantized_path = quantize_model(onnx_path)
            
    # Export to C
    print("\nExporting to C...")
    from src.export.c_export import export_to_c
    
    header_path, source_path = export_to_c(
        model,
        args.output,
        model_name="policy",
        quantize=not args.no_quantize,
    )
    
    # Copy to pico directory
    if args.copy_to_pico:
        pico_src = Path("pico/src")
        if pico_src.exists():
            shutil.copy(header_path, pico_src / "model_weights.h")
            shutil.copy(source_path, pico_src / "policy_inference.c")
            print(f"\nCopied to Pico source directory:")
            print(f"  {pico_src / 'model_weights.h'}")
            print(f"  {pico_src / 'policy_inference.c'}")
        else:
            pico_src.mkdir(parents=True, exist_ok=True)
            shutil.copy(header_path, pico_src / "model_weights.h")
            shutil.copy(source_path, pico_src / "policy_inference.c")
            print(f"\nCreated Pico source directory and copied files")
            
    print("\n✅ Export complete!")
    
    return 0


def _infer_architecture(state_dict: dict) -> tuple:
    """
    Infer model architecture from state dict.
    
    Returns:
        Tuple of (obs_dim, action_dim, hidden_sizes)
    """
    obs_dim = None
    action_dim = None
    hidden_sizes = []
    
    # Find policy network linear layers (net.0, net.2, net.4, etc.)
    # ReLU layers are at odd indices, so linear layers are at even indices
    layer_idx = 0
    while True:
        key = f"policy.net.{layer_idx}.weight"
        if key in state_dict:
            shape = state_dict[key].shape
            if layer_idx == 0:
                obs_dim = shape[1]
            hidden_sizes.append(shape[0])
            layer_idx += 2  # Skip ReLU layer
        else:
            break
    
    # Find action dim from mean_layer
    if "policy.mean_layer.weight" in state_dict:
        action_dim = state_dict["policy.mean_layer.weight"].shape[0]
                    
    # Default hidden sizes if not found
    if not hidden_sizes:
        hidden_sizes = [32, 32]
        
    return obs_dim, action_dim, hidden_sizes


if __name__ == "__main__":
    sys.exit(main())
