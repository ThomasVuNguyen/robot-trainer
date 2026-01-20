"""
ONNX Export - Convert PyTorch models to ONNX format.

First step in the export pipeline for Pico deployment.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def export_to_onnx(
    model: nn.Module,
    obs_dim: int,
    action_dim: int,
    output_path: Path,
    opset_version: int = 18,
    simplify: bool = True,
) -> Path:
    """
    Export a PyTorch policy network to ONNX format.
    
    Args:
        model: The policy network (or ActorCritic, from which policy is extracted)
        obs_dim: Observation dimension
        action_dim: Action dimension
        output_path: Path for the output .onnx file
        opset_version: ONNX opset version (18+ recommended for PyTorch 2.x)
        simplify: Whether to simplify the ONNX graph
        
    Returns:
        Path to the saved ONNX file
    """
    import onnx
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Extract policy network if ActorCritic
    if hasattr(model, 'policy'):
        policy = model.policy
    else:
        policy = model
        
    policy.eval()
    
    # Create wrapper that only outputs the mean action (deterministic)
    class PolicyWrapper(nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.net = policy.net
            self.mean_layer = policy.mean_layer
            
        def forward(self, obs):
            hidden = self.net(obs)
            mean = self.mean_layer(hidden)
            return torch.tanh(mean)  # Squash to [-1, 1]
    
    wrapper = PolicyWrapper(policy)
    wrapper.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, obs_dim)
    
    # Export to ONNX using dynamo=False for simpler export
    torch.onnx.export(
        wrapper,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['observations'],
        output_names=['actions'],
        dynamic_axes={
            'observations': {0: 'batch_size'},
            'actions': {0: 'batch_size'},
        },
        dynamo=False,  # Use traditional export for compatibility
    )
    
    print(f"Exported ONNX model to: {output_path}")
    
    # Verify the model
    try:
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        print("  ONNX model verified successfully")
    except Exception as e:
        print(f"  Warning: ONNX verification failed: {e}")
    
    # Simplify if requested
    if simplify:
        try:
            import onnxsim
            onnx_model = onnx.load(str(output_path))
            onnx_model, check = onnxsim.simplify(onnx_model)
            if check:
                onnx.save(onnx_model, str(output_path))
                print("  ONNX model simplified")
        except ImportError:
            print("  Warning: onnx-simplifier not installed, skipping simplification")
        except Exception as e:
            print(f"  Warning: Simplification failed: {e}")
            
    # Print model info
    print(f"  Input shape: [batch, {obs_dim}]")
    print(f"  Output shape: [batch, {action_dim}]")
    
    return output_path


def verify_onnx_output(
    pytorch_model: nn.Module,
    onnx_path: Path,
    obs_dim: int,
    rtol: float = 1e-3,
    atol: float = 1e-5,
) -> bool:
    """
    Verify ONNX model produces same output as PyTorch model.
    
    Args:
        pytorch_model: Original PyTorch model
        onnx_path: Path to ONNX model
        obs_dim: Observation dimension
        rtol: Relative tolerance
        atol: Absolute tolerance
        
    Returns:
        True if outputs match within tolerance
    """
    import onnxruntime as ort
    
    # Extract policy
    if hasattr(pytorch_model, 'policy'):
        policy = pytorch_model.policy
    else:
        policy = pytorch_model
        
    policy.eval()
    
    # Create test input
    test_input = torch.randn(10, obs_dim)
    
    # PyTorch output
    with torch.no_grad():
        mean, _ = policy(test_input)
        pytorch_output = torch.tanh(mean).numpy()
        
    # ONNX output
    session = ort.InferenceSession(str(onnx_path))
    onnx_output = session.run(
        None,
        {'observations': test_input.numpy()}
    )[0]
    
    # Compare
    matches = np.allclose(pytorch_output, onnx_output, rtol=rtol, atol=atol)
    
    if matches:
        print("  ONNX output matches PyTorch output")
    else:
        max_diff = np.max(np.abs(pytorch_output - onnx_output))
        print(f"  Warning: Output mismatch, max diff: {max_diff}")
        
    return matches


def get_onnx_model_size(onnx_path: Path) -> Tuple[int, int]:
    """
    Get ONNX model size and parameter count.
    
    Args:
        onnx_path: Path to ONNX model
        
    Returns:
        Tuple of (file_size_bytes, num_parameters)
    """
    import onnx
    
    file_size = onnx_path.stat().st_size
    
    onnx_model = onnx.load(str(onnx_path))
    
    num_params = 0
    for initializer in onnx_model.graph.initializer:
        num_params += np.prod(initializer.dims)
        
    return file_size, int(num_params)
