"""
Model Quantization - Convert float32 models to int8.

Reduces model size by ~4x for Pico deployment.
"""

from pathlib import Path
from typing import Optional, Callable

import numpy as np


def quantize_model(
    onnx_path: Path,
    output_path: Optional[Path] = None,
    calibration_data: Optional[np.ndarray] = None,
    num_calibration_samples: int = 100,
    per_channel: bool = False,
) -> Path:
    """
    Quantize an ONNX model to int8.
    
    Args:
        onnx_path: Path to float32 ONNX model
        output_path: Path for quantized model (default: same name with _int8)
        calibration_data: Optional calibration data [N, obs_dim]
        num_calibration_samples: Number of samples for calibration
        per_channel: Whether to use per-channel quantization
        
    Returns:
        Path to quantized model
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        raise ImportError(
            "ONNX Runtime quantization required. "
            "Install with: pip install onnxruntime"
        )
        
    onnx_path = Path(onnx_path)
    
    if output_path is None:
        output_path = onnx_path.parent / f"{onnx_path.stem}_int8.onnx"
    else:
        output_path = Path(output_path)
        
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Dynamic quantization (doesn't require calibration data)
    quantize_dynamic(
        str(onnx_path),
        str(output_path),
        weight_type=QuantType.QInt8,
    )
    
    print(f"Quantized model saved to: {output_path}")
    
    # Compare sizes
    original_size = onnx_path.stat().st_size
    quantized_size = output_path.stat().st_size
    reduction = (1 - quantized_size / original_size) * 100
    
    print(f"  Original size: {original_size / 1024:.2f} KB")
    print(f"  Quantized size: {quantized_size / 1024:.2f} KB")
    print(f"  Size reduction: {reduction:.1f}%")
    
    return output_path


def quantize_weights_manual(
    weights: np.ndarray,
    bits: int = 8,
) -> tuple[np.ndarray, float, int]:
    """
    Manually quantize weights to int8.
    
    Args:
        weights: Float32 weights
        bits: Number of bits (8 for int8)
        
    Returns:
        Tuple of (quantized_weights, scale, zero_point)
    """
    # Symmetric quantization
    max_val = np.max(np.abs(weights))
    
    # Scale to fit in int8 range [-127, 127]
    # (reserving -128 for special values)
    scale = max_val / 127.0
    
    if scale == 0:
        scale = 1e-8
        
    # Quantize
    quantized = np.round(weights / scale).astype(np.int8)
    
    return quantized, scale, 0


def dequantize_weights(
    quantized: np.ndarray,
    scale: float,
    zero_point: int = 0,
) -> np.ndarray:
    """
    Dequantize int8 weights back to float32.
    
    Args:
        quantized: Int8 weights
        scale: Quantization scale
        zero_point: Zero point (usually 0 for symmetric)
        
    Returns:
        Float32 weights
    """
    return (quantized.astype(np.float32) - zero_point) * scale


def calculate_quantization_error(
    original: np.ndarray,
    quantized: np.ndarray,
    scale: float,
    zero_point: int = 0,
) -> dict:
    """
    Calculate quantization error metrics.
    
    Args:
        original: Original float32 weights
        quantized: Quantized int8 weights
        scale: Quantization scale
        zero_point: Zero point
        
    Returns:
        Dictionary of error metrics
    """
    dequantized = dequantize_weights(quantized, scale, zero_point)
    
    abs_error = np.abs(original - dequantized)
    
    return {
        "max_error": float(np.max(abs_error)),
        "mean_error": float(np.mean(abs_error)),
        "rmse": float(np.sqrt(np.mean(abs_error ** 2))),
        "relative_error": float(np.mean(abs_error / (np.abs(original) + 1e-8))),
    }


class QuantizedModel:
    """
    Container for a quantized model with all necessary metadata.
    """
    
    def __init__(self):
        self.layers = []
        self.input_scale = 1.0
        self.output_scale = 1.0
        
    def add_layer(
        self,
        name: str,
        weights: np.ndarray,
        bias: np.ndarray,
        activation: str = "relu",
    ):
        """Add a quantized layer."""
        w_quant, w_scale, _ = quantize_weights_manual(weights)
        b_quant, b_scale, _ = quantize_weights_manual(bias)
        
        self.layers.append({
            "name": name,
            "weights": w_quant,
            "weight_scale": w_scale,
            "bias": b_quant,
            "bias_scale": b_scale,
            "activation": activation,
        })
        
    def save(self, path: Path):
        """Save quantized model to numpy archive."""
        path = Path(path)
        
        save_dict = {
            "n_layers": len(self.layers),
            "input_scale": self.input_scale,
            "output_scale": self.output_scale,
        }
        
        for i, layer in enumerate(self.layers):
            save_dict[f"layer{i}_weights"] = layer["weights"]
            save_dict[f"layer{i}_weight_scale"] = layer["weight_scale"]
            save_dict[f"layer{i}_bias"] = layer["bias"]
            save_dict[f"layer{i}_bias_scale"] = layer["bias_scale"]
            
        np.savez_compressed(path, **save_dict)
        print(f"Saved quantized model to: {path}")
        
    @classmethod
    def load(cls, path: Path) -> "QuantizedModel":
        """Load quantized model from numpy archive."""
        data = np.load(path)
        
        model = cls()
        model.input_scale = float(data["input_scale"])
        model.output_scale = float(data["output_scale"])
        
        n_layers = int(data["n_layers"])
        for i in range(n_layers):
            model.layers.append({
                "weights": data[f"layer{i}_weights"],
                "weight_scale": float(data[f"layer{i}_weight_scale"]),
                "bias": data[f"layer{i}_bias"],
                "bias_scale": float(data[f"layer{i}_bias_scale"]),
            })
            
        return model
