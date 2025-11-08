"""
Model export utilities for deployment
"""

import torch
import argparse
from pathlib import Path
import numpy as np

from .traffic_forecaster import load_model


def export_to_onnx(model_path: str, output_path: str, input_shape: tuple = (1, 12, 512)):
    """
    Export model to ONNX format
    
    Args:
        model_path: Path to PyTorch model checkpoint
        output_path: Path to save ONNX model
        input_shape: Input shape (batch_size, seq_len, features)
    """
    print(f"Loading model from {model_path}...")
    model, config = load_model(model_path, device='cpu', load_pretrained_layers=False)
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(*input_shape)
    
    # Export to ONNX
    print(f"Exporting to ONNX format...")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['traffic_input'],
        output_names=['predictions'],
        dynamic_axes={
            'traffic_input': {0: 'batch_size'},
            'predictions': {0: 'batch_size'}
        }
    )
    
    print(f"ONNX model saved to {output_path}")
    
    # Verify ONNX model
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model verified successfully!")
    except ImportError:
        print("ONNX not installed, skipping verification")
    except Exception as e:
        print(f"ONNX verification failed: {e}")


def quantize_model(model_path: str, output_path: str):
    """
    Quantize model to FP16
    
    Args:
        model_path: Path to PyTorch model checkpoint
        output_path: Path to save quantized model
    """
    print(f"Loading model from {model_path}...")
    model, config = load_model(model_path, device='cuda' if torch.cuda.is_available() else 'cpu', load_pretrained_layers=False)
    model.eval()
    
    # Quantize to FP16
    print("Quantizing model to FP16...")
    model_fp16 = model.half()
    
    # Test inference
    if torch.cuda.is_available():
        dummy_input = torch.randn(1, 12, 512).half().cuda()
        with torch.no_grad():
            output = model_fp16.predict_flow(dummy_input)
        print("FP16 model inference test passed!")
    
    # Save quantized model
    config['quantized'] = True
    config['dtype'] = 'fp16'
    
    checkpoint = {
        'model_state_dict': model_fp16.state_dict(),
        'config': config
    }
    
    torch.save(checkpoint, output_path)
    print(f"Quantized model saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Export model for deployment')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output_path', type=str, required=True, help='Output path for exported model')
    parser.add_argument('--format', type=str, choices=['onnx', 'fp16'], required=True, help='Export format')
    parser.add_argument('--input_shape', type=int, nargs=3, default=[1, 12, 512], help='Input shape for ONNX export')
    
    args = parser.parse_args()
    
    if args.format == 'onnx':
        export_to_onnx(args.model_path, args.output_path, tuple(args.input_shape))
    elif args.format == 'fp16':
        quantize_model(args.model_path, args.output_path)


if __name__ == "__main__":
    main()

