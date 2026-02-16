"""
Mixed Precision Training Configuration

Utilities for configuring and managing mixed precision training
to reduce communication overhead in distributed setups.
"""

from typing import Dict, Optional
import torch


def get_precision_config(
    precision: str = "fp32",
    enabled: bool = True
) -> Dict:
    """
    Get mixed precision training configuration.
    
    Args:
        precision: 'fp32', 'fp16', 'bf16', or 'fp8'
        enabled: Whether to enable mixed precision
    
    Returns:
        Configuration dictionary for AMP
    """
    if not enabled or precision == "fp32":
        return {
            "enabled": False,
            "dtype": torch.float32,
            "scaler_enabled": False,
        }
    
    if precision == "fp16":
        return {
            "enabled": True,
            "dtype": torch.float16,
            "scaler_enabled": True,
            "init_scale": 2.**16,
            "growth_factor": 2.0,
            "backoff_factor": 0.5,
            "growth_interval": 2000,
        }
    
    elif precision == "bf16":
        # BF16 doesn't need loss scaling (better dynamic range)
        return {
            "enabled": True,
            "dtype": torch.bfloat16,
            "scaler_enabled": False,
        }
    
    elif precision == "fp8":
        # FP8 support (requires Hopper GPUs)
        return {
            "enabled": True,
            "dtype": torch.float8_e4m3fn,  # E4M3 variant
            "scaler_enabled": True,
        }
    
    else:
        raise ValueError(f"Unknown precision: {precision}")


def estimate_memory_savings(
    model_params: int,
    batch_size: int,
    seq_len: int,
    hidden_dim: int,
    precision: str = "fp16"
) -> Dict:
    """
    Estimate memory savings from mixed precision training.
    
    Args:
        model_params: Number of model parameters
        batch_size: Training batch size
        seq_len: Sequence length
        hidden_dim: Hidden dimension
        precision: Target precision
    
    Returns:
        Dictionary with memory estimates
    """
    # FP32 baseline
    param_mem_fp32 = model_params * 4  # 4 bytes per param
    
    # Activation memory (rough estimate)
    activation_mem_fp32 = batch_size * seq_len * hidden_dim * 4 * 12  # ~12 layers worth
    
    total_fp32 = param_mem_fp32 + activation_mem_fp32
    
    # Compute savings based on precision
    if precision == "fp16" or precision == "bf16":
        param_mem = model_params * 2  # 2 bytes per param
        activation_mem = batch_size * seq_len * hidden_dim * 2 * 12
    elif precision == "fp8":
        param_mem = model_params * 1  # 1 byte per param
        activation_mem = batch_size * seq_len * hidden_dim * 1 * 12
    else:
        param_mem = param_mem_fp32
        activation_mem = activation_mem_fp32
    
    total_mixed = param_mem + activation_mem
    
    return {
        "fp32_mb": total_fp32 / (1024**2),
        "mixed_mb": total_mixed / (1024**2),
        "savings_mb": (total_fp32 - total_mixed) / (1024**2),
        "savings_percent": ((total_fp32 - total_mixed) / total_fp32) * 100,
    }


def estimate_communication_reduction(
    num_params: int,
    precision: str = "fp16",
    world_size: int = 4
) -> Dict:
    """
    Estimate reduction in AllReduce communication volume.
    
    Args:
        num_params: Number of model parameters
        precision: Target precision
        world_size: Number of GPUs
    
    Returns:
        Communication volume comparison
    """
    # Bytes per parameter
    bytes_per_param = {
        "fp32": 4,
        "fp16": 2,
        "bf16": 2,
        "fp8": 1,
    }
    
    bpp_baseline = bytes_per_param["fp32"]
    bpp_target = bytes_per_param.get(precision, 4)
    
    # AllReduce transfers 2(n-1)/n of data in ring algorithm
    ring_factor = 2 * (world_size - 1) / world_size
    
    data_fp32 = num_params * bpp_baseline * ring_factor
    data_mixed = num_params * bpp_target * ring_factor
    
    return {
        "fp32_mb": data_fp32 / (1024**2),
        "mixed_mb": data_mixed / (1024**2),
        "reduction_mb": (data_fp32 - data_mixed) / (1024**2),
        "reduction_percent": ((data_fp32 - data_mixed) / data_fp32) * 100,
        "speedup_factor": data_fp32 / data_mixed,
    }


if __name__ == "__main__":
    # Example usage
    print("Mixed Precision Configuration Examples")
    print("="*80)
    
    configs = ["fp32", "fp16", "bf16"]
    for prec in configs:
        config = get_precision_config(prec, enabled=True)
        print(f"\n{prec.upper()} Configuration:")
        for key, value in config.items():
            print(f"  {key}: {value}")
    
    print("\n" + "="*80)
    print("Memory Savings Estimate (1B parameter model)")
    print("="*80)
    
    savings = estimate_memory_savings(
        model_params=1_000_000_000,
        batch_size=32,
        seq_len=512,
        hidden_dim=2048,
        precision="fp16"
    )
    
    for key, value in savings.items():
        if "mb" in key.lower():
            print(f"  {key}: {value:.2f} MB")
        else:
            print(f"  {key}: {value:.2f}%")
    
    print("\n" + "="*80)
    print("Communication Reduction (4 GPUs)")
    print("="*80)
    
    comm = estimate_communication_reduction(
        num_params=1_000_000_000,
        precision="fp16",
        world_size=4
    )
    
    for key, value in comm.items():
        if "mb" in key.lower():
            print(f"  {key}: {value:.2f} MB")
        elif "percent" in key.lower():
            print(f"  {key}: {value:.2f}%")
        else:
            print(f"  {key}: {value:.2f}x")
