"""
Distributed Training Script with NCCL Profiling and Optimization

This script demonstrates:
1. PyTorch DistributedDataParallel (DDP) setup
2. NCCL communication profiling with NVTX markers
3. Optimized gradient bucketing
4. Kernel-communication overlap
5. Mixed precision training (optional)

Author: [Your Name]
Date: 2024
"""

import os
import time
import argparse
from datetime import datetime
import json
import yaml

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
import torch.cuda.nvtx as nvtx

from models.llama_mini import LlamaMini
from models.resnet_ddp import ResNetDDP
from profiling.nccl_tracer import NCCLTracer
from optimization.precision_config import get_precision_config


def setup_distributed():
    """Initialize distributed training environment."""
    # Get environment variables set by torchrun
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    
    # Initialize process group
    if world_size > 1:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
        )
        
        # Set device
        torch.cuda.set_device(local_rank)
        
        if rank == 0:
            print(f"Distributed training initialized:")
            print(f"  World size: {world_size}")
            print(f"  Backend: nccl")
            print(f"  NCCL version: {torch.cuda.nccl.version()}")
    
    return local_rank, world_size, rank


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def get_model(config, device):
    """Create model based on configuration."""
    model_type = config.get("model", {}).get("type", "llama")
    
    if model_type == "llama":
        model = LlamaMini(
            vocab_size=config["model"].get("vocab_size", 32000),
            hidden_dim=config["model"].get("hidden_dim", 512),
            num_layers=config["model"].get("num_layers", 6),
            num_heads=config["model"].get("num_heads", 8),
        )
    elif model_type == "resnet":
        model = ResNetDDP(
            num_classes=config["model"].get("num_classes", 1000),
            layers=config["model"].get("layers", [2, 2, 2, 2]),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model.to(device)


def create_ddp_model(model, local_rank, config):
    """
    Wrap model with DistributedDataParallel with optimized settings.
    
    Key optimizations:
    1. Gradient bucketing: Group small gradients into larger buckets
    2. gradient_as_bucket_view: Avoid memory copy
    3. static_graph: Enable aggressive optimizations when graph is static
    4. broadcast_buffers: Disable if not needed (e.g., no BN with running stats)
    """
    optimization_level = config.get("optimization", {}).get("level", "baseline")
    
    if optimization_level == "baseline":
        # Default PyTorch DDP settings
        ddp_model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
        )
    elif optimization_level == "optimized":
        # Optimized settings based on profiling
        bucket_cap_mb = config.get("optimization", {}).get("bucket_cap_mb", 50)
        
        ddp_model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            bucket_cap_mb=bucket_cap_mb,  # Tuned from profiling
            gradient_as_bucket_view=True,  # Avoid extra copy
            broadcast_buffers=False,  # Reduce sync if possible
            find_unused_parameters=False,  # Faster when all params used
            static_graph=True,  # Enable when graph doesn't change
        )
        
        if dist.get_rank() == 0:
            print(f"DDP Optimizations enabled:")
            print(f"  bucket_cap_mb: {bucket_cap_mb}")
            print(f"  gradient_as_bucket_view: True")
            print(f"  static_graph: True")
    else:
        raise ValueError(f"Unknown optimization level: {optimization_level}")
    
    return ddp_model


def create_dummy_dataloader(config, rank, world_size):
    """Create dummy dataloader for testing (replace with real data)."""
    batch_size = config.get("training", {}).get("batch_size", 32)
    seq_len = config.get("model", {}).get("seq_len", 128)
    vocab_size = config.get("model", {}).get("vocab_size", 32000)
    num_samples = config.get("training", {}).get("num_samples", 10000)
    
    # Create synthetic data
    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return num_samples
        
        def __getitem__(self, idx):
            # Random token IDs
            input_ids = torch.randint(0, vocab_size, (seq_len,))
            labels = torch.randint(0, vocab_size, (seq_len,))
            return input_ids, labels
    
    dataset = DummyDataset()
    
    # Use DistributedSampler for proper data sharding
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
    )
    
    return dataloader


def train_step(model, batch, optimizer, criterion, scaler, use_amp, profiler):
    """Single training step with profiling markers."""
    input_ids, labels = batch
    
    # NVTX marker for forward pass
    nvtx.range_push("forward_pass")
    
    if use_amp:
        with autocast():
            output = model(input_ids)
            loss = criterion(output.view(-1, output.size(-1)), labels.view(-1))
    else:
        output = model(input_ids)
        loss = criterion(output.view(-1, output.size(-1)), labels.view(-1))
    
    nvtx.range_pop()
    
    # NVTX marker for backward pass
    nvtx.range_push("backward_pass")
    
    optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
    
    if use_amp:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    
    nvtx.range_pop()
    
    # NVTX marker for optimizer step (includes AllReduce)
    nvtx.range_push("optimizer_step")
    
    if use_amp:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    
    nvtx.range_pop()
    
    # Record communication metrics
    if profiler is not None:
        profiler.record_step()
    
    return loss.item()


def train_epoch(model, dataloader, optimizer, criterion, scaler, use_amp, 
                profiler, rank, config):
    """Train for one epoch with detailed profiling."""
    model.train()
    
    total_loss = 0.0
    total_samples = 0
    step_times = []
    
    enable_profiling = config.get("profiling", {}).get("enabled", False)
    profile_steps = config.get("profiling", {}).get("profile_steps", 10)
    warmup_steps = config.get("profiling", {}).get("warmup_steps", 5)
    
    for step, batch in enumerate(dataloader):
        # Move to GPU
        batch = [b.cuda(non_blocking=True) for b in batch]
        
        # Start profiling after warmup
        if enable_profiling and step == warmup_steps:
            torch.cuda.cudart().cudaProfilerStart()
            if rank == 0:
                print(f"CUDA profiling started at step {step}")
        
        # Training step
        step_start = time.perf_counter()
        
        loss = train_step(model, batch, optimizer, criterion, scaler, use_amp, profiler)
        
        # Synchronize for accurate timing
        torch.cuda.synchronize()
        step_end = time.perf_counter()
        
        step_time = step_end - step_start
        step_times.append(step_time)
        
        total_loss += loss * batch[0].size(0)
        total_samples += batch[0].size(0)
        
        # Stop profiling after target steps
        if enable_profiling and step == warmup_steps + profile_steps:
            torch.cuda.cudart().cudaProfilerStop()
            if rank == 0:
                print(f"CUDA profiling stopped at step {step}")
                print(f"Captured {profile_steps} profiled steps")
        
        # Log progress
        if rank == 0 and step % 10 == 0:
            avg_time = sum(step_times[-10:]) / len(step_times[-10:])
            throughput = batch[0].size(0) * dist.get_world_size() / avg_time
            print(f"Step {step:4d} | Loss: {loss:.4f} | "
                  f"Time: {avg_time*1000:.1f}ms | "
                  f"Throughput: {throughput:.1f} samples/s")
    
    # Compute epoch metrics
    avg_loss = total_loss / total_samples
    avg_step_time = sum(step_times) / len(step_times)
    
    # Gather metrics across all ranks
    if dist.is_initialized():
        metrics_tensor = torch.tensor([avg_loss, avg_step_time]).cuda()
        dist.all_reduce(metrics_tensor, op=dist.ReduceOp.AVG)
        avg_loss, avg_step_time = metrics_tensor.tolist()
    
    return {
        "loss": avg_loss,
        "step_time_ms": avg_step_time * 1000,
        "throughput": total_samples / sum(step_times) * dist.get_world_size(),
    }


def main():
    parser = argparse.ArgumentParser(description="Distributed Training with Profiling")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--profile", action="store_true", help="Enable profiling")
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Override profiling if flag is set
    if args.profile:
        config.setdefault("profiling", {})["enabled"] = True
    
    # Setup distributed
    local_rank, world_size, rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    
    if rank == 0:
        print("="*80)
        print("Distributed Training Configuration")
        print("="*80)
        print(json.dumps(config, indent=2))
        print("="*80)
    
    # Set random seed for reproducibility
    seed = config.get("training", {}).get("seed", 42)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed(seed + rank)
    
    # Create model
    model = get_model(config, device)
    
    # Wrap with DDP
    model = create_ddp_model(model, local_rank, config)
    
    # Create dataloader
    dataloader = create_dummy_dataloader(config, rank, world_size)
    
    # Setup optimizer
    lr = config.get("training", {}).get("lr", 1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    
    # Setup loss
    criterion = nn.CrossEntropyLoss()
    
    # Setup mixed precision
    use_amp = config.get("optimization", {}).get("mixed_precision", False)
    scaler = GradScaler() if use_amp else None
    
    # Setup profiler
    profiler = NCCLTracer(rank, world_size) if config.get("profiling", {}).get("enabled", False) else None
    
    # Training loop
    num_epochs = config.get("training", {}).get("num_epochs", 3)
    
    results = {
        "config": config,
        "epochs": [],
        "rank": rank,
        "world_size": world_size,
    }
    
    for epoch in range(num_epochs):
        if rank == 0:
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 80)
        
        # Set epoch for sampler (important for proper shuffling)
        dataloader.sampler.set_epoch(epoch)
        
        # Train
        epoch_metrics = train_epoch(
            model, dataloader, optimizer, criterion, scaler, use_amp,
            profiler, rank, config
        )
        
        results["epochs"].append(epoch_metrics)
        
        if rank == 0:
            print(f"Epoch {epoch + 1} Results:")
            print(f"  Loss: {epoch_metrics['loss']:.4f}")
            print(f"  Avg Step Time: {epoch_metrics['step_time_ms']:.2f}ms")
            print(f"  Throughput: {epoch_metrics['throughput']:.1f} samples/s")
    
    # Save results
    if rank == 0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = config.get("output", {}).get("dir", "results/metrics")
        os.makedirs(output_dir, exist_ok=True)
        
        output_file = os.path.join(output_dir, f"training_results_{timestamp}.json")
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {output_file}")
        
        # Save profiler results
        if profiler is not None:
            profiler.save(os.path.join(output_dir, f"nccl_trace_{timestamp}.json"))
    
    # Cleanup
    cleanup_distributed()
    
    if rank == 0:
        print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
