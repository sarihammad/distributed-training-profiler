"""
NCCL Communication Tracer

This module provides utilities for tracing and analyzing NCCL collective operations
during distributed training.

Features:
- Track AllReduce, Broadcast, and other collective operations
- Measure communication latency and bandwidth
- Detect GPU idle time and stragglers
- Compute communication/computation ratios
"""

import time
import json
from collections import defaultdict
from typing import Dict, List, Optional

import torch
import torch.distributed as dist


class NCCLTracer:
    """Trace NCCL collective communication operations."""
    
    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        
        # Metrics storage
        self.step_metrics = []
        self.collective_ops = defaultdict(list)
        
        # Timing
        self.step_start_time = None
        self.step_compute_time = 0.0
        self.step_comm_time = 0.0
        
        # CUDA events for precise timing
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        
        print(f"[Rank {rank}] NCCLTracer initialized")
    
    def record_step(self):
        """Record metrics for the current training step."""
        torch.cuda.synchronize()
        
        # This is a simplified version - real profiling happens via Nsight Systems
        # Here we just track step-level timing
        metrics = {
            "rank": self.rank,
            "timestamp": time.time(),
        }
        
        self.step_metrics.append(metrics)
    
    def record_collective_start(self, op_type: str, tensor_size: int):
        """Record the start of a collective operation."""
        self.start_event.record()
        
        self.collective_ops[op_type].append({
            "start_time": time.perf_counter(),
            "tensor_size": tensor_size,
            "rank": self.rank,
        })
    
    def record_collective_end(self, op_type: str):
        """Record the end of a collective operation."""
        self.end_event.record()
        torch.cuda.synchronize()
        
        if self.collective_ops[op_type]:
            last_op = self.collective_ops[op_type][-1]
            last_op["end_time"] = time.perf_counter()
            last_op["duration_ms"] = self.start_event.elapsed_time(self.end_event)
    
    def get_summary(self) -> Dict:
        """Get summary statistics of traced operations."""
        summary = {
            "rank": self.rank,
            "world_size": self.world_size,
            "total_steps": len(self.step_metrics),
            "collective_operations": {},
        }
        
        for op_type, ops in self.collective_ops.items():
            if ops:
                durations = [op.get("duration_ms", 0) for op in ops if "duration_ms" in op]
                sizes = [op["tensor_size"] for op in ops]
                
                summary["collective_operations"][op_type] = {
                    "count": len(ops),
                    "avg_duration_ms": sum(durations) / len(durations) if durations else 0,
                    "total_data_mb": sum(sizes) / (1024 * 1024),
                }
        
        return summary
    
    def save(self, filepath: str):
        """Save trace data to JSON file."""
        data = {
            "summary": self.get_summary(),
            "step_metrics": self.step_metrics,
            "collective_operations": {
                k: v for k, v in self.collective_ops.items()
            },
        }
        
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"[Rank {self.rank}] Trace saved to {filepath}")


class CommProfiler:
    """
    Profile communication patterns in distributed training.
    
    This is a lightweight profiler that works alongside Nsight Systems
    to provide high-level metrics.
    """
    
    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        self.reset()
    
    def reset(self):
        """Reset all counters."""
        self.compute_time = 0.0
        self.comm_time = 0.0
        self.idle_time = 0.0
        self.num_allreduces = 0
        self.total_data_transferred = 0
        
        self.step_times = []
        self.comm_ratios = []
    
    def record_compute(self, duration: float):
        """Record compute time in seconds."""
        self.compute_time += duration
    
    def record_communication(self, duration: float, data_size: int):
        """Record communication time and data size."""
        self.comm_time += duration
        self.total_data_transferred += data_size
        self.num_allreduces += 1
    
    def record_step_complete(self):
        """Record completion of a training step."""
        total_time = self.compute_time + self.comm_time + self.idle_time
        comm_ratio = self.comm_time / total_time if total_time > 0 else 0
        
        self.step_times.append(total_time)
        self.comm_ratios.append(comm_ratio)
    
    def get_metrics(self) -> Dict:
        """Get profiling metrics."""
        if not self.step_times:
            return {}
        
        avg_step_time = sum(self.step_times) / len(self.step_times)
        avg_comm_ratio = sum(self.comm_ratios) / len(self.comm_ratios)
        
        return {
            "rank": self.rank,
            "avg_step_time_ms": avg_step_time * 1000,
            "avg_comm_ratio": avg_comm_ratio,
            "total_compute_time_s": self.compute_time,
            "total_comm_time_s": self.comm_time,
            "total_idle_time_s": self.idle_time,
            "num_allreduces": self.num_allreduces,
            "total_data_transferred_mb": self.total_data_transferred / (1024 * 1024),
            "avg_comm_bandwidth_gbps": self._compute_bandwidth(),
        }
    
    def _compute_bandwidth(self) -> float:
        """Compute average communication bandwidth in Gbps."""
        if self.comm_time == 0:
            return 0.0
        
        # Bandwidth = data / time
        # AllReduce transfers 2(n-1)/n of the data size in ring algorithm
        effective_data = self.total_data_transferred * 2 * (self.world_size - 1) / self.world_size
        bandwidth_bps = effective_data / self.comm_time
        bandwidth_gbps = bandwidth_bps / (1024 ** 3)
        
        return bandwidth_gbps
    
    def print_summary(self):
        """Print profiling summary."""
        metrics = self.get_metrics()
        
        print(f"\n{'='*80}")
        print(f"Communication Profiling Summary (Rank {self.rank})")
        print(f"{'='*80}")
        print(f"Average Step Time:     {metrics.get('avg_step_time_ms', 0):.2f} ms")
        print(f"Compute Time:          {metrics.get('total_compute_time_s', 0):.2f} s")
        print(f"Communication Time:    {metrics.get('total_comm_time_s', 0):.2f} s")
        print(f"Idle Time:             {metrics.get('total_idle_time_s', 0):.2f} s")
        print(f"Comm/Compute Ratio:    {metrics.get('avg_comm_ratio', 0):.3f}")
        print(f"Number of AllReduces:  {metrics.get('num_allreduces', 0)}")
        print(f"Data Transferred:      {metrics.get('total_data_transferred_mb', 0):.2f} MB")
        print(f"Avg Bandwidth:         {metrics.get('avg_comm_bandwidth_gbps', 0):.2f} GB/s")
        print(f"{'='*80}\n")


def detect_stragglers(step_times: List[List[float]], threshold: float = 0.1) -> Dict:
    """
    Detect straggler GPUs in distributed training.
    
    Args:
        step_times: List of step times for each rank [rank][step]
        threshold: Relative threshold for detecting stragglers (default 10%)
    
    Returns:
        Dictionary with straggler analysis
    """
    num_ranks = len(step_times)
    num_steps = len(step_times[0]) if step_times else 0
    
    stragglers = defaultdict(int)
    
    for step in range(num_steps):
        times = [step_times[rank][step] for rank in range(num_ranks)]
        avg_time = sum(times) / len(times)
        max_time = max(times)
        
        # Find ranks that are significantly slower
        for rank, time in enumerate(times):
            if time > avg_time * (1 + threshold):
                stragglers[rank] += 1
    
    return {
        "total_steps": num_steps,
        "straggler_counts": dict(stragglers),
        "threshold": threshold,
    }


def analyze_nccl_log(log_file: str) -> Dict:
    """
    Parse NCCL debug logs to extract communication patterns.
    
    Set NCCL_DEBUG=INFO to generate logs.
    
    Args:
        log_file: Path to NCCL log file
    
    Returns:
        Parsed communication statistics
    """
    stats = {
        "allreduce_calls": 0,
        "broadcast_calls": 0,
        "allgather_calls": 0,
        "total_data_mb": 0,
    }
    
    try:
        with open(log_file, "r") as f:
            for line in f:
                if "AllReduce" in line:
                    stats["allreduce_calls"] += 1
                elif "Broadcast" in line:
                    stats["broadcast_calls"] += 1
                elif "AllGather" in line:
                    stats["allgather_calls"] += 1
                
                # Parse data size if available
                if "size" in line.lower():
                    # This is a simplified parser - real implementation would be more robust
                    pass
    except FileNotFoundError:
        print(f"Log file not found: {log_file}")
    
    return stats


if __name__ == "__main__":
    # Example usage
    print("NCCL Tracer utility module")
    print("Import this module in your training script to enable profiling")
