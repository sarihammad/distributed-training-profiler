# Quick Start Guide

This guide will help you get started with the Distributed Training Profiler in 5 minutes.

## Prerequisites

- Multi-GPU system (2+ NVIDIA GPUs)
- CUDA 11.8+
- Python 3.8+
- NVIDIA Nsight Systems (optional, for detailed profiling)

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/distributed-training-profiler.git
cd distributed-training-profiler

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 1. Run Baseline Training (2 GPUs)

```bash
torchrun --nproc_per_node=2 src/train_ddp.py --config configs/baseline.yaml
```

You should see output like:
```
Distributed training initialized:
  World size: 2
  Backend: nccl

Epoch 1/3
Step    0 | Loss: 10.3421 | Time: 45.2ms | Throughput: 142.1 samples/s
Step   10 | Loss:  9.8234 | Time: 43.1ms | Throughput: 148.5 samples/s
...
```

## 2. Profile with Nsight Systems

```bash
bash scripts/profile_nccl.sh 2 configs/baseline.yaml
```

This will:
1. Run training with NCCL profiling enabled
2. Generate `results/profiles/profile_2gpu_*.nsys-rep`
3. Create a text summary report

## 3. Analyze Bottlenecks

```bash
python src/profiling/bottleneck_analyzer.py \
    --profile results/profiles/profile_2gpu_*.nsys-rep \
    --output results/metrics/bottleneck_report.json
```

Look for:
- **High communication overhead** (>15% of compute time)
- **GPU idle time** during AllReduce operations
- **Straggler GPUs** (unbalanced workload)

## 4. Apply Optimizations

Run with optimized configuration:

```bash
torchrun --nproc_per_node=2 src/train_ddp.py --config configs/optimized.yaml
```

Key optimizations enabled:
- ✅ Increased gradient bucket size (25MB → 50MB)
- ✅ Mixed precision training (FP16)
- ✅ Gradient bucket view (avoid memory copy)
- ✅ Static computation graph

## 5. Compare Results

Create a simple comparison:

```bash
# Baseline
torchrun --nproc_per_node=2 src/train_ddp.py --config configs/baseline.yaml | tee baseline.log

# Optimized
torchrun --nproc_per_node=2 src/train_ddp.py --config configs/optimized.yaml | tee optimized.log

# Compare throughput
grep "Throughput" baseline.log | tail -1
grep "Throughput" optimized.log | tail -1
```

## Expected Results

You should see approximately:

| Metric | Baseline | Optimized | Improvement |
|--------|----------|-----------|-------------|
| Throughput | ~720 samples/s | ~900 samples/s | +25% |
| Step Time | ~52ms | ~42ms | -19% |
| GPU Idle | 18.5% | 4.2% | -77% |

## 6. Visualize in Nsight Systems

```bash
# Open the profile in Nsight Systems GUI
nsys-ui results/profiles/profile_2gpu_*.nsys-rep
```

In the UI:
1. Find the **NCCL** row in the timeline
2. Look for **gaps** between compute kernels and AllReduce
3. Check the **NVTX** ranges we added (forward_pass, backward_pass, optimizer_step)

## Next Steps

### Scale to More GPUs

```bash
# 4 GPUs
torchrun --nproc_per_node=4 src/train_ddp.py --config configs/optimized.yaml

# Multi-node (2 nodes, 4 GPUs each)
# Node 0:
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=0 \
    --master_addr="10.0.0.1" --master_port=29500 \
    src/train_ddp.py --config configs/optimized.yaml

# Node 1:
torchrun --nproc_per_node=4 --nnodes=2 --node_rank=1 \
    --master_addr="10.0.0.1" --master_port=29500 \
    src/train_ddp.py --config configs/optimized.yaml
```

### Run Full Scaling Study

```bash
bash scripts/run_experiments.sh
```

This runs experiments with 1, 2, and 4 GPUs for both baseline and optimized configs.

### Customize Configuration

Edit `configs/baseline.yaml` or `configs/optimized.yaml`:

```yaml
model:
  type: "llama"
  hidden_dim: 1024  # Increase model size
  num_layers: 12

training:
  batch_size: 64  # Increase batch size

optimization:
  bucket_cap_mb: 75  # Tune bucket size
  mixed_precision: true
```

## Troubleshooting

### Issue: "NCCL initialization failed"

**Solution**: Check that:
- All GPUs are visible: `nvidia-smi`
- NCCL is installed: `python -c "import torch; print(torch.cuda.nccl.version())"`
- No other process is using GPUs

### Issue: "Out of memory"

**Solution**:
- Reduce batch size in config
- Enable mixed precision
- Use gradient accumulation

### Issue: "No profiling data"

**Solution**:
- Make sure Nsight Systems is installed
- Check that profiling is enabled in config: `profiling.enabled: true`
- Use `--profile` flag when running

## Common Commands Cheatsheet

```bash
# Run training
torchrun --nproc_per_node=N src/train_ddp.py --config CONFIG

# Profile with Nsight
bash scripts/profile_nccl.sh N CONFIG

# Analyze bottlenecks
python src/profiling/bottleneck_analyzer.py --profile PROFILE.nsys-rep

# Run experiments
bash scripts/run_experiments.sh

# View profile
nsys-ui PROFILE.nsys-rep

# Check GPU status
nvidia-smi

# Monitor GPU usage
watch -n 1 nvidia-smi
```

## Learning Resources

- [README.md](README.md) - Full documentation
- [CONTRIBUTING.md](CONTRIBUTING.md) - Contribution guide
- Notebooks in `notebooks/` - Interactive analysis

---

**Ready to optimize your distributed training! 🚀**

Questions? Open an issue or check the FAQ in README.md
