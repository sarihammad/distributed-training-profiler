# Distributed LLM Training Profiler

Production-ready tooling for profiling and optimizing distributed deep learning training. The focus is NCCL communication, GPU idle time, and overlap strategies that improve multi-GPU efficiency.

## Scope

- Profile NCCL collectives and CUDA kernels
- Identify synchronization and straggler bottlenecks
- Apply bucketing, overlap, and mixed precision optimizations
- Validate results with scaling studies and roofline analysis

## Project Layout

```
./
├── src/
│   ├── models/
│   ├── profiling/
│   ├── optimization/
│   └── train_ddp.py
├── configs/
├── scripts/
├── tests/
├── docker/
├── requirements.txt
└── README.md
```

## Quick Start

### Prerequisites

- CUDA 11.8+
- NCCL 2.12+
- NVIDIA Nsight Systems
- Python 3.8+
- Multi-GPU system

### Install

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
# Baseline training (2 GPUs)
torchrun --nproc_per_node=2 src/train_ddp.py --config configs/baseline.yaml

# With profiling enabled
NCCL_DEBUG=INFO torchrun --nproc_per_node=2 \
  src/train_ddp.py --config configs/baseline.yaml --profile
```

## Profiling Flow

1. Capture Nsight Systems traces with NCCL enabled.
2. Analyze GPU idle time, AllReduce latency, and stragglers.
3. Apply bucketing and overlap changes.
4. Re-profile and compare.

### Capture

```bash
nsys profile \
  --trace=cuda,nvtx,nccl \
  --output=results/profiles/baseline_4gpu \
  --force-overwrite=true \
  --capture-range=cudaProfilerApi \
  torchrun --nproc_per_node=4 src/train_ddp.py --config configs/baseline.yaml
```

### Analyze

```bash
python scripts/analyze_traces.py \
  --profile results/profiles/baseline_4gpu.nsys-rep \
  --output results/metrics/bottleneck_report.json
```

## Optimization Notes

### Gradient Bucketing

```python
from torch.nn.parallel import DistributedDataParallel as DDP

model = DDP(
    model,
    device_ids=[local_rank],
    bucket_cap_mb=50,
    gradient_as_bucket_view=True,
)
```

### Overlap

```python
model = DDP(
    model,
    device_ids=[local_rank],
    bucket_cap_mb=50,
    find_unused_parameters=False,
    broadcast_buffers=False,
    static_graph=True,
)
```

### Mixed Precision

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    output = model(input)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

## Testing

```bash
pytest tests/test_communication.py -v
pytest tests/test_performance.py -v --benchmark
```

## Contributing

See `CONTRIBUTING.md`.

## License

MIT. See `LICENSE`.
