#!/bin/bash
# Nsight Systems Profiling Wrapper for Distributed Training
# This script captures NCCL collective operations and CUDA kernels

set -e

# Configuration
NUM_GPUS=${1:-2}
CONFIG=${2:-configs/baseline.yaml}
OUTPUT_DIR="results/profiles"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Create output directory
mkdir -p $OUTPUT_DIR

# Nsight Systems configuration
NSYS_OUTPUT="${OUTPUT_DIR}/profile_${NUM_GPUS}gpu_${TIMESTAMP}"

echo "=========================================="
echo "NCCL Profiling Configuration"
echo "=========================================="
echo "GPUs:          $NUM_GPUS"
echo "Config:        $CONFIG"
echo "Output:        ${NSYS_OUTPUT}.nsys-rep"
echo "=========================================="

# Enable NCCL debugging (optional, for log analysis)
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,COLL

# Enable NCCL performance monitoring
export NCCL_P2P_DISABLE=0  # Enable P2P when possible
export NCCL_IB_DISABLE=0   # Enable InfiniBand if available

# Run profiling
echo "Starting profiling..."
echo "Note: First few steps will be warmup (not profiled)"

nsys profile \
    --trace=cuda,nvtx,nccl,osrt \
    --output=${NSYS_OUTPUT} \
    --force-overwrite=true \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --sample=none \
    --backtrace=none \
    torchrun \
        --nproc_per_node=$NUM_GPUS \
        --master_port=29500 \
        src/train_ddp.py \
        --config $CONFIG \
        --profile

echo ""
echo "=========================================="
echo "Profiling completed!"
echo "=========================================="
echo "View results with:"
echo "  nsys-ui ${NSYS_OUTPUT}.nsys-rep"
echo ""
echo "Or generate report:"
echo "  nsys stats ${NSYS_OUTPUT}.nsys-rep"
echo "=========================================="

# Generate text report
echo "Generating summary report..."
nsys stats ${NSYS_OUTPUT}.nsys-rep > ${NSYS_OUTPUT}_stats.txt 2>&1 || true

echo ""
echo "Key metrics to look for in Nsight Systems UI:"
echo "1. NCCL row - Look for AllReduce operations"
echo "2. GPU utilization - Identify idle gaps"
echo "3. CUDA kernels - Check compute vs communication overlap"
echo "4. NVTX ranges - Custom markers for profiling sections"
