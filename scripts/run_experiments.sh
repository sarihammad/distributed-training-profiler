#!/bin/bash
# Automated Scaling Study Script
# Runs training with different GPU counts to measure scaling efficiency

set -e

# Configuration
CONFIGS=("configs/baseline.yaml" "configs/optimized.yaml")
GPU_COUNTS=(1 2 4)
OUTPUT_DIR="results/scaling_study"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

mkdir -p $OUTPUT_DIR

echo "=========================================="
echo "Distributed Training Scaling Study"
echo "=========================================="
echo "Timestamp: $TIMESTAMP"
echo "Output:    $OUTPUT_DIR"
echo ""

# Function to run single experiment
run_experiment() {
    local config=$1
    local num_gpus=$2
    local config_name=$(basename $config .yaml)
    
    echo "------------------------------------------"
    echo "Running: $config_name with $num_gpus GPUs"
    echo "------------------------------------------"
    
    if [ $num_gpus -eq 1 ]; then
        # Single GPU - no distributed
        python src/train_ddp.py --config $config 2>&1 | tee ${OUTPUT_DIR}/${config_name}_${num_gpus}gpu_${TIMESTAMP}.log
    else
        # Multi-GPU with torchrun
        torchrun \
            --nproc_per_node=$num_gpus \
            --master_port=29500 \
            src/train_ddp.py \
            --config $config \
            2>&1 | tee ${OUTPUT_DIR}/${config_name}_${num_gpus}gpu_${TIMESTAMP}.log
    fi
    
    echo ""
}

# Run all experiments
for config in "${CONFIGS[@]}"; do
    echo "=========================================="
    echo "Configuration: $(basename $config)"
    echo "=========================================="
    
    for num_gpus in "${GPU_COUNTS[@]}"; do
        run_experiment $config $num_gpus
        sleep 2  # Brief pause between experiments
    done
done

echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
echo ""
echo "Analyze results with:"
echo "  python scripts/analyze_scaling.py --dir $OUTPUT_DIR"
echo ""
echo "Results saved to: $OUTPUT_DIR"
