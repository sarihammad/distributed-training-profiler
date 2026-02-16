# Distributed Training Profiler - Docker Environment
# Base image with CUDA and PyTorch

FROM nvcr.io/nvidia/pytorch:23.10-py3

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    vim \
    htop \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Install Nsight Systems (for profiling)
# Note: This is a placeholder - actual installation may vary
# RUN wget https://developer.download.nvidia.com/devtools/nsight-systems/... && \
#     dpkg -i nsight-systems-*.deb

# Copy project files
COPY requirements.txt /workspace/
COPY . /workspace/

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install project in editable mode
RUN pip install -e .

# Create directories for results
RUN mkdir -p results/profiles results/metrics results/visualizations

# Set environment variables for distributed training
ENV NCCL_DEBUG=INFO
ENV NCCL_IB_DISABLE=0
ENV NCCL_P2P_DISABLE=0

# Expose ports for distributed training
EXPOSE 29500

# Default command
CMD ["/bin/bash"]

# Usage:
# Build: docker build -t distributed-training-profiler .
# Run:   docker run --gpus all -it --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
#        -v $(pwd)/results:/workspace/results \
#        distributed-training-profiler
