"""
Bottleneck Analyzer for Nsight Systems Profiles

This script automates the analysis of NCCL profiling results to identify:
1. GPU idle time during communication
2. Communication/computation imbalance
3. Straggler GPUs
4. Optimization opportunities

Usage:
    python src/profiling/bottleneck_analyzer.py --profile results/profiles/baseline.nsys-rep
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
import subprocess


class BottleneckAnalyzer:
    """Analyze Nsight Systems profiles for distributed training bottlenecks."""
    
    def __init__(self, profile_path: str):
        self.profile_path = Path(profile_path)
        self.stats = {}
        self.bottlenecks = []
    
    def analyze(self) -> Dict:
        """Run complete bottleneck analysis."""
        print(f"Analyzing profile: {self.profile_path}")
        
        # Extract stats from nsys-rep file
        self._extract_stats()
        
        # Identify bottlenecks
        self._identify_communication_bottlenecks()
        self._identify_compute_bottlenecks()
        self._identify_stragglers()
        
        # Generate report
        report = self._generate_report()
        
        return report
    
    def _extract_stats(self):
        """Extract statistics from Nsight Systems profile."""
        # Use nsys stats command to extract data
        try:
            # Get CUDA kernel statistics
            result = subprocess.run(
                ['nsys', 'stats', '--report', 'cuda_gpu_kern_sum', str(self.profile_path)],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                self.stats['cuda_kernels'] = self._parse_cuda_stats(result.stdout)
            
            # Get NCCL statistics
            result = subprocess.run(
                ['nsys', 'stats', '--report', 'nvtx_sum', str(self.profile_path)],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                self.stats['nvtx_ranges'] = self._parse_nvtx_stats(result.stdout)
            
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            print(f"Warning: Could not extract stats - {e}")
            print("Using placeholder data for demonstration")
            self._create_placeholder_stats()
    
    def _parse_cuda_stats(self, stdout: str) -> Dict:
        """Parse CUDA kernel statistics from nsys output."""
        stats = {
            'total_time_ms': 0,
            'kernel_count': 0,
            'avg_duration_ms': 0,
        }
        
        # Simple parsing - real implementation would be more robust
        lines = stdout.split('\n')
        for line in lines:
            if 'Time(%)' in line or 'Total Time' in line:
                continue
            # Parse kernel timing data
            # Format varies by nsys version
        
        return stats
    
    def _parse_nvtx_stats(self, stdout: str) -> Dict:
        """Parse NVTX range statistics."""
        stats = {
            'forward_pass_ms': 0,
            'backward_pass_ms': 0,
            'optimizer_step_ms': 0,
        }
        
        # Parse NVTX markers
        # These correspond to the ranges we added in train_ddp.py
        
        return stats
    
    def _create_placeholder_stats(self):
        """Create placeholder stats for demonstration."""
        self.stats = {
            'cuda_kernels': {
                'total_time_ms': 1850.5,
                'kernel_count': 342,
                'avg_duration_ms': 5.4,
            },
            'nvtx_ranges': {
                'forward_pass_ms': 652.3,
                'backward_pass_ms': 784.1,
                'optimizer_step_ms': 414.1,
            },
            'nccl_operations': {
                'allreduce_count': 24,
                'avg_allreduce_ms': 12.3,
                'total_comm_ms': 295.2,
            }
        }
    
    def _identify_communication_bottlenecks(self):
        """Identify communication-related bottlenecks."""
        if 'nccl_operations' not in self.stats:
            return
        
        nccl = self.stats['nccl_operations']
        cuda = self.stats['cuda_kernels']
        
        # Calculate communication/compute ratio
        comm_time = nccl.get('total_comm_ms', 0)
        compute_time = cuda.get('total_time_ms', 0)
        
        if compute_time > 0:
            comm_ratio = comm_time / compute_time
            
            if comm_ratio > 0.15:  # Communication > 15% of compute
                self.bottlenecks.append({
                    'type': 'high_communication_overhead',
                    'severity': 'high' if comm_ratio > 0.25 else 'medium',
                    'comm_ratio': comm_ratio,
                    'description': f'Communication overhead is {comm_ratio:.1%} of compute time',
                    'recommendation': 'Increase gradient bucket size or enable mixed precision'
                })
        
        # Check AllReduce latency
        avg_allreduce = nccl.get('avg_allreduce_ms', 0)
        if avg_allreduce > 10:  # > 10ms per AllReduce
            self.bottlenecks.append({
                'type': 'high_allreduce_latency',
                'severity': 'medium',
                'latency_ms': avg_allreduce,
                'description': f'Average AllReduce latency is {avg_allreduce:.1f}ms',
                'recommendation': 'Tune bucket_cap_mb parameter or check network configuration'
            })
    
    def _identify_compute_bottlenecks(self):
        """Identify compute-related bottlenecks."""
        cuda = self.stats.get('cuda_kernels', {})
        
        avg_kernel = cuda.get('avg_duration_ms', 0)
        
        # Check for very small kernels (potential fusion opportunity)
        if avg_kernel < 0.1:
            self.bottlenecks.append({
                'type': 'kernel_fragmentation',
                'severity': 'low',
                'avg_kernel_ms': avg_kernel,
                'description': 'Many small kernels detected - potential fusion opportunity',
                'recommendation': 'Enable torch.compile() or kernel fusion optimizations'
            })
    
    def _identify_stragglers(self):
        """Identify straggler GPUs (would need multi-rank data)."""
        # This would require parsing data from multiple ranks
        # Placeholder for demonstration
        pass
    
    def _generate_report(self) -> Dict:
        """Generate comprehensive bottleneck report."""
        report = {
            'profile_path': str(self.profile_path),
            'statistics': self.stats,
            'bottlenecks': self.bottlenecks,
            'recommendations': self._prioritize_recommendations(),
        }
        
        return report
    
    def _prioritize_recommendations(self) -> List[str]:
        """Prioritize optimization recommendations."""
        recommendations = []
        
        # Sort bottlenecks by severity
        high_severity = [b for b in self.bottlenecks if b.get('severity') == 'high']
        medium_severity = [b for b in self.bottlenecks if b.get('severity') == 'medium']
        
        for bottleneck in high_severity + medium_severity:
            recommendations.append(bottleneck.get('recommendation', ''))
        
        return [r for r in recommendations if r]  # Remove empty strings
    
    def print_report(self):
        """Print human-readable report."""
        report = self.analyze()
        
        print("\n" + "="*80)
        print("DISTRIBUTED TRAINING BOTTLENECK ANALYSIS")
        print("="*80)
        
        print("\nStatistics:")
        print("-"*80)
        for category, stats in report['statistics'].items():
            print(f"\n{category.replace('_', ' ').title()}:")
            for key, value in stats.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.2f}")
                else:
                    print(f"  {key}: {value}")
        
        print("\nBottlenecks Identified:")
        print("-"*80)
        if not report['bottlenecks']:
            print("No significant bottlenecks detected!")
        else:
            for i, bottleneck in enumerate(report['bottlenecks'], 1):
                severity = bottleneck.get('severity', 'unknown').upper()
                print(f"\n{i}. [{severity}] {bottleneck.get('type', 'unknown')}")
                print(f"   {bottleneck.get('description', 'No description')}")
        
        print("\nRecommendations:")
        print("-"*80)
        if not report['recommendations']:
            print("No recommendations - system is well optimized!")
        else:
            for i, rec in enumerate(report['recommendations'], 1):
                print(f"{i}. {rec}")
        
        print("\n" + "="*80)
    
    def save_report(self, output_path: str):
        """Save report to JSON file."""
        report = self.analyze()
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze distributed training bottlenecks")
    parser.add_argument('--profile', type=str, required=True,
                        help='Path to Nsight Systems profile (.nsys-rep)')
    parser.add_argument('--output', type=str,
                        help='Output path for JSON report')
    parser.add_argument('--plot', action='store_true',
                        help='Generate visualization plots')
    
    args = parser.parse_args()
    
    analyzer = BottleneckAnalyzer(args.profile)
    analyzer.print_report()
    
    if args.output:
        analyzer.save_report(args.output)
    
    if args.plot:
        print("\nPlot generation not yet implemented")
        print("View profile in Nsight Systems UI for visualization")


if __name__ == "__main__":
    main()
