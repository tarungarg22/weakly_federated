#!/usr/bin/env python3
"""
Calculate average results across all clients for each experiment subfolder.
Creates a new file 'average_results.log' in each subfolder.
"""

import os
import glob
from pathlib import Path

def parse_results_file(file_path):
    """Parse a results.log file and extract metrics."""
    metrics = {}
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if ':' in line and line.split(':')[0].strip() in [
                'Core Dice', 'Core IoU', 'Core HD95', 
                'Edema Dice', 'Edema IoU', 'Edema HD95'
            ]:
                key, value = line.split(':')
                metrics[key.strip()] = float(value.strip())
    return metrics

def calculate_average(results_dir):
    """Calculate average metrics across all clients in a subfolder."""
    # Find all client subdirectories
    client_dirs = sorted([d for d in Path(results_dir).iterdir() if d.is_dir() and d.name.startswith('client_')])
    
    if not client_dirs:
        print(f"No client directories found in {results_dir}")
        return
    
    # Collect metrics from all clients
    all_metrics = []
    client_names = []
    
    for client_dir in client_dirs:
        results_file = client_dir / 'results.log'
        if results_file.exists():
            metrics = parse_results_file(results_file)
            if metrics:
                all_metrics.append(metrics)
                client_names.append(client_dir.name)
                print(f"  Loaded {client_dir.name}: {metrics}")
        else:
            print(f"  Warning: {results_file} not found")
    
    if not all_metrics:
        print(f"No valid results found in {results_dir}")
        return
    
    # Calculate averages
    avg_metrics = {}
    metric_keys = all_metrics[0].keys()
    
    for key in metric_keys:
        values = [m[key] for m in all_metrics if key in m]
        avg_metrics[key] = sum(values) / len(values)
    
    # Write average results
    output_file = Path(results_dir) / 'average_results.log'
    with open(output_file, 'w') as f:
        f.write(f"Average Results Across {len(all_metrics)} Clients\n")
        f.write(f"Clients: {', '.join(client_names)}\n")
        f.write("="*50 + "\n\n")
        for key, value in avg_metrics.items():
            f.write(f"{key}: {value:.3f}\n")
    
    print(f"  ✓ Created {output_file}")
    print(f"    Average metrics: {avg_metrics}\n")

def main():
    # Base directory
    base_dir = Path('/home/tarun/weakly_federated/results/exp_5')
    
    if not base_dir.exists():
        print(f"Error: {base_dir} does not exist")
        return
    
    # Find all experiment subdirectories
    exp_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir()])
    
    print(f"Found {len(exp_dirs)} experiment directories\n")
    
    for exp_dir in exp_dirs:
        print(f"Processing: {exp_dir.name}")
        calculate_average(exp_dir)

if __name__ == "__main__":
    main()
