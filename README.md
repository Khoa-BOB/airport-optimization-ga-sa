# Airport Placement Optimization

Comparative study of Genetic Algorithm (GA) and Simulated Annealing (SA) for optimal airport placement to minimize total distance from cities to nearest airports.

## Table of Contents
- [Overview](#overview)
- [Problem Description](#problem-description)
- [Algorithms](#algorithms)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Local Execution](#local-execution)
  - [Multiprocessing (Recommended)](#multiprocessing-recommended)
- [Visualization](#visualization)
- [Results](#results)
- [References](#references)

## Overview

This project implements and compares two optimization algorithms for the airport placement problem:
- **Genetic Algorithm (GA)**: Population-based evolutionary approach
- **Simulated Annealing (SA)**: Probabilistic metaheuristic inspired by metallurgy

Both algorithms are evaluated on 1000 randomly generated problem instances with varying numbers of cities and airports.

## Problem Description

**Objective**: Place K airports in a 2D plane to minimize the total distance from N cities to their nearest airport.

**Formulation**:
```
Minimize: Σ(distance from city_i to nearest airport)
Decision Variables: Airport locations (x₁, y₁, x₂, y₂, ..., xₖ, yₖ)
Constraints: 0 ≤ x, y ≤ 100
```

## Algorithms

### Genetic Algorithm
- **Population Size**: 100
- **Generations**: 300
- **Selection**: Tournament selection (k=3)
- **Crossover**: Blend crossover (BLX-α) with rate 0.9
- **Mutation**: Gaussian mutation with rate 0.1
- **Elitism**: Top 1 individual preserved

### Simulated Annealing
- **Initial Temperature**: 1000.0
- **Cooling Rate**: 0.995 (geometric cooling)
- **Stop Temperature**: 0.001
- **Max Iterations**: 5000
- **Neighborhood**: Gaussian perturbation (σ=2.0)

## Project Structure

```
.
├── main.py                          # Original serial implementation
├── main_multi.py                    # Multiprocessing version
├── genetic_algorithm.py             # GA implementation
├── simulated_annealing.py           # SA implementation
├── city_generator.py                # Random city generation
├── citi_class.py                    # City class definition
├── input_generator.py               # Generate random inputs
├── visualizer.py                    # Plotting and visualization
├── inputs.csv                       # Problem instances (N, K pairs - 1000 instances)
├── inputs_small.csv                 # Small test dataset
├── Results/                         # Multiprocessing output directory
│   ├── GA_performances.csv
│   ├── SA_performances.csv
│   ├── GA_convergence_histories.pkl
│   ├── SA_convergence_histories.pkl
│   └── summary_statistics.csv
├── Results_SingleCore/              # Single-core output directory
│   ├── GA_performances.csv
│   ├── SA_performances.csv
│   └── summary_statistics.csv
├── Output_Image/                    # Performance comparison plots
│   ├── Result_MultiProcessing.png
│   └── Result_SingleProcessor.png
├── Data_Visualization/              # Additional visualizations
├── data/                            # Data directory
└── README.md                        # This file
```

## Installation

### Requirements
- Python 3.7+
- NumPy
- Matplotlib
- tqdm (optional, for progress bars)

### Setup

```bash
# Clone or download the project
cd Project

# Install dependencies
pip install numpy matplotlib tqdm

# Or using conda
conda install numpy matplotlib tqdm
```

## Usage

### Local Execution

#### Single-threaded (Original)
```bash
python main.py
```

#### Multiprocessing (Recommended)
```bash
# Use default workers (CPU count - 1)
python main_multi.py

# Specify number of workers
python main_multi.py --workers 4

# With verbose output
python main_multi.py --workers 4 --verbose

# Custom seed for reproducibility
python main_multi.py --seed 42
```

**Command-line options:**
- `--workers N` - Number of parallel workers (default: CPU count - 1)
- `--seed N` - Random seed (default: 42)
- `--verbose` - Print per-instance progress
- `--no-progress` - Disable tqdm progress bar

## Visualization

Generate all plots after experiments complete:

```bash
python visualizer.py
```

**Generated plots:**
1. `GA_convergence_plot.png` - All 1000 GA convergence curves
2. `SA_convergence_plot.png` - All 1000 SA convergence curves
3. `convergence_comparison.png` - Side-by-side GA vs SA comparison
4. `GA_statistics.png` - GA performance statistics
5. `SA_statistics.png` - SA performance statistics

**Features:**
- All convergence curves plotted with transparency
- Mean convergence curve (bold red line)
- ±1 standard deviation shaded area
- Automatic log scale for large ranges
- Performance histograms and scatter plots

## Results

Results are saved in the `Results/` directory:

### CSV Files
- `GA_performances.csv` - Best distance, accuracy, time for each GA run
- `SA_performances.csv` - Best distance, accuracy, time for each SA run
- `summary_statistics.csv` - Mean and std for both algorithms

### Pickle Files
- `GA_convergence_histories.pkl` - List of 1000 convergence histories (GA)
- `SA_convergence_histories.pkl` - List of 1000 convergence histories (SA)

### Metrics
- **Best Distance**: Total distance from all cities to nearest airports
- **Accuracy**: Best distance / (N × K) - normalized performance metric
- **Time (s)**: Wall-clock time for algorithm execution
- **Normalized Time**: Time / (N × K) - time efficiency metric

## Performance Tips

### Local Machine
1. Use `main_multi.py` for parallel execution
2. Leave 1-2 cores free: `--workers $(nproc --ignore=2)`
3. Monitor memory usage for large instances

## Troubleshooting

### Common Issues

**Import errors:**
```bash
pip install numpy matplotlib
```

**Progress bar not showing:**
```bash
pip install tqdm
# Or use --no-progress flag
```

**Out of memory:**
- Reduce `--workers`

**Slow multiprocessing:**
- Check worker count matches CPU cores
- Verify not using `--workers 1`
- Small datasets may have overhead

## File Generation

### Input Generation
To create custom problem instances:

```python
import csv
import numpy as np

# Generate random (N, K) pairs
instances = []
for _ in range(1000):
    N = np.random.randint(10, 200)  # Cities
    K = np.random.randint(2, 20)    # Airports
    instances.append((N, K))

# Save to CSV
with open('inputs.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['N', 'K'])
    writer.writerows(instances)
```

## Algorithm Details

### Genetic Algorithm Workflow
1. Initialize random population
2. Evaluate fitness (total distance)
3. Select parents via tournament
4. Apply crossover and mutation
5. Preserve elite individuals
6. Repeat for 300 generations

### Simulated Annealing Workflow
1. Start with random solution
2. Generate neighbor by perturbation
3. Accept if better, or with probability exp(-Δ/T)
4. Cool down temperature
5. Repeat until convergence

## References

### Genetic Algorithm
**Gaussian Mutation:**
- [GeeksforGeeks: Mutation Algorithms for Real-Valued Parameters](https://www.geeksforgeeks.org/dsa/mutation-algorithms-for-real-valued-parameters-ga/)
- [ArXiv: Gaussian Mutation](https://arxiv.org/pdf/2201.00285)

**Blend Crossover (BLX-α):**
- Used for continuous optimization problems
- α = 0.3 for exploration beyond parent range

### Simulated Annealing
**Geometric Cooling Schedule:**
- T(t+1) = α × T(t), where α = 0.995
- Balances exploration and exploitation

**Acceptance Probability:**
- Metropolis criterion: min(1, exp(-Δ/T))

## Contributing

Feel free to open issues or submit pull requests for improvements.

## License

This project is for academic purposes.

## Contact

For questions or issues, please open a GitHub issue or contact the project maintainer.
