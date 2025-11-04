# Anubis: HMM Regime Detection Framework

Named after the Egyptian god who weighed and judged hearts, Anubis evaluates and weighs Hidden Markov Models (HMMs) to identify optimal regime detection models for time series data.

## Overview

Anubis is a parallel HMM evaluation framework designed for regime detection in time series data, particularly focused on macroeconomic signals. It implements an expanding-window approach with warm-start initialization to efficiently evaluate multiple HMM specifications across growing training sets.

## Key Features

### Multiple HMM Model Types
- **Gaussian HMM**: Standard Gaussian emissions
- **Gaussian Mixture Model (GMM) HMM**: Mixture of Gaussians for complex distributions
- **Autoregressive HMM (ARHMM)**: Autoregressive dynamics within states

### Expanding-Window Framework
- Starts with a configurable fraction of data (default: 50%)
- Incrementally expands training window (default: 10% steps)
- Trains models on progressively larger datasets up to 100%
- Evaluates out-of-sample performance at each expansion

### Warm-Start Optimization
- Each iteration initializes from the best model of the previous step
- Improves convergence speed and model consistency
- Reduces computational overhead for sequential expansions

### Parallel Processing Architecture
- Two-level parallelization:
  1. Different model specifications run in separate processes
  2. Within each spec, expansions run sequentially with warm-starting
- Prevents slow models (e.g., ARHMM) from blocking faster ones

### Comprehensive Evaluation Metrics

**In-Sample Metrics:**
- AIC (Akaike Information Criterion)
- BIC (Bayesian Information Criterion)
- Silhouette Score
- Calinski-Harabasz Index
- Davies-Bouldin Index
- Perplexity
- EI (Entropy Index)

**Out-of-Sample Metrics:**
- Log-Likelihood
- Silhouette Score
- Calinski-Harabasz Index
- Davies-Bouldin Index
- Perplexity
- EI (Entropy Index)

### Regime Assignment
- Distance-based regime matching across model iterations
- Weighted combination of mean and covariance distances
- Consistent regime labeling for temporal analysis

## Installation

### Requirements

```bash
pip install -r requirements.txt
```

### Dependencies

- numpy>=1.20.0
- pandas>=1.3.0
- scikit-learn>=1.0.0
- matplotlib>=3.4.0
- hmmlearn>=0.2.8
- statsmodels>=0.13.0
- pyarrow>=7.0.0
- fastparquet>=0.8.0
- cvxpy>=1.5.0
- pyscipopt>=4.0.0
- scipy>=1.7.0
- joblib>=1.1.0
- tqdm>=4.62.0

## Usage

### Basic Example

```python
import pandas as pd
from anubis import Anubis

# Load your time series data
data = pd.read_parquet("your_data.parquet")
data.index = pd.to_datetime(data.index)

# Define model specifications
model_list = [
    {"model_type": "gaussian", "n": k, "covariance_type": "full", "n_iter": 5, "tol": 1e-2}
    for k in range(2, 7)
]

# Create Anubis instance
anubis = Anubis(
    data=data,
    model_list=model_list,
    out_dir='outputs',
    n_jobs=4,
    initial_train_frac=0.5,
    increment_frac=0.1,
    n_init=12
)

# Run the pipeline
anubis.run()
```

### Gaussian Mixture HMM Example

```python
model_list = [
    {
        "model_type": "gmm",
        "n": k,
        "covariance_type": "full",
        "n_iter": 5,
        "tol": 1e-2,
        "n_mix": 3
    }
    for k in range(2, 7)
]
```

### Autoregressive HMM Example

```python
model_list = [
    {
        "model_type": "arhmm",
        "n": k,
        "covariance_type": "full",
        "n_iter": 5,
        "tol": 1e-2,
        "alpha": 1.0,
        "p": 1
    }
    for k in range(2, 7)
]
```

## Configuration Parameters

### Anubis Class Parameters

- **data** (pd.DataFrame): Time series data with datetime index
- **model_list** (list): List of model specification dictionaries
- **out_dir** (str): Output directory for results and models (default: 'outputs')
- **n_jobs** (int): Number of parallel processes (default: 4)
- **initial_train_frac** (float): Initial training data fraction (default: 0.6)
- **increment_frac** (float): Increment fraction per expansion (default: 0.1)
- **n_init** (int): Number of random initializations per window (default: 2)

### Model Specification Parameters

**Common Parameters:**
- **model_type** (str): "gaussian", "gmm", or "arhmm"
- **n** (int): Number of hidden states
- **covariance_type** (str): "full", "diag", "spherical", or "tied"
- **n_iter** (int): Maximum EM iterations
- **tol** (float): Convergence threshold

**GMM-Specific:**
- **n_mix** (int): Number of mixture components per state

**ARHMM-Specific:**
- **alpha** (float): Regularization parameter
- **p** (int): Autoregressive order
- **alpha_is_free** (bool): Whether alpha is learnable

## Output

### Directory Structure

```
outputs/
├── expanding_eval_results.csv    # Comprehensive evaluation results
└── models/                        # Saved model objects
    ├── gaussian_N=2_cov=full_iter1_tsize*.pkl
    ├── gaussian_N=3_cov=full_iter1_tsize*.pkl
    └── ...
```

### Results CSV Columns

- **Iteration**: Expansion iteration number
- **TrainSize**: Number of training samples
- **TrainFraction**: Fraction of total data used
- **ModelType**: Type of HMM
- **N**: Number of hidden states
- **IS_*** : In-sample metrics
- **OOS_***: Out-of-sample metrics
- **BestInitTrainLogL**: Best training log-likelihood across random initializations

## Project Structure

- **anubis.py**: Main Anubis class with parallel execution logic
- **hmm_models.py**: HMM model implementations (Gaussian, GMM, ARHMM)
- **utils.py**: Utility functions for fitting and scoring
- **regime_assignment.py**: Regime distance calculation and assignment
- **regime_assignment_testing.py**: Testing utilities for regime assignment
- **main.py**: Example usage script
- **clean_outputs.py**: Output directory cleanup utility
- **stress_test.py**: Performance testing utilities

## How It Works

1. **Initialization**: Define model specifications and data
2. **Parallel Execution**: Each model spec runs in a separate process
3. **Sequential Expansion**: Within each spec:
   - Start with initial_train_frac of data
   - Fit model with n_init random initializations
   - Select best model based on log-likelihood
   - Increment training size by increment_frac
   - Warm-start next iteration from best model
   - Repeat until 100% of data is used
4. **Evaluation**: Calculate in-sample and out-of-sample metrics at each step
5. **Persistence**: Save models and results to disk
6. **Aggregation**: Combine results into comprehensive CSV

## Use Cases

- **Macroeconomic Regime Detection**: Identify market states (bull/bear/sideways)
- **Risk Management**: Detect regime shifts for portfolio adjustment
- **Trading Strategies**: Adapt strategies based on detected regimes
- **Model Selection**: Compare HMM specifications systematically
- **Time Series Analysis**: Understand structural breaks and dynamics

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

See LICENSE file for details.

## Citation

If you use Anubis in your research, please cite this repository.

## Acknowledgments

Named after Anubis, the ancient Egyptian god of weighing and judging, this framework similarly weighs and evaluates HMM models to determine the optimal configuration for regime detection.
