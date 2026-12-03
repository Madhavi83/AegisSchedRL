# AegisSchedRL

## Adaptive Task Scheduling and Load Balancing in Edge–Cloud Environments Using Guarded Actor–Critic Reinforcement Learning

## Overview

AegisSchedRL is an intelligent task scheduling and load balancing framework designed for dynamic Edge–Cloud computing environments. It integrates Proximal Policy Optimization (PPO) with a hybrid guard mechanism to provide adaptive, constraint-aware, and SLA-oriented task scheduling.

The framework combines reinforcement learning with deterministic feasibility validation to improve task allocation, resource utilization, execution latency, energy efficiency, and service-level agreement (SLA) compliance.

The implementation includes an event-driven Edge–Cloud simulator, independent PyTorch Actor and Critic networks, proposal-level PPO learning, six feasibility checks, deterministic fallback scheduling, task deferral, multiple baseline algorithms, and comprehensive experimental evaluation tools.

The current implementation uses a Python-based simulation backend.

## Key Contributions

- Guarded Actor–Critic reinforcement learning architecture for adaptive task scheduling.
- PPO-based policy optimization for intelligent Edge–Cloud resource allocation.
- Hybrid guard mechanism with six feasibility conditions.
- Deterministic fallback scheduling for infeasible task assignments.
- Adaptive task deferral when no feasible execution node is available.
- Multi-objective reward formulation incorporating delay, energy consumption, load balancing, and SLA compliance.
- Proposal-level PPO learning that preserves the original policy decision during guard-based execution.
- Comparative evaluation against eight baseline scheduling methods.
- Experimental analysis covering ablation, robustness, sensitivity, and scalability.

## Proposed Framework

AegisSchedRL consists of the following integrated components:

### 1. State Representation

The framework constructs a state representation using task characteristics and the current Edge–Cloud resource conditions.

The state incorporates:

- Task computational requirements.
- Task priority and deadline.
- CPU availability.
- Memory availability.
- Queue utilization.
- Residual energy.
- Network bandwidth.
- Communication latency.
- Current resource utilization.

### 2. PPO Actor–Critic Architecture

The Actor–Critic architecture consists of two independent neural networks.

**Actor Network**
- Generates task scheduling decisions.
- Produces a probability distribution over candidate execution nodes.
- Uses categorical action sampling during training.
- Uses greedy action selection during evaluation.

**Critic Network**
- Estimates the expected value of the current system state.
- Supports advantage estimation.
- Guides policy optimization through PPO updates.

### 3. Hybrid Guard Mechanism

The hybrid guard validates the Actor's proposed scheduling decision using six feasibility conditions:

1. CPU Capacity Constraint
2. Memory Availability Constraint
3. Queue Capacity Constraint
4. Residual Energy Constraint
5. Communication Latency Constraint
6. Task Deadline Constraint

The guard determines whether the proposed execution node can safely accommodate the task.

### 4. Deterministic Fallback and Task Deferral

The framework handles infeasible scheduling decisions through three possible outcomes:

- **Accept:** Execute the task on the proposed node when all feasibility conditions are satisfied.
- **Fallback:** Redirect the task to an alternative feasible node using deterministic ranking.
- **Defer:** Temporarily postpone the task when no feasible execution node is available.

### 5. Guard-Aware PPO Learning

The PPO learning mechanism distinguishes between the Actor's proposed action and the action actually executed after guard validation.

The learning process incorporates:
- Original policy probabilities.
- Executed scheduling decisions.
- Guard-based fallback information.
- Reward feedback.
- Policy and value optimization.

This mechanism preserves the learning signal associated with the original scheduling proposal.

### 6. Multi-Objective Reward Function

The reward formulation considers multiple scheduling objectives:

- Task execution delay.
- Energy consumption.
- Load imbalance.
- SLA satisfaction.
- Guard-based fallback penalties.

The combined reward guides the Actor–Critic agent toward efficient and constraint-aware scheduling decisions.

## System Architecture

The framework integrates the following functional modules:

- Task Generation and Management
- Edge–Cloud Environment
- State Observation Module
- PPO Actor–Critic Agent
- Hybrid Guard Validator
- Deterministic Fallback Scheduler
- Task Execution and Resource Management
- Reward Calculation and Policy Optimization
- Performance Evaluation Module

## Repository Structure

```text
AegisSchedRL/
│
├── aegis/
│   ├── __init__.py
│   ├── rl.py
│   ├── sim.py
│   ├── experiment.py
│   └── report.py
│
├── configs/
│   ├── quick.yaml
│   ├── pilot.yaml
│   └── full.yaml
│
├── docs/
│   └── methodology.md
│
├── tests/
│   └── test_core.py
│
├── notebooks/
│   └── Quick_Demo.ipynb
│
├── verification/
│   ├── runs.csv
│   ├── summary.csv
│   ├── statistics.csv
│   ├── config.json
│   ├── delay_ms.png
│   ├── sla.png
│   ├── test_log.txt
│   └── smoke_log.txt
│
├── requirements.txt
├── run.py
├── suite.py
├── generate_workloads.py
├── CITATION.cff
├── .gitignore
└── README.md
```

## Installation

### Requirements

- Python 3.10 or later
- PyTorch
- NumPy
- PyYAML
- Matplotlib
- Pandas
- SciPy
- Pytest

### Step 1: Clone the Repository

```bash
git clone https://github.com/Madhavi83/AegisSchedRL.git
cd AegisSchedRL
```

### Step 2: Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -m pytest -q
```

## Running the Framework

### 1. Quick Execution

```bash
python run.py --config configs/quick.yaml --scenarios heavy --out results/demo
```

To execute all configured scenarios:

```bash
python run.py --config configs/quick.yaml --out results/all_quick
```

### 2. Pilot Experiments

```bash
python run.py --config configs/pilot.yaml --methods aegis unguarded masked lagrangian --scenarios heavy bursty --out results/pilot
```

### 3. Full Experimental Evaluation

```bash
python run.py --config configs/full.yaml --out results/full
```

### 4. Custom Configuration

```bash
python run.py --config configs/quick.yaml --set horizon=60 --set seeds=3 --out results/custom
```

### 5. Workload Generation

```bash
python generate_workloads.py --config configs/quick.yaml --out data/demo
```

## Experimental Analysis

The framework provides several experimental evaluation modules.

### Ablation Study

```bash
python suite.py ablation --config configs/quick.yaml
```

Evaluates the contribution of individual framework components.

### Robustness Analysis

```bash
python suite.py robustness --config configs/quick.yaml
```

Examines scheduling performance under changing workload conditions.

### Sensitivity Analysis

```bash
python suite.py sensitivity --config configs/quick.yaml
```

Evaluates the influence of important configuration parameters.

### Scalability Analysis

```bash
python suite.py scalability --config configs/quick.yaml
```

Examines framework performance with increasing workload and system scale.

### Report Generation

```bash
python run.py --report-only --out results/demo
```

## Baseline Algorithms

AegisSchedRL supports comparison with eight baseline scheduling approaches:

| Algorithm | Description |
|---|---|
| Edge-First | Prioritizes edge execution |
| Cloud-First | Prioritizes cloud execution |
| Latency-Aware | Selects nodes based on communication and execution latency |
| Earliest Deadline First (EDF) | Prioritizes tasks according to deadlines |
| Priority-Aware | Considers task priority during scheduling |
| Unguarded PPO | PPO without feasibility guard enforcement |
| Lagrangian PPO | Uses constraint-based penalty optimization |
| Masked PPO | Applies action masking during policy learning |
| AegisSchedRL | Proposed guarded Actor–Critic PPO framework |

## Experimental Configuration

The full experimental configuration includes:

| Parameter | Configuration |
|---|---:|
| Edge Nodes | 10 |
| Cloud Nodes | 3 |
| Simulation Duration | 3600 seconds |
| Maximum Training Episodes | 200 |
| Evaluation Seeds | 30 |
| Target Rollout Transitions | 2048 |
| Actor–Critic Framework | PPO |
| Neural Network Framework | PyTorch |

The quick and pilot configurations provide shorter execution settings for initial verification and experimentation.

## Results and Output Files

The framework automatically produces experimental results and performance visualizations.

### Main Output Files

| File | Description |
|---|---|
| runs.csv | Individual experimental run metrics |
| summary.csv | Mean, standard deviation, and sample counts |
| statistics.csv | Statistical comparison results |
| delay_ms.png | Task delay visualization |
| sla.png | SLA performance visualization |

### Additional Outputs

Each experimental run includes:

- Task lifecycle logs.
- Resource utilization time series.
- Performance metrics.
- Training curves for reinforcement learning methods.
- Best validation checkpoints.
- Model and optimizer states.

The statistical analysis includes paired Wilcoxon tests, Holm adjustment, paired rank-biserial effect sizes, and confidence intervals for paired differences.

## Reproducibility

The implementation supports:

- Configurable random seeds.
- Configurable reward weights and normalization.
- Reusable completed experimental runs.
- Model checkpoint storage.
- Training and evaluation separation.
- Automated performance reporting.
- Ablation and comparative experiments.

The quick configuration is intended for functional verification. The full configuration supports extended experimental evaluation.

Completed runs can be reused when restarting experiments with the same configuration and output directory.

## Google Colab Support

The project includes a Jupyter Notebook demonstration.

To run it in Google Colab:

1. Upload the AegisSchedRL ZIP archive.
2. Extract the repository.
3. Set the working directory to the extracted project root.
4. Open `notebooks/Quick_Demo.ipynb`.
5. Execute the notebook cells.

The Python simulation backend does not require Java or Maven.

## Software Citation Metadata

```yaml
cff-version: 1.2.0
message: "Cite the associated AegisSchedRL manuscript and identify this reconstructed implementation separately."
title: "AegisSchedRL: Guarded Actor–Critic Edge–Cloud Scheduling (Python reconstruction)"
type: software
version: 0.1.0
```
