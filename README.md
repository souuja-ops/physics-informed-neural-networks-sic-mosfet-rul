# Physics-Informed Neural Network vs LSTM for SiC MOSFET Lifetime Prediction

## Project Overview

This project implements a Physics-Informed Neural Network (PINN) and compares it with a Long Short-Term Memory (LSTM) model for predicting SiC MOSFET degradation and Remaining Useful Life (RUL).

The system generates synthetic physics-based degradation data and integrates physical laws such as Arrhenius and Coffin-Manson models into the learning process.

The goal is to demonstrate how incorporating physical constraints into machine learning models improves prediction accuracy and stability compared to purely data-driven approaches.

---

## Key Features

- Synthetic time-series data generation for SiC MOSFET degradation
- Physics-based degradation modeling using Arrhenius and Coffin-Manson equations
- LSTM baseline model implementation
- Physics-Informed Neural Network (PINN) implementation
- Custom physics-based loss function enforcing constraints
- End-to-end training and evaluation pipeline
- Automated generation of 8 scientific plots

---

## Models Implemented

### LSTM Model (Baseline)

The LSTM model is a purely data-driven recurrent neural network that learns degradation patterns from sequential data without any physical constraints.

It is used as a baseline for comparison.

### Physics-Informed Neural Network (PINN)

The PINN model extends the LSTM architecture by incorporating physics-based constraints into the loss function.

The loss function is defined as:

Loss = Data Loss + λ × Physics Loss

Where:
- Data Loss is Mean Squared Error between predictions and ground truth
- Physics Loss penalizes violations of physical laws

The PINN enforces:
- Monotonic degradation behavior
- Non-negative outputs
- Smooth temporal evolution
- Physical consistency with degradation models

---

## Physics Models

### Arrhenius Model

The Arrhenius equation models temperature-dependent degradation behavior. It is used to simulate the effect of thermal stress on device lifetime.

It depends on:
- Temperature (Kelvin)
- Activation energy
- Boltzmann constant
- Exponential degradation rate

### Coffin-Manson Model

The Coffin-Manson model describes fatigue damage due to thermal cycling and mechanical stress.

It is used to simulate long-term material fatigue effects under cyclic loading conditions.

### Physical Constraints

The following constraints are enforced in the PINN model:

- Degradation must be monotonically increasing over time
- No negative degradation values
- No unrealistic sudden jumps in values
- Smooth and physically consistent temporal behavior

---

## Output Visualizations

The system automatically generates the following 8 figures:

1. Training convergence curves comparing LSTM and PINN
2. Synthetic degradation trajectories over time
3. Comparison of LSTM vs PINN predictions under physics constraints
4. True vs predicted degradation values
5. Scatter plot of predicted vs actual values with reference line
6. Generalization performance across different operating conditions
7. Stress condition comparison of degradation behavior
8. Sensitivity analysis of model performance with respect to hyperparameters

All plots are saved in the `plots` directory.

---

## Tech Stack

- Python 3.12
- PyTorch
- NumPy
- Pandas
- Matplotlib
- SciPy
- Scikit-learn

---

## Project Structure

The repository layout (top-level) is shown below:

```
sic_pinn_project/
├── data/                      # synthetic and raw data files
│   ├── degradation_timeseries.csv
│   └── device_metadata.csv
├── models/                    # saved model checkpoints and artifacts
│   ├── lstm_best.pt
│   ├── pinn_best.pt
│   └── scaler.pkl
├── plots/                     # generated figures
├── utils/                     # utility modules
├── main.py                    # entry point to run the full pipeline
├── data_generator.py          # synthetic data creation
├── physics_models.py          # Arrhenius / Coffin-Manson implementations
├── preprocessing.py           # data preprocessing and sequence creation
├── lstm_model.py              # LSTM model definition
├── pinn_model.py              # PINN model definition
├── train.py                   # training orchestration
├── evaluation.py              # evaluation and metrics
├── plots.py                   # plotting utilities used to save figures
└── requirements.txt           # python dependencies
```

---

## Installation Instructions

### 1. Clone the repository

```bash
git clone https://github.com/souuja-ops/physics-informed-neural-networks-sic-mosfet-rul.git
cd YOUR_REPOSITORY_NAME
```

---

### 2. Create a virtual environment

It is recommended to isolate dependencies using a virtual environment.

```bash
python3 -m venv venv
```

Activate the environment:

On Linux or macOS:

```bash
source venv/bin/activate
```

On Windows:

```powershell
venv\Scripts\activate
```

---

### 3. Upgrade pip

```bash
pip install --upgrade pip setuptools wheel
```

---

### 4. Install dependencies

Install all required packages using:

```bash
pip install -r requirements.txt
```

---

## Running the Project

To execute the full pipeline, run:

```bash
python main.py
```

---

## Execution Flow

When executed, the system performs the following steps:

1. Synthetic dataset generation
2. Physics-based modeling
3. Data preprocessing and sequence creation
4. Training of LSTM model
5. Training of PINN model
6. Model evaluation
7. Generation of all visualizations

---

## Evaluation Metrics

The following metrics are used to evaluate model performance:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R²)
- Mean Absolute Percentage Error (MAPE)

---

## Requirements File

The project dependencies are listed in requirements.txt and can be installed using:

```bash
pip install -r requirements.txt
```

Typical dependencies include:

- torch
- numpy
- pandas
- matplotlib
- scipy
- scikit-learn

---

## Notes

- The project is designed for CPU execution and does not require a GPU.
- All results are generated automatically when running main.py.
- The pipeline is fully reproducible.
- The project is intended for research and educational purposes.

---

## Project Objective

The objective of this project is to demonstrate how physics-informed machine learning improves predictive performance in degradation modeling systems.

It highlights:
- Integration of physical laws into neural networks
- Improved stability and generalization of PINNs
- Comparison between physics-based and data-driven learning
- End-to-end scientific machine learning workflow

---

## License

This project is intended for academic and research use.

