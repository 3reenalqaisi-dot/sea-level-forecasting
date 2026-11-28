# Sea Level ResMLP Forecasting

A deep learning project for forecasting sea level from historical observations. Each model uses **28 days of data** sampled at 30-minute intervals to predict the **next 7 days**. The training pipeline produces five independently trained Keras models and saves the scalers and metadata used for inference.

The repository retains its original ResMLP name. The saved model metadata identifies the current architecture as `conv_bigru_attention`.

## Forecasting task

| Setting | Value |
|---|---|
| Dataset | NP |
| Sampling interval | 30 minutes |
| Input per forecast | 1,344 time steps × 10 features |
| Forecast horizon | 336 time steps |
| Ensemble size | 5 models |
| Trainable parameters per model | 383,524 |

## Getting started

Run the commands below from the repository root. Place the raw dataset at `data/raw/NP_Data_30min.csv` and review the settings in `configs/` before processing the data.

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Clean the data, generate features, and prepare forecasting windows
python process.py

# Train the models
python train.py

# Evaluate forecasts
python evaluate.py

# Generate predictions
python predict.py
```

## Data preparation

The pipeline validates the raw observations, handles missing or invalid rows, and generates 10 input features. It scales the inputs and target, then builds sliding windows that pair each historical sequence with the following seven days of target values.

| Dataset stage | Reported value |
|---|---:|
| Raw observations | 35,136 |
| Observations after cleaning | 35,136 |
| Training windows | 20,075 |
| Validation windows | 6,691 |
| Test windows | 6,691 |
| **Total windows** | **33,457** |

The processed observations are stored in `data/processed/np_clean.csv`, and the feature matrix is stored in `data/processed/np_features.csv`.

## Model architecture

The network uses one-dimensional convolutions to extract local patterns across time. Residual convolutional blocks feed a bidirectional GRU that processes the historical window. A dense forecasting head maps the resulting representation to the 336-step forecast.

| Hyperparameter | Value |
|---|---:|
| Convolutional filters | 64 |
| Kernel size | 5 |
| Residual convolutional blocks | 3 |
| GRU units | 96 |
| Dense units | 256 |
| Dropout rate | 0.25 |
| Learning rate | 0.0003 |

Training uses mean squared error (MSE) loss and L2 regularization. Each ensemble member uses a different random seed and is saved separately under `artifacts/models/`, with filenames from `tide_correction_bagging_001.keras` through `tide_correction_bagging_005.keras`.

## Training results

The table shows the **final epoch** recorded in each model's training history. Member `005` had the lowest final validation mean absolute error (MAE), **0.561326**. The histories do not specify physical units for these metrics.

| Model | Epochs | Training loss | Training MAE | Validation loss | Validation MAE |
|---|---:|---:|---:|---:|---:|
| `001` | 14 | 0.707919 | 0.603271 | 0.592169 | 0.583228 |
| `002` | 16 | 0.678150 | 0.590900 | 0.554031 | 0.565807 |
| `003` | 19 | 0.694065 | 0.597163 | 0.638531 | 0.610599 |
| `004` | 22 | 0.682402 | 0.595406 | 0.574859 | 0.579068 |
| `005` | 15 | 0.644052 | 0.577183 | 0.551111 | **0.561326** |

The evaluation code includes four baselines: persistence, training-set mean, tide only, and tide plus the last observed residual. Held-out test scores for the combined ensemble and the baselines are unavailable, so the improvement over these reference forecasts remains unmeasured.

## Repository structure

```text
SeaLevel_ResMLP_Project/
├── artifacts/
│   ├── metadata/
│   ├── models/
│   └── scalers/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── inference/
│   └── models/
├── process.py
├── train.py
├── evaluate.py
├── predict.py
└── requirements.txt
```

## Technology stack

Python, TensorFlow/Keras, NumPy, pandas, scikit-learn, Joblib, and YAML.

## Future work

- Report held-out MAE and RMSE in the original sea-level units for the ensemble and all four baselines.
- Plot error by forecast day to show how performance changes from day one to day seven.
- Evaluate whether disagreement between ensemble members provides a reliable estimate of forecast uncertainty.
