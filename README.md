# Agri-Data ML API

Agricultural prediction and risk assessment system for Indian agriculture. uses machine learning to provide data-driven insights for crop management, yield forecasting, and financial risk mitigation.

## Features

- **Crop Yield Prediction**: Forecasts expected yield in tonnes per hectare based on district-level historical data, seasonal weather patterns, and soil conditions.
- **Crop Recommendation**: Suggests the most suitable crops for specific soil (N, P, K, pH) and climate parameters using an XGBoost classifier.
- **Agricultural Risk Assessment**: Calculates a multi-component risk score (0-100) factoring in rainfall deviations, temperature stress, soil suitability, and market volatility.
- **High Performance**: Optimized using NumPy vectorized operations for ultra-fast risk assessment at scale.
- **Production Ready**: Built with FastAPI, Pydantic v2, and structured logging.

## Tech Stack

- **Language**: Python 3.13+
- **Package Management**: `uv`
- **API Framework**: FastAPI
- **Machine Learning**: XGBoost, Scikit-learn
- **Data Science**: Pandas, NumPy
- **Serialization**: Joblib

## Project Structure

```text
.
 src/
    app.py              # FastAPI application & REST endpoints
    config.py           # Centralized configuration & constants
    train.py            # Model training pipeline
    risk_model.py       # Vectorized risk assessment logic
    preprocessing.py    # Data cleaning & feature engineering
    data_loader.py      # Dataset acquisition & weather API integration
    models.py           # Random Forest model definitions (Baseline)
    models_advanced.py  # XGBoost model definitions (Advanced)
    logging_config.py   # Structured logging setup
 data/                   # Dataset CSVs and geocoding caches
 models/                 # Serialized .pkl models and encoders
 main.py                 # Application entry point
```

## Installation

This project uses `uv` for fast, reliable dependency management.

1. Install `uv` if you haven't already:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository and install dependencies:
   ```bash
   uv sync
   ```

## Usage

### Training Models

To train the models using the default baseline (Random Forest):

```bash
uv run python src/train.py
```

To train using advanced XGBoost models:

```bash
uv run python src/train.py --model-type xgboost
```

### Running the API

Start the FastAPI server:

```bash
uv run python main.py
```

The API will be available at `http://localhost:8000`. You can access the interactive Swagger documentation at `http://localhost:8000/docs`.

## API Endpoints

### 1. Predict Yield

**POST** `/predict-yield`
Predicts expected crop yield based on location, season, and climate.

**Payload**:

```json
{
  "state_name": "Maharashtra",
  "district_name": "AHMEDNAGAR",
  "crop_year": 2024,
  "season": "Kharif",
  "crop": "Maize",
  "area": 1000.0,
  "temperature": 25.0,
  "humidity": 60.0,
  "soil_moisture": 50.0,
  "rainfall": 100.0
}
```

### 2. Recommend Crop

**POST** `/recommend-crop`
Suggests the best crop to plant based on soil nutrients and climate.

**Payload**:

```json
{
  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 20.8,
  "humidity": 82.0,
  "ph": 6.5,
  "rainfall": 202.9
}
```

### 3. Risk Assessment

**POST** `/risk-assess`
Calculates agricultural risk for a specific scenario.

**Payload**:

```json
{
  "rainfall": 1000.0,
  "temperature": 25.0,
  "soil_ph": 6.5,
  "pest_incidence": "Low",
  "market_volatility": "Low"
}
```

## Configuration

All system configurations, including validation constraints and model paths, are managed in `src/config.py`.

- `ValidationConstraints`: Defines physical limits for inputs (e.g., pH 0-14, Temperature -50 to 60C).
- `RiskConfig`: Manages weights for the risk scoring algorithm.
- `ModelConfig`: Specifies paths for serialized artifacts.

## Data Sources

The system integrates data from several verified sources:

- **Crop Data**: ICRISAT District-Level Database & Directorate of Economics & Statistics.
- **Weather**: Open-Meteo Historical API & India Meteorological Department (IMD).
- **Soil**: NBSS&LUP & Soil Health Card portal data.
- **Economics**: Minimum Support Price (MSP) & PMFBY insurance data.
