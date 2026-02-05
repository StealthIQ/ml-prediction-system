"""Configuration module for Agri-Data ML API.

This module centralizes all configuration settings, constants, and environment
variables used throughout the application.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Final

# Base paths
BASE_DIR: Final[Path] = Path(__file__).parent.parent
SRC_DIR: Final[Path] = BASE_DIR / "src"
DATA_DIR: Final[Path] = BASE_DIR / "data"
MODELS_DIR: Final[Path] = BASE_DIR / "models"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class APIConfig:
    """FastAPI application configuration.

    Attributes:
        title: API title displayed in documentation.
        description: API description for documentation.
        version: API version string.
        host: Host address to bind the server.
        port: Port number to listen on.
    """

    title: str = "Agri-Data ML API"
    description: str = "API for Crop Yield Prediction and Recommendation"
    version: str = "1.0.0"
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass(frozen=True)
class ModelConfig:
    """Machine learning model configuration.

    Attributes:
        yield_model_path: Path to the serialized yield prediction model.
        recommendation_model_path: Path to the serialized recommendation model.
        encoders_path: Path to the serialized label encoders.
        random_state: Random seed for reproducibility.
    """

    yield_model_path: Path = MODELS_DIR / "yield_model.pkl"
    recommendation_model_path: Path = MODELS_DIR / "recommendation_model.pkl"
    encoders_path: Path = MODELS_DIR / "encoders.pkl"
    random_state: int = 42


@dataclass(frozen=True)
class RandomForestConfig:
    """Random Forest model hyperparameters.

    Attributes:
        yield_n_estimators: Number of trees for yield model.
        yield_max_depth: Maximum depth for yield model trees.
        yield_min_samples_split: Minimum samples to split a node.
        yield_min_samples_leaf: Minimum samples in leaf node.
        rec_n_estimators: Number of trees for recommendation model.
        rec_max_depth: Maximum depth for recommendation model trees.
    """

    yield_n_estimators: int = 200
    yield_max_depth: int = 15
    yield_min_samples_split: int = 10
    yield_min_samples_leaf: int = 4
    rec_n_estimators: int = 150
    rec_max_depth: int = 12


@dataclass(frozen=True)
class XGBoostConfig:
    """XGBoost model hyperparameters.

    Attributes:
        yield_n_estimators: Number of boosting rounds for yield model.
        yield_learning_rate: Learning rate (eta) for yield model.
        yield_max_depth: Maximum tree depth for yield model.
        rec_n_estimators: Number of boosting rounds for recommendation model.
        rec_learning_rate: Learning rate for recommendation model.
        rec_max_depth: Maximum tree depth for recommendation model.
    """

    yield_n_estimators: int = 1000
    yield_learning_rate: float = 0.05
    yield_max_depth: int = 7
    rec_n_estimators: int = 500
    rec_learning_rate: float = 0.05
    rec_max_depth: int = 6


@dataclass(frozen=True)
class DataConfig:
    """Data loading and processing configuration.

    Attributes:
        crop_yield_url: URL for crop yield dataset.
        crop_recommendation_url: URL for crop recommendation dataset.
        weather_start_date: Start date for historical weather data.
        weather_end_date: End date for historical weather data.
        geocode_timeout: Timeout in seconds for geocoding requests.
        api_rate_limit_delay: Delay between API calls in seconds.
    """

    crop_yield_url: str = (
        "https://raw.githubusercontent.com/AbhishekKandoi/"
        "Crop-Yield-Prediction-based-on-Indian-Agriculture/"
        "refs/heads/main/Crop%20Prediction%20dataset.csv"
    )
    crop_recommendation_url: str = (
        "https://raw.githubusercontent.com/AbhishekKandoi/"
        "Crop-Yield-Prediction-based-on-Indian-Agriculture/"
        "refs/heads/main/Crop%20Recommendation%20dataset.csv"
    )
    open_meteo_url: str = "https://archive-api.open-meteo.com/v1/archive"
    weather_start_date: str = "2014-01-01"
    weather_end_date: str = "2023-12-31"
    geocode_timeout: int = 10
    api_rate_limit_delay: float = 1.5
    download_chunk_size: int = 8192


@dataclass(frozen=True)
class RiskConfig:
    """Risk assessment configuration.

    Attributes:
        rainfall_weight: Weight for rainfall risk component.
        temperature_weight: Weight for temperature risk component.
        soil_weight: Weight for soil mismatch risk component.
        pest_weight: Weight for pest probability component.
        market_weight: Weight for market volatility component.
        low_risk_threshold: Score threshold for low risk classification.
        high_risk_threshold: Score threshold for high risk classification.
    """

    rainfall_weight: float = 0.30
    temperature_weight: float = 0.25
    soil_weight: float = 0.20
    pest_weight: float = 0.15
    market_weight: float = 0.10
    low_risk_threshold: float = 40.0
    high_risk_threshold: float = 70.0


# Crop-specific constants
CROP_TEMPERATURE_OPTIMA: Final[Dict[str, Dict[str, float]]] = {
    "Rice": {"min": 20.0, "max": 35.0},
    "Wheat": {"min": 10.0, "max": 25.0},
    "Maize": {"min": 18.0, "max": 27.0},
    "Cotton": {"min": 21.0, "max": 30.0},
    "default": {"min": 15.0, "max": 35.0},
}

CROP_SOIL_SUITABILITY: Final[Dict[str, Dict[str, float]]] = {
    "Rice": {"ph_min": 5.0, "ph_max": 8.0},
    "Wheat": {"ph_min": 6.0, "ph_max": 7.5},
    "default": {"ph_min": 5.5, "ph_max": 7.5},
}

# Training configuration
TRAIN_TEST_SPLIT_RATIO: Final[float] = 0.2
DEFAULT_TRAIN_SIZE: Final[float] = 0.8

# Feature engineering defaults
DEFAULT_SOIL_VALUES: Final[Dict[str, float]] = {
    "N": 50.0,
    "P": 50.0,
    "K": 25.0,
    "ph": 6.5,
}

# Weather feature defaults
DEFAULT_WEATHER_VALUES: Final[Dict[str, float]] = {
    "wind_speed": 10.0,
    "normal_rainfall": 1000.0,
    "temperature_baseline": 25.0,
    "rainfall_baseline": 100.0,
    "humidity_baseline": 60.0,
}


# API response messages
class Messages:
    """Standard API response messages."""

    MODEL_LOAD_ERROR: Final[str] = "Error loading models"
    MODEL_NOT_FOUND: Final[str] = "Model file not found"
    YIELD_MODEL_NOT_LOADED: Final[str] = "Yield Model or Encoders not loaded"
    REC_MODEL_NOT_LOADED: Final[str] = "Recommendation Model not loaded"
    PREDICTION_ERROR: Final[str] = "Error during prediction"
    INVALID_INPUT: Final[str] = "Invalid input data"


# Validation constraints
class ValidationConstraints:
    """Input validation constraints."""

    MIN_CROP_YEAR: Final[int] = 1900
    MAX_CROP_YEAR: Final[int] = 2100
    MIN_AREA: Final[float] = 0.0
    MAX_AREA: Final[float] = 1e6
    MIN_TEMPERATURE: Final[float] = -50.0
    MAX_TEMPERATURE: Final[float] = 60.0
    MIN_HUMIDITY: Final[float] = 0.0
    MAX_HUMIDITY: Final[float] = 100.0
    MIN_PH: Final[float] = 0.0
    MAX_PH: Final[float] = 14.0
    MIN_NPK: Final[float] = 0.0
    MAX_NPK: Final[float] = 1000.0


# Instantiate configuration objects
api_config = APIConfig()
model_config = ModelConfig()
rf_config = RandomForestConfig()
xgb_config = XGBoostConfig()
data_config = DataConfig()
risk_config = RiskConfig()
