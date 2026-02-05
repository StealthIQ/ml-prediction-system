"""FastAPI application for Agri-Data ML API.

Provides REST endpoints for crop yield prediction, crop recommendation,
and agricultural risk assessment using trained machine learning models.
"""

from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from config import (
    DEFAULT_SOIL_VALUES,
    DEFAULT_WEATHER_VALUES,
    ValidationConstraints,
    api_config,
    model_config,
)
from logging_config import get_logger, setup_logging
from risk_model import calculate_risk_score, get_risk_level

setup_logging()
logger = get_logger(__name__)


class ModelState:
    """Manages loaded ML models and encoders."""

    def __init__(self) -> None:
        self.yield_model: Optional[Any] = None
        self.rec_model: Optional[Any] = None
        self.encoders: Optional[Dict[str, Any]] = None

    def load(self) -> None:
        """Load all models and encoders from disk."""
        try:
            if model_config.yield_model_path.exists():
                self.yield_model = joblib.load(model_config.yield_model_path)
                logger.info("Yield model loaded")
            else:
                logger.warning(
                    f"Yield model not found at {model_config.yield_model_path}"
                )

            if model_config.recommendation_model_path.exists():
                self.rec_model = joblib.load(model_config.recommendation_model_path)
                logger.info("Recommendation model loaded")
            else:
                logger.warning(
                    f"Recommendation model not found at "
                    f"{model_config.recommendation_model_path}"
                )

            if model_config.encoders_path.exists():
                self.encoders = joblib.load(model_config.encoders_path)
                logger.info("Encoders loaded")
            else:
                logger.warning(f"Encoders not found at {model_config.encoders_path}")

        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise


model_state = ModelState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown events."""
    logger.info("Starting up Agri-Data ML API...")
    model_state.load()
    yield
    logger.info("Shutting down Agri-Data ML API...")


app = FastAPI(
    title=api_config.title,
    description=api_config.description,
    version=api_config.version,
    lifespan=lifespan,
)


class YieldInput(BaseModel):
    """Input schema for crop yield prediction."""

    state_name: str = Field(..., min_length=1, max_length=100, alias="State_Name")
    district_name: str = Field(..., min_length=1, max_length=100, alias="District_Name")
    crop_year: int = Field(
        ...,
        ge=ValidationConstraints.MIN_CROP_YEAR,
        le=ValidationConstraints.MAX_CROP_YEAR,
        alias="Crop_Year",
    )
    season: str = Field(..., min_length=1, max_length=50, alias="Season")
    crop: str = Field(..., min_length=1, max_length=100, alias="Crop")
    area: float = Field(
        ...,
        ge=ValidationConstraints.MIN_AREA,
        le=ValidationConstraints.MAX_AREA,
        alias="Area",
    )
    temperature: float = Field(
        DEFAULT_WEATHER_VALUES["temperature_baseline"],
        ge=ValidationConstraints.MIN_TEMPERATURE,
        le=ValidationConstraints.MAX_TEMPERATURE,
        alias="Temperature",
    )
    humidity: float = Field(
        DEFAULT_WEATHER_VALUES["humidity_baseline"],
        ge=ValidationConstraints.MIN_HUMIDITY,
        le=ValidationConstraints.MAX_HUMIDITY,
        alias="Humidity",
    )
    soil_moisture: float = Field(50.0, ge=0.0, le=100.0, alias="Soil_Moisture")
    rainfall: float = Field(
        DEFAULT_WEATHER_VALUES["rainfall_baseline"], ge=0.0, alias="Rainfall"
    )

    class Config:
        populate_by_name = True


class RecommendationInput(BaseModel):
    """Input schema for crop recommendation."""

    N: float = Field(
        ..., ge=ValidationConstraints.MIN_NPK, le=ValidationConstraints.MAX_NPK
    )
    P: float = Field(
        ..., ge=ValidationConstraints.MIN_NPK, le=ValidationConstraints.MAX_NPK
    )
    K: float = Field(
        ..., ge=ValidationConstraints.MIN_NPK, le=ValidationConstraints.MAX_NPK
    )
    temperature: float = Field(
        ...,
        ge=ValidationConstraints.MIN_TEMPERATURE,
        le=ValidationConstraints.MAX_TEMPERATURE,
    )
    humidity: float = Field(
        ...,
        ge=ValidationConstraints.MIN_HUMIDITY,
        le=ValidationConstraints.MAX_HUMIDITY,
    )
    ph: float = Field(
        ..., ge=ValidationConstraints.MIN_PH, le=ValidationConstraints.MAX_PH
    )
    rainfall: float = Field(..., ge=0.0)


class RiskInput(BaseModel):
    """Input schema for risk assessment."""

    rainfall: float = Field(..., ge=0.0)
    temperature: float = Field(
        ...,
        ge=ValidationConstraints.MIN_TEMPERATURE,
        le=ValidationConstraints.MAX_TEMPERATURE,
    )
    soil_ph: float = Field(
        ..., ge=ValidationConstraints.MIN_PH, le=ValidationConstraints.MAX_PH
    )
    pest_incidence: Optional[str] = Field("Low")
    market_volatility: Optional[str] = Field("Low")


class YieldResponse(BaseModel):
    """Response schema for yield prediction."""

    predicted_yield: float
    unit: str = "tonnes/hectare"


class RecommendationResponse(BaseModel):
    """Response schema for crop recommendation."""

    recommended_crop: str
    confidence: float


class RiskResponse(BaseModel):
    """Response schema for risk assessment."""

    risk_score: float
    risk_level: str


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str
    service: str
    models_loaded: Dict[str, bool]


def encode_categorical(value: str, encoder_name: str, default: int = 0) -> int:
    """Encode categorical value using label encoder."""
    if not model_state.encoders or encoder_name not in model_state.encoders:
        return default

    encoder = model_state.encoders[encoder_name]
    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    return default


def prepare_yield_features(data: YieldInput) -> pd.DataFrame:
    """Prepare feature vector for yield prediction."""
    input_data = data.model_dump(by_alias=True)
    df = pd.DataFrame([input_data])

    # Encode categoricals
    df["District_Encoded"] = encode_categorical(
        input_data["District_Name"], "district_le"
    )
    df["Crop_Encoded"] = encode_categorical(input_data["Crop"], "crop_le")
    df["Season_Encoded"] = encode_categorical(input_data["Season"], "season_le")

    # Weather features
    df["precipitation_mm"] = data.rainfall
    df["avg_temp"] = data.temperature
    df["humidity"] = data.humidity
    df["temp_stress"] = abs(
        data.temperature - DEFAULT_WEATHER_VALUES["temperature_baseline"]
    )
    df["rainfall_deviation"] = abs(
        data.rainfall - DEFAULT_WEATHER_VALUES["rainfall_baseline"]
    )

    # Soil features (defaults)
    for col, val in DEFAULT_SOIL_VALUES.items():
        df[col] = val

    df["soil_moisture"] = data.soil_moisture
    df["Soil_Moisture"] = data.soil_moisture

    # Derived weather
    df["max_temp"] = data.temperature + 5
    df["min_temp"] = data.temperature - 5
    df["wind_speed"] = DEFAULT_WEATHER_VALUES["wind_speed"]
    df["normal_rainfall"] = DEFAULT_WEATHER_VALUES["normal_rainfall"]
    df["rainfall_deviation"] = data.rainfall - df["normal_rainfall"]

    # Ensure lowercase humidity exists
    if "humidity" not in df.columns:
        df["humidity"] = df["humidity"]

    return df


def get_yield_feature_columns() -> list:
    """Get expected feature column order for yield model."""
    return [
        "Temperature",
        "Humidity",
        "Soil_Moisture",
        "Area",
        "Season_Encoded",
        "precipitation_mm",
        "avg_temp",
        "max_temp",
        "min_temp",
        "humidity",
        "wind_speed",
        "normal_rainfall",
        "rainfall_deviation",
        "temp_stress",
        "N",
        "P",
        "K",
        "ph",
        "District_Encoded",
        "Crop_Encoded",
    ]


@app.get("/", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        service="Agri-Data ML API",
        models_loaded={
            "yield_model": model_state.yield_model is not None,
            "rec_model": model_state.rec_model is not None,
            "encoders": model_state.encoders is not None,
        },
    )


@app.post("/predict-yield", response_model=YieldResponse)
async def predict_yield(data: YieldInput):
    """Predict crop yield based on input features."""
    if not model_state.yield_model or not model_state.encoders:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Models not loaded"
        )

    try:
        df = prepare_yield_features(data)
        feature_cols = get_yield_feature_columns()
        X = df[feature_cols]

        prediction = model_state.yield_model.predict(X)[0]

        return YieldResponse(predicted_yield=float(prediction), unit="tonnes/hectare")
    except Exception as e:
        logger.exception("Prediction error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )


@app.post("/recommend-crop", response_model=RecommendationResponse)
async def recommend_crop(data: RecommendationInput):
    """Recommend optimal crop based on soil and climate conditions."""
    if not model_state.rec_model:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation model not loaded",
        )

    try:
        input_data = [
            [
                data.N,
                data.P,
                data.K,
                data.temperature,
                data.humidity,
                data.ph,
                data.rainfall,
            ]
        ]

        prediction = model_state.rec_model.predict(input_data)[0]

        # Decode if XGBoost with target encoder
        if hasattr(model_state.rec_model, "target_encoder_"):
            try:
                prediction = model_state.rec_model.target_encoder_.inverse_transform(
                    [int(prediction)]
                )[0]
            except Exception as e:
                logger.warning(f"Could not decode prediction: {e}")

        probs = model_state.rec_model.predict_proba(input_data)[0]
        confidence = float(max(probs))

        return RecommendationResponse(
            recommended_crop=str(prediction), confidence=confidence
        )
    except Exception as e:
        logger.exception("Recommendation error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )


@app.post("/risk-assess", response_model=RiskResponse)
async def assess_risk(data: RiskInput):
    """Assess agricultural risk based on environmental factors."""
    try:
        risk_data = {
            "Crop": "Rice",
            "precipitation_mm": data.rainfall,
            "avg_temp": data.temperature,
            "ph": data.soil_ph,
            "humidity": 60.0,
            "normal_rainfall": DEFAULT_WEATHER_VALUES["normal_rainfall"],
        }

        risk_score = calculate_risk_score(risk_data)
        risk_level = get_risk_level(risk_score)

        return RiskResponse(risk_score=risk_score, risk_level=risk_level)
    except Exception as e:
        logger.exception("Risk assessment error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )
