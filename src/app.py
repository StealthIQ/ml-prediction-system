"""FastAPI application for Agri-Data ML API.

Provides REST endpoints for crop yield prediction, crop recommendation,
and agricultural risk assessment using trained machine learning models.
"""

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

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
from recommendations import (
    get_backup_crop_recommendations,
    get_top_crop_recommendations,
)
from returns_calculator import (
    calculate_expected_return,
    calculate_pmfby_premium,
    format_return_range,
)
from risk_model import calculate_risk_score, get_risk_level
from risk_detailed import calculate_detailed_risk
from government_schemes import get_schemes_for_crop
from actionable_insights import (
    generate_comprehensive_insights,
)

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


class CropRecommendationDetail(BaseModel):
    """Detailed crop recommendation with financial and risk data."""

    rank: int
    crop_name: str
    confidence: float
    expected_yield: float
    risk_score: float
    risk_category: str
    expected_return_per_acre: str
    expected_return_total: str
    msp_eligible: bool
    msp_price: Optional[float] = None
    pmfby_insurance: bool
    pmfby_premium: Optional[str] = None


class BackupCropRecommendation(BaseModel):
    """Backup crop recommendation for alternatives."""

    crop: str
    confidence: float
    note: str


class EnhancedRecommendationResponse(BaseModel):
    """Enhanced response with top-3 crops and backup options."""

    primary_crops: List[CropRecommendationDetail]
    backup_crops: List[BackupCropRecommendation]
    input_parameters: Dict[str, float]


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str
    service: str
    models_loaded: Dict[str, bool]


class RiskComponentDetail(BaseModel):
    score: float
    percentage: float
    level: str
    description: str
    weight: float
    contributing_factors: List[str]


class DetailedRiskResponse(BaseModel):
    total_risk_score: float
    overall_risk_level: str
    components: Dict[str, RiskComponentDetail]
    recommendations: List[str]
    crop: str


class SchemeEligibilityDetail(BaseModel):
    eligible: bool
    scheme_code: str
    scheme_name: str
    category: str
    max_benefit_amount: float
    benefit_unit: str
    eligibility_criteria: List[str]
    benefit_details: str
    application_deadline: Optional[str] = None


class GovernmentSchemesResponse(BaseModel):
    crop: str
    area_acres: float
    applicable_schemes: List[SchemeEligibilityDetail]
    total_potential_benefits: float
    priority_recommendations: List[str]


class ActionableInsightDetail(BaseModel):
    priority: str
    category: str
    title: str
    description: str
    action_items: List[str]
    expected_impact: str
    timeline: str


class ComprehensiveAssessmentResponse(BaseModel):
    crop: str
    risk_assessment: DetailedRiskResponse
    schemes: GovernmentSchemesResponse
    insights: List[ActionableInsightDetail]
    high_priority_actions: int
    total_recommendations: int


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


@app.post("/recommend-crop", response_model=EnhancedRecommendationResponse)
async def recommend_crop(data: RecommendationInput):
    """Recommend optimal crops based on soil and climate conditions.

    Returns top-3 primary crops with financial projections, risk assessments,
    and backup alternatives for informed decision-making.
    """
    if not model_state.rec_model:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation model not loaded",
        )

    try:
        # Prepare input features
        input_features = [
            data.N,
            data.P,
            data.K,
            data.temperature,
            data.humidity,
            data.ph,
            data.rainfall,
        ]

        # Get top-3 recommendations with yield and risk data
        top_crops = get_top_crop_recommendations(
            input_features=input_features,
            model=model_state.rec_model,
            yield_model=model_state.yield_model,
            encoders=model_state.encoders,
            top_n=3,
        )

        # Get backup crop recommendations
        primary_crop_names = [crop["crop_name"] for crop in top_crops]
        backup_crops = get_backup_crop_recommendations(
            input_features=input_features,
            model=model_state.rec_model,
            primary_crops=primary_crop_names,
            backup_n=2,
        )

        # Enrich primary crops with financial data
        enriched_crops = []
        for crop in top_crops:
            # Calculate expected return (assuming 1 acre for per-acre calculation)
            return_data = calculate_expected_return(
                crop=crop["crop_name"],
                expected_yield_tonnes_per_hectare=crop["expected_yield"],
                area_acres=1.0,
            )

            # Calculate PMFBY premium (assuming 1 acre)
            pmfby_data = calculate_pmfby_premium(
                crop=crop["crop_name"],
                season="Kharif",  # Default, could be parameterized
                area_acres=1.0,
            )

            enriched_crop = CropRecommendationDetail(
                rank=crop["rank"],
                crop_name=crop["crop_name"],
                confidence=crop["confidence"],
                expected_yield=crop["expected_yield"],
                risk_score=crop["risk_score"],
                risk_category=crop["risk_category"],
                expected_return_per_acre=format_return_range(
                    return_data["confidence_range"][0],
                    return_data["confidence_range"][1],
                ),
                expected_return_total=format_return_range(
                    return_data["expected_return_total"] * 0.8,
                    return_data["expected_return_total"] * 1.2,
                ),
                msp_eligible=return_data["msp_eligible"],
                msp_price=return_data.get("msp_price"),
                pmfby_insurance=pmfby_data["eligible"],
                pmfby_premium=f"₹{pmfby_data['premium_per_acre']:.0f}/acre",
            )
            enriched_crops.append(enriched_crop)

        # Format backup crops
        formatted_backup = [
            BackupCropRecommendation(
                crop=backup["crop"],
                confidence=backup["confidence"],
                note=backup["note"],
            )
            for backup in backup_crops
        ]

        return EnhancedRecommendationResponse(
            primary_crops=enriched_crops,
            backup_crops=formatted_backup,
            input_parameters={
                "N": data.N,
                "P": data.P,
                "K": data.K,
                "temperature": data.temperature,
                "humidity": data.humidity,
                "ph": data.ph,
                "rainfall": data.rainfall,
            },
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


@app.post("/risk-assess-detailed", response_model=DetailedRiskResponse)
async def assess_risk_detailed(
    crop: str,
    rainfall: float,
    normal_rainfall: float,
    temperature: float,
    soil_ph: float,
    humidity: float,
):
    """Assess detailed agricultural risk with component-wise breakdown."""
    try:
        risk_result = calculate_detailed_risk(
            crop=crop,
            rainfall=rainfall,
            normal_rainfall=normal_rainfall,
            temperature=temperature,
            soil_ph=soil_ph,
            humidity=humidity,
        )

        return DetailedRiskResponse(
            total_risk_score=risk_result["total_risk_score"],
            overall_risk_level=risk_result["overall_risk_level"],
            components=risk_result["components"],
            recommendations=risk_result["recommendations"],
            crop=crop,
        )
    except Exception as e:
        logger.exception("Detailed risk assessment error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )


@app.post("/government-schemes", response_model=GovernmentSchemesResponse)
async def get_government_schemes(
    crop: str,
    area_acres: float = 1.0,
    farmer_type: str = "small",
    state: Optional[str] = None,
):
    """Get applicable government schemes and benefits for a crop."""
    try:
        schemes_result = get_schemes_for_crop(
            crop=crop,
            area_acres=area_acres,
            farmer_type=farmer_type,
            state=state,
        )

        return GovernmentSchemesResponse(
            crop=schemes_result["crop"],
            area_acres=schemes_result["area_acres"],
            applicable_schemes=[
                SchemeEligibilityDetail(
                    eligible=scheme.eligible,
                    scheme_code=scheme.scheme_code,
                    scheme_name=scheme.scheme_name,
                    category=scheme.category,
                    max_benefit_amount=scheme.max_benefit_amount,
                    benefit_unit=scheme.benefit_unit,
                    eligibility_criteria=scheme.eligibility_criteria,
                    benefit_details=scheme.benefit_details,
                    application_deadline=scheme.application_deadline,
                )
                for scheme in schemes_result["applicable_schemes"]
            ],
            total_potential_benefits=schemes_result["total_potential_benefits"],
            priority_recommendations=schemes_result["priority_recommendations"],
        )
    except Exception as e:
        logger.exception("Government schemes error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )


@app.post("/comprehensive-assessment", response_model=ComprehensiveAssessmentResponse)
async def comprehensive_assessment(
    crop: str,
    N: float,
    P: float,
    K: float,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
    area_acres: float = 1.0,
):
    """Get comprehensive assessment including risk, schemes, and actionable insights."""
    try:
        normal_rainfall = DEFAULT_WEATHER_VALUES["normal_rainfall"]

        risk_result = calculate_detailed_risk(
            crop=crop,
            rainfall=rainfall,
            normal_rainfall=normal_rainfall,
            temperature=temperature,
            soil_ph=ph,
            humidity=humidity,
        )

        schemes_result = get_schemes_for_crop(
            crop=crop,
            area_acres=area_acres,
        )

        return_data = calculate_expected_return(
            crop=crop,
            expected_yield_tonnes_per_hectare=3.0,
            area_acres=area_acres,
        )

        insights_data = generate_comprehensive_insights(
            crop=crop,
            risk_data=risk_result,
            financial_data={
                "return_per_acre": return_data["expected_return_per_acre"],
                "area_acres": area_acres,
            },
            schemes_data=schemes_result,
        )

        risk_response = DetailedRiskResponse(
            total_risk_score=risk_result["total_risk_score"],
            overall_risk_level=risk_result["overall_risk_level"],
            components=risk_result["components"],
            recommendations=risk_result["recommendations"],
            crop=crop,
        )

        schemes_response = GovernmentSchemesResponse(
            crop=schemes_result["crop"],
            area_acres=schemes_result["area_acres"],
            applicable_schemes=[
                SchemeEligibilityDetail(
                    eligible=scheme.eligible,
                    scheme_code=scheme.scheme_code,
                    scheme_name=scheme.scheme_name,
                    category=scheme.category,
                    max_benefit_amount=scheme.max_benefit_amount,
                    benefit_unit=scheme.benefit_unit,
                    eligibility_criteria=scheme.eligibility_criteria,
                    benefit_details=scheme.benefit_details,
                    application_deadline=scheme.application_deadline,
                )
                for scheme in schemes_result["applicable_schemes"]
            ],
            total_potential_benefits=schemes_result["total_potential_benefits"],
            priority_recommendations=schemes_result["priority_recommendations"],
        )

        insights_response = [
            ActionableInsightDetail(
                priority=insight.priority.value,
                category=insight.category.value,
                title=insight.title,
                description=insight.description,
                action_items=insight.action_items,
                expected_impact=insight.expected_impact,
                timeline=insight.timeline,
            )
            for insight in insights_data["insights"]
        ]

        return ComprehensiveAssessmentResponse(
            crop=crop,
            risk_assessment=risk_response,
            schemes=schemes_response,
            insights=insights_response,
            high_priority_actions=insights_data["high_priority_count"],
            total_recommendations=insights_data["total_insights"],
        )
    except Exception as e:
        logger.exception("Comprehensive assessment error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )
