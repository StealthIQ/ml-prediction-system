"""Detailed risk assessment module with component-wise breakdown.

Provides granular risk analysis for agricultural crops, breaking down total risk
into specific components: rainfall, temperature, soil, pest, and market factors.
"""

from typing import Any, Dict, List, TypedDict, Union

import numpy as np

from config import CROP_SOIL_SUITABILITY, CROP_TEMPERATURE_OPTIMA, risk_config


class RiskComponent(TypedDict):
    score: float
    percentage: float
    level: str
    description: str
    weight: float
    contributing_factors: List[str]


class DetailedRiskResult(TypedDict):
    total_risk_score: float
    overall_risk_level: str
    components: Dict[str, RiskComponent]
    recommendations: List[str]
    metadata: Dict[str, Union[str, float]]


def _get_temperature_risk_detailed(
    avg_temp: float, crop: str
) -> tuple[float, str, List[str]]:
    optima = CROP_TEMPERATURE_OPTIMA.get(crop, CROP_TEMPERATURE_OPTIMA["default"])
    factors = []

    if avg_temp < optima["min"]:
        risk = (optima["min"] - avg_temp) / optima["min"]
        deviation = optima["min"] - avg_temp
        description = (
            f"Temperature {avg_temp}°C is {deviation:.1f}°C below optimal range "
            f"({optima['min']}-{optima['max']}°C) for {crop}. Risk of cold stress."
        )
        factors.append(f"Cold stress: {deviation:.1f}°C below optimal")
    elif avg_temp > optima["max"]:
        risk = (avg_temp - optima["max"]) / optima["max"]
        deviation = avg_temp - optima["max"]
        description = (
            f"Temperature {avg_temp}°C is {deviation:.1f}°C above optimal range "
            f"({optima['min']}-{optima['max']}°C) for {crop}. Risk of heat stress."
        )
        factors.append(f"Heat stress: {deviation:.1f}°C above optimal")
    else:
        risk = 0.0
        description = (
            f"Temperature {avg_temp}°C is within optimal range "
            f"({optima['min']}-{optima['max']}°C) for {crop}."
        )
        factors.append("Optimal temperature range")

    return float(np.clip(risk, 0.0, 1.0)), description, factors


def _get_soil_risk_detailed(soil_ph: float, crop: str) -> tuple[float, str, List[str]]:
    soil_req = CROP_SOIL_SUITABILITY.get(crop, CROP_SOIL_SUITABILITY["default"])
    factors = []

    if soil_req["ph_min"] <= soil_ph <= soil_req["ph_max"]:
        risk = 0.0
        description = (
            f"Soil pH {soil_ph} is within optimal range "
            f"({soil_req['ph_min']}-{soil_req['ph_max']}) for {crop}."
        )
        factors.append("Optimal pH range")
    elif soil_ph < soil_req["ph_min"]:
        risk = min((soil_req["ph_min"] - soil_ph) * 0.3, 1.0)
        description = (
            f"Soil pH {soil_ph} is below optimal range "
            f"({soil_req['ph_min']}-{soil_req['ph_max']}) for {crop}. "
            f"Acidic soil may limit nutrient availability."
        )
        factors.append(
            f"Acidic soil: {soil_req['ph_min'] - soil_ph:.1f} pH units below optimal"
        )
    else:
        risk = min((soil_ph - soil_req["ph_max"]) * 0.3, 1.0)
        description = (
            f"Soil pH {soil_ph} is above optimal range "
            f"({soil_req['ph_min']}-{soil_req['ph_max']}) for {crop}. "
            f"Alkaline soil may limit nutrient availability."
        )
        factors.append(
            f"Alkaline soil: {soil_ph - soil_req['ph_max']:.1f} pH units above optimal"
        )

    return risk, description, factors


def _get_rainfall_risk_detailed(
    actual_rain: float, normal_rain: float
) -> tuple[float, str, List[str]]:
    if normal_rain <= 0:
        normal_rain = 1.0

    deviation_pct = ((actual_rain - normal_rain) / normal_rain) * 100
    rainfall_dev_abs = abs(actual_rain - normal_rain)
    risk = min(rainfall_dev_abs / normal_rain, 1.0)
    factors = []

    if deviation_pct < -20:
        description = (
            f"Severe rainfall deficit: {abs(deviation_pct):.1f}% below normal "
            f"({actual_rain:.0f}mm vs {normal_rain:.0f}mm). High risk of drought stress."
        )
        factors.append(f"Drought risk: {abs(deviation_pct):.1f}% rainfall deficit")
    elif deviation_pct < -10:
        description = (
            f"Moderate rainfall deficit: {abs(deviation_pct):.1f}% below normal "
            f"({actual_rain:.0f}mm vs {normal_rain:.0f}mm). Monitor for water stress."
        )
        factors.append(f"Below normal rainfall: {abs(deviation_pct):.1f}% deficit")
    elif deviation_pct > 30:
        description = (
            f"Excessive rainfall: {deviation_pct:.1f}% above normal "
            f"({actual_rain:.0f}mm vs {normal_rain:.0f}mm). Risk of flooding and disease."
        )
        factors.append(f"Excess rainfall: {deviation_pct:.1f}% above normal")
    elif deviation_pct > 10:
        description = (
            f"Above normal rainfall: {deviation_pct:.1f}% above normal "
            f"({actual_rain:.0f}mm vs {normal_rain:.0f}mm). Monitor drainage."
        )
        factors.append(f"Above normal rainfall: {deviation_pct:.1f}% above normal")
    else:
        description = (
            f"Normal rainfall pattern: {actual_rain:.0f}mm close to historical average "
            f"({normal_rain:.0f}mm)."
        )
        factors.append("Normal rainfall pattern")

    return risk, description, factors


def _get_pest_risk_detailed(humidity: float) -> tuple[float, str, List[str]]:
    factors = []

    if humidity > 85:
        risk = 0.8
        description = (
            f"Very high humidity ({humidity}%) creates favorable conditions for "
            f"fungal diseases and pest proliferation."
        )
        factors.append("High humidity promotes fungal diseases")
        factors.append("Increased pest breeding conditions")
    elif humidity > 75:
        risk = 0.5
        description = (
            f"Elevated humidity ({humidity}%) may increase pest and disease pressure. "
            f"Regular monitoring recommended."
        )
        factors.append("Moderate humidity increase")
        factors.append("Monitor for pest outbreaks")
    elif humidity > 65:
        risk = 0.3
        description = (
            f"Moderate humidity ({humidity}%) - some pest risk present. "
            f"Preventive measures advised."
        )
        factors.append("Moderate pest risk")
    else:
        risk = 0.15
        description = f"Low humidity ({humidity}%) - minimal pest and disease pressure."
        factors.append("Low pest pressure")

    return risk, description, factors


def _get_market_risk_detailed(crop: str) -> tuple[float, str, List[str]]:
    high_volatility = ["Cotton", "Soybean", "Maize", "Potato", "Onion"]
    medium_volatility = ["Rice", "Wheat", "Groundnut", "Sugarcane"]
    low_volatility = ["Paddy", "Wheat", "Rice"]

    factors = []

    if crop in high_volatility:
        risk = 0.35
        description = (
            f"{crop} has high price volatility due to market fluctuations. "
            f"Consider price hedging or contract farming."
        )
        factors.append("High price volatility")
        factors.append("Market-driven pricing")
    elif crop in low_volatility and crop in ["Paddy", "Wheat"]:
        risk = 0.08
        description = (
            f"{crop} has stable pricing due to strong MSP support. "
            f"Price risk is minimal."
        )
        factors.append("MSP price support available")
        factors.append("Stable government procurement")
    elif crop in medium_volatility:
        risk = 0.2
        description = (
            f"{crop} has moderate price volatility. MSP provides floor price support."
        )
        factors.append("Moderate volatility")
        factors.append("MSP floor price available")
    else:
        risk = 0.25
        description = (
            f"{crop} market risk based on general agricultural commodity trends."
        )
        factors.append("Standard market risk")

    return risk, description, factors


def _get_component_level(score: float) -> str:
    if score >= 0.6:
        return "High"
    elif score >= 0.3:
        return "Medium"
    else:
        return "Low"


def _generate_risk_recommendations(components: Dict[str, RiskComponent]) -> List[str]:
    recommendations = []

    rainfall = components["rainfall"]
    if rainfall["score"] > 0.5:
        recommendations.append(
            "Install drip irrigation or sprinkler system to mitigate rainfall variability"
        )
        recommendations.append("Consider water-efficient crop varieties")
    elif rainfall["score"] > 0.3:
        recommendations.append(
            "Improve drainage infrastructure for excess rainfall periods"
        )

    temp = components["temperature"]
    if temp["score"] > 0.4:
        recommendations.append(
            "Use heat-tolerant crop varieties or adjust sowing dates to avoid temperature stress"
        )

    soil = components["soil"]
    if soil["score"] > 0.3:
        recommendations.append("Apply soil amendments to optimize pH levels")
        recommendations.append(
            "Conduct comprehensive soil testing for nutrient management"
        )

    pest = components["pest"]
    if pest["score"] > 0.5:
        recommendations.append("Implement integrated pest management (IPM) practices")
        recommendations.append(
            "Schedule regular crop scouting for early pest detection"
        )

    market = components["market"]
    if market["score"] > 0.25:
        recommendations.append("Consider crop insurance (PMFBY) to mitigate price risk")
        recommendations.append(
            "Explore contract farming or forward contracts for price security"
        )

    if not recommendations:
        recommendations.append(
            "Overall risk is low. Maintain current best practices and regular monitoring."
        )

    return recommendations


def calculate_detailed_risk(
    crop: str,
    rainfall: float,
    normal_rainfall: float,
    temperature: float,
    soil_ph: float,
    humidity: float,
) -> DetailedRiskResult:
    rainfall_score, rainfall_desc, rainfall_factors = _get_rainfall_risk_detailed(
        rainfall, normal_rainfall
    )
    temp_score, temp_desc, temp_factors = _get_temperature_risk_detailed(
        temperature, crop
    )
    soil_score, soil_desc, soil_factors = _get_soil_risk_detailed(soil_ph, crop)
    pest_score, pest_desc, pest_factors = _get_pest_risk_detailed(humidity)
    market_score, market_desc, market_factors = _get_market_risk_detailed(crop)

    components = {
        "rainfall": RiskComponent(
            score=rainfall_score,
            percentage=rainfall_score * 100,
            level=_get_component_level(rainfall_score),
            description=rainfall_desc,
            weight=risk_config.rainfall_weight,
            contributing_factors=rainfall_factors,
        ),
        "temperature": RiskComponent(
            score=temp_score,
            percentage=temp_score * 100,
            level=_get_component_level(temp_score),
            description=temp_desc,
            weight=risk_config.temperature_weight,
            contributing_factors=temp_factors,
        ),
        "soil": RiskComponent(
            score=soil_score,
            percentage=soil_score * 100,
            level=_get_component_level(soil_score),
            description=soil_desc,
            weight=risk_config.soil_weight,
            contributing_factors=soil_factors,
        ),
        "pest": RiskComponent(
            score=pest_score,
            percentage=pest_score * 100,
            level=_get_component_level(pest_score),
            description=pest_desc,
            weight=risk_config.pest_weight,
            contributing_factors=pest_factors,
        ),
        "market": RiskComponent(
            score=market_score,
            percentage=market_score * 100,
            level=_get_component_level(market_score),
            description=market_desc,
            weight=risk_config.market_weight,
            contributing_factors=market_factors,
        ),
    }

    weighted_sum = (
        risk_config.rainfall_weight * rainfall_score
        + risk_config.temperature_weight * temp_score
        + risk_config.soil_weight * soil_score
        + risk_config.pest_weight * pest_score
        + risk_config.market_weight * market_score
    )
    total_score = weighted_sum * 100

    if total_score > risk_config.high_risk_threshold:
        overall_level = "High"
    elif total_score > risk_config.low_risk_threshold:
        overall_level = "Medium"
    else:
        overall_level = "Low"

    recommendations = _generate_risk_recommendations(components)

    return DetailedRiskResult(
        total_risk_score=total_score,
        overall_risk_level=overall_level,
        components=components,
        recommendations=recommendations,
        metadata={
            "crop": crop,
            "assessment_date": "2024-25",
            "weights_version": "v1.0",
        },
    )


def get_component_weights() -> Dict[str, float]:
    return {
        "rainfall": risk_config.rainfall_weight,
        "temperature": risk_config.temperature_weight,
        "soil": risk_config.soil_weight,
        "pest": risk_config.pest_weight,
        "market": risk_config.market_weight,
    }


def compare_risk_profiles(
    risk1: DetailedRiskResult, risk2: DetailedRiskResult
) -> Dict[str, Any]:
    comparison = {
        "total_risk_difference": risk1["total_risk_score"] - risk2["total_risk_score"],
        "lower_risk_crop": None,
        "component_comparisons": {},
        "key_differences": [],
    }

    if risk1["total_risk_score"] < risk2["total_risk_score"]:
        comparison["lower_risk_crop"] = risk1["metadata"]["crop"]
    else:
        comparison["lower_risk_crop"] = risk2["metadata"]["crop"]

    for component in ["rainfall", "temperature", "soil", "pest", "market"]:
        score1 = risk1["components"][component]["score"]
        score2 = risk2["components"][component]["score"]
        diff = score1 - score2

        comparison["component_comparisons"][component] = {
            "crop1_score": score1,
            "crop2_score": score2,
            "difference": diff,
            "advantage": (
                risk1["metadata"]["crop"]
                if score1 < score2
                else risk2["metadata"]["crop"]
            ),
        }

        if abs(diff) > 0.2:
            comparison["key_differences"].append(
                f"{component.capitalize()}: "
                f"{abs(diff) * 100:.1f}% difference favors {comparison['lower_risk_crop']}"
            )

    return comparison
