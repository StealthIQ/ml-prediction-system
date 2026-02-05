"""Enhanced crop recommendation module with top-3 ranking.

Provides functionality to rank crops by confidence score and enrich
recommendations with yield predictions and risk assessments.
"""

from typing import Any, Dict, List

import pandas as pd

from risk_model import calculate_risk_score, get_risk_level


def decode_crop_name(prediction: int, model: Any) -> str:
    """Decode numerical prediction to crop name using model's encoder.

    Args:
        prediction: Numerical crop prediction.
        model: Trained recommendation model with optional target encoder.

    Returns:
        Decoded crop name string.
    """
    if hasattr(model, "target_encoder_"):
        try:
            return str(model.target_encoder_.inverse_transform([int(prediction)])[0])
        except Exception:
            pass
    return str(prediction)


def get_top_crop_recommendations(
    input_features: List[float],
    model: Any,
    yield_model: Any,
    encoders: Dict[str, Any],
    top_n: int = 3,
) -> List[Dict[str, Any]]:
    """Get top-N crop recommendations with confidence, yield, and risk.

    Uses predict_proba() to get confidence scores for all classes, then
    ranks and selects the top N crops. For each top crop, queries the
    yield model to get expected yield and calculates risk score.

    Args:
        input_features: List of 7 features [N, P, K, temperature, humidity, ph, rainfall].
        model: Trained recommendation model.
        yield_model: Trained yield prediction model.
        encoders: Dictionary of label encoders.
        top_n: Number of top recommendations to return (default: 3).

    Returns:
        List of dictionaries containing:
        - rank: int (1-based ranking)
        - crop_name: str
        - confidence: float (0.0-1.0)
        - expected_yield: float (tonnes/hectare)
        - risk_score: float (0-100)
        - risk_category: str (Low/Medium/High)
    """
    # Get probability distribution across all classes
    probabilities = model.predict_proba([input_features])[0]

    # Get class labels
    if hasattr(model, "classes_"):
        classes = model.classes_
    else:
        # Fallback: assume 0 to n_classes-1
        classes = list(range(len(probabilities)))

    # Sort by probability (confidence) descending
    indexed_probs = list(enumerate(probabilities))
    indexed_probs.sort(key=lambda x: x[1], reverse=True)

    recommendations = []

    for rank, (class_idx, confidence) in enumerate(indexed_probs[:top_n], start=1):
        # Decode crop name
        crop_name = decode_crop_name(classes[class_idx], model)

        # Get expected yield (simplified - would need proper feature prep)
        expected_yield = _estimate_yield_for_crop(
            crop_name, input_features, yield_model, encoders
        )

        # Calculate risk score
        risk_data = {
            "Crop": crop_name,
            "precipitation_mm": input_features[6],  # rainfall
            "avg_temp": input_features[3],  # temperature
            "ph": input_features[5],  # ph
            "humidity": input_features[4],  # humidity
            "normal_rainfall": 1000.0,
        }
        risk_score = calculate_risk_score(risk_data)
        risk_category = get_risk_level(risk_score)

        recommendations.append(
            {
                "rank": rank,
                "crop_name": crop_name,
                "confidence": float(confidence),
                "expected_yield": expected_yield,
                "risk_score": risk_score,
                "risk_category": risk_category,
            }
        )

    return recommendations


def _estimate_yield_for_crop(
    crop: str,
    input_features: List[float],
    yield_model: Any,
    encoders: Dict[str, Any],
) -> float:
    """Estimate yield for a specific crop using the yield model.

    This is a simplified estimation. In production, would need proper
    feature engineering matching the training pipeline.

    Args:
        crop: Crop name.
        input_features: Input features [N, P, K, temperature, humidity, ph, rainfall].
        yield_model: Trained yield prediction model.
        encoders: Label encoders for categorical features.

    Returns:
        Estimated yield in tonnes/hectare.
    """
    if yield_model is None:
        # Default yield estimates by crop type
        default_yields = {
            "rice": 3.5,
            "wheat": 3.0,
            "maize": 4.0,
            "cotton": 2.5,
            "sugarcane": 70.0,
            "default": 3.0,
        }
        crop_lower = crop.lower()
        for key, value in default_yields.items():
            if key in crop_lower:
                return value
        return default_yields["default"]

    try:
        # Create a basic feature vector (simplified)
        # In production, this should match prepare_yield_features() in app.py
        n, p, k, temp, humidity, ph, rainfall = input_features

        # Build feature dict with defaults
        features = {
            "Temperature": temp,
            "Humidity": humidity,
            "Soil_Moisture": 50.0,
            "Area": 1000.0,
            "Season_Encoded": 0,
            "precipitation_mm": rainfall,
            "avg_temp": temp,
            "max_temp": temp + 5,
            "min_temp": temp - 5,
            "humidity": humidity,
            "wind_speed": 10.0,
            "normal_rainfall": 1000.0,
            "rainfall_deviation": rainfall - 1000.0,
            "temp_stress": abs(temp - 25.0),
            "N": n,
            "P": p,
            "K": k,
            "ph": ph,
            "District_Encoded": 0,
            "Crop_Encoded": 0,
        }

        # Encode crop if encoder available
        if encoders and "crop_le" in encoders:
            encoder = encoders["crop_le"]
            if crop in encoder.classes_:
                features["Crop_Encoded"] = int(encoder.transform([crop])[0])

        # Create DataFrame with expected column order
        feature_cols = [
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

        df = pd.DataFrame([features])
        X = df[feature_cols]

        prediction = yield_model.predict(X)[0]
        return float(prediction)

    except Exception:
        # Fallback to default
        return 3.0


def get_backup_crop_recommendations(
    input_features: List[float],
    model: Any,
    primary_crops: List[str],
    backup_n: int = 2,
) -> List[Dict[str, Any]]:
    """Get backup crop recommendations (next best alternatives).

    Args:
        input_features: Input features [N, P, K, temperature, humidity, ph, rainfall].
        model: Trained recommendation model.
        primary_crops: List of already recommended primary crops.
        backup_n: Number of backup recommendations to return.

    Returns:
        List of backup crop dictionaries with basic info.
    """
    # Get probabilities
    probabilities = model.predict_proba([input_features])[0]

    if hasattr(model, "classes_"):
        classes = model.classes_
    else:
        classes = list(range(len(probabilities)))

    # Sort and get next best after primary crops
    indexed_probs = list(enumerate(probabilities))
    indexed_probs.sort(key=lambda x: x[1], reverse=True)

    # Skip primary crops
    primary_set = set(primary_crops)
    backup_crops = []

    for class_idx, confidence in indexed_probs:
        crop_name = decode_crop_name(classes[class_idx], model)

        if crop_name not in primary_set:
            backup_crops.append(
                {
                    "crop": crop_name,
                    "confidence": float(confidence),
                    "note": f"Alternative option with {confidence:.1%} confidence",
                }
            )

            if len(backup_crops) >= backup_n:
                break

    return backup_crops
