"""Model training pipeline for Agri-Data ML API.

Orchestrates end-to-end model training including data loading, preprocessing,
feature engineering, model training, and artifact persistence.
"""

import argparse
import sys
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from config import DEFAULT_TRAIN_SIZE, MODELS_DIR, model_config
from data_loader import load_all_district_weather, load_crop_datasets
from logging_config import get_logger, setup_logging
from models import get_recommendation_model, get_yield_model
from models_advanced import get_xgboost_rec_model, get_xgboost_yield_model
from preprocessing import feature_engineering_pipeline
from risk_model import batch_calculate_risk

logger = get_logger(__name__)


def train_recommendation_model(
    df_rec: pd.DataFrame, model_type: str = "baseline"
) -> Optional[Any]:
    """Train crop recommendation classifier.

    Args:
        df_rec: Recommendation dataset with N, P, K, temperature, humidity,
            ph, rainfall, label columns.
        model_type: 'baseline' for Random Forest or 'xgboost' for XGBoost.

    Returns:
        Trained model with attached target encoder, or None if training fails.
    """
    logger.info(f"Training recommendation model ({model_type})")

    if df_rec is None or df_rec.empty:
        logger.error("Recommendation dataset is empty")
        return None

    required_cols = [
        "N",
        "P",
        "K",
        "temperature",
        "humidity",
        "ph",
        "rainfall",
        "label",
    ]
    missing = [c for c in required_cols if c not in df_rec.columns]
    if missing:
        logger.error(f"Missing columns: {missing}")
        return None

    X = df_rec[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
    y = df_rec["label"]

    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=1 - DEFAULT_TRAIN_SIZE,
        random_state=model_config.random_state,
    )

    if model_type == "xgboost":
        model = get_xgboost_rec_model()
    else:
        model = get_recommendation_model()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    logger.info(f"Recommendation accuracy: {acc:.4f}")
    logger.info(
        "\n" + classification_report(y_test, y_pred, target_names=le_target.classes_)
    )

    model.target_encoder_ = le_target
    return model


def prepare_yield_features(
    df_processed: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """Prepare train/test split for yield prediction.

    Uses time-based split if Crop_Year available, otherwise random split.

    Args:
        df_processed: Preprocessed DataFrame with all features.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_columns).
    """
    drop_cols = [
        "District_Name",
        "Crop_Year",
        "Season",
        "Crop",
        "Production",
        "Yield",
        "date",
        "Risk_Score",
        "State_Name",
    ]

    feature_cols = [
        c
        for c in df_processed.columns
        if c not in drop_cols and pd.api.types.is_numeric_dtype(df_processed[c])
    ]

    if "Crop_Year" in df_processed.columns:
        df_sorted = df_processed.sort_values("Crop_Year")
        train_size = int(DEFAULT_TRAIN_SIZE * len(df_sorted))
        train_df = df_sorted.iloc[:train_size]
        test_df = df_sorted.iloc[train_size:]
        logger.info("Using time-based train/test split")
    else:
        train_df, test_df = train_test_split(
            df_processed,
            test_size=1 - DEFAULT_TRAIN_SIZE,
            random_state=model_config.random_state,
        )
        logger.info("Using random train/test split")

    X_train = train_df[feature_cols]
    y_train = train_df["Yield"]
    X_test = test_df[feature_cols]
    y_test = test_df["Yield"]

    return X_train, X_test, y_train, y_test, feature_cols


def save_artifacts(
    yield_model: Any, rec_model: Optional[Any], encoders: Dict[str, LabelEncoder]
) -> None:
    """Save trained models and encoders to disk.

    Args:
        yield_model: Trained yield prediction model.
        rec_model: Trained recommendation model (may be None).
        encoders: Dictionary of fitted label encoders.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(yield_model, model_config.yield_model_path)
    logger.info(f"Saved yield model to {model_config.yield_model_path}")

    if rec_model:
        joblib.dump(rec_model, model_config.recommendation_model_path)
        logger.info(
            f"Saved recommendation model to {model_config.recommendation_model_path}"
        )

    joblib.dump(encoders, model_config.encoders_path)
    logger.info(f"Saved encoders to {model_config.encoders_path}")


def main() -> int:
    """Execute training pipeline.

    Returns:
        Exit code (0 for success, 1 for failure).
    """
    parser = argparse.ArgumentParser(description="Agri-Data ML Training Pipeline")
    parser.add_argument(
        "--model-type",
        type=str,
        default="baseline",
        choices=["baseline", "xgboost"],
        help="Model type: 'baseline' (Random Forest) or 'xgboost'",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )
    args = parser.parse_args()

    setup_logging(level="DEBUG" if args.verbose else "INFO")

    logger.info(f"=== Agri-Data Training Pipeline ({args.model_type}) ===")

    # Load data
    logger.info("[1/7] Loading datasets...")
    df_yield, df_rec = load_crop_datasets()

    if df_yield is None:
        logger.error("Failed to load yield dataset")
        return 1

    # Calculate yield
    if "Yield" not in df_yield.columns:
        logger.info("Calculating Yield from Production/Area")
        df_yield["Yield"] = df_yield["Production"] / df_yield["Area"]
        df_yield.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_yield.dropna(subset=["Yield"], inplace=True)

    # Load weather
    logger.info("[2/7] Loading weather data...")
    top_districts = df_yield["District_Name"].value_counts().head(20).index.tolist()
    weather_df = load_all_district_weather(top_districts)

    available_districts = weather_df["District_Name"].unique()
    logger.info(f"Weather available for {len(available_districts)} districts")

    initial_shape = df_yield.shape
    df_yield = df_yield[df_yield["District_Name"].isin(available_districts)]
    logger.info(f"Filtered: {initial_shape} -> {df_yield.shape}")

    if df_yield.empty:
        logger.error("No data remaining after filtering")
        return 1

    # Feature engineering
    logger.info("[3/7] Feature engineering...")
    df_processed, encoders = feature_engineering_pipeline(df_yield, weather_df)

    # Calculate risk
    logger.info("[4/7] Calculating risk scores...")
    df_processed["Risk_Score"] = batch_calculate_risk(df_processed)

    risk_nans = df_processed["Risk_Score"].isna().sum()
    if risk_nans > 0:
        logger.warning(f"{risk_nans} NaN risk scores, filling with median")
        df_processed["Risk_Score"].fillna(
            df_processed["Risk_Score"].median(), inplace=True
        )

    logger.info(f"Risk score stats:\n{df_processed['Risk_Score'].describe()}")

    # Prepare features
    logger.info("[5/7] Preparing features...")
    X_train, X_test, y_train, y_test, feature_cols = prepare_yield_features(
        df_processed
    )
    logger.info(f"Features: {len(feature_cols)}, Training samples: {len(X_train)}")

    # Train yield model
    logger.info(f"[6/7] Training yield model ({args.model_type})...")
    if args.model_type == "xgboost":
        yield_model = get_xgboost_yield_model()
    else:
        yield_model = get_yield_model()

    yield_model.fit(X_train, y_train)

    y_pred = yield_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    logger.info(f"Yield R²: {r2:.4f}, MAE: {mae:.4f}")

    # Train recommendation model
    logger.info(f"[7/7] Training recommendation model ({args.model_type})...")
    rec_model = train_recommendation_model(df_rec, args.model_type)

    # Save artifacts
    logger.info("Saving artifacts...")
    save_artifacts(yield_model, rec_model, encoders)

    logger.info("Training complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
