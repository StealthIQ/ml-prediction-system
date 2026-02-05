"""Data preprocessing and feature engineering pipeline for Agri-Data ML API.

Provides data cleaning, temporal feature generation, climate feature merging,
and soil data processing for agricultural machine learning models.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import DEFAULT_SOIL_VALUES
from logging_config import get_logger

logger = get_logger(__name__)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean DataFrame by handling missing values and inconsistencies.

    Fills missing numerical values with median (season-specific if Season column
    exists), and missing categorical values with mode.

    Args:
        df: Input DataFrame with potential missing values.

    Returns:
        Cleaned DataFrame with no missing values.

    Example:
        >>> df = pd.DataFrame({
        ...     'N': [10, np.nan, 30],
        ...     'Season': ['Kharif', 'Kharif', 'Rabi']
        ... })
        >>> clean_df = clean_data(df)
    """
    if df is None or df.empty:
        logger.warning("Empty DataFrame passed to clean_data")
        return df

    df_clean = df.copy()

    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_clean[col].isnull().any():
            if "Season" in df_clean.columns:
                df_clean[col] = df_clean[col].fillna(
                    df_clean.groupby("Season")[col].transform("median")
                )
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    categorical_cols = df_clean.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        if df_clean[col].isnull().any():
            mode_val = df_clean[col].mode()
            if len(mode_val) > 0:
                df_clean[col] = df_clean[col].fillna(mode_val[0])

    logger.info(
        f"Cleaned DataFrame: {len(df_clean)} rows, {len(df_clean.columns)} columns"
    )
    return df_clean


def add_temporal_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, LabelEncoder]:
    """Add temporal features including season encoding and cyclical month features.

    Args:
        df: Input DataFrame with 'Season' column.

    Returns:
        Tuple of (DataFrame with added features, fitted LabelEncoder for Season).

    Example:
        >>> df = pd.DataFrame({'Season': ['Kharif', 'Rabi', 'Summer']})
        >>> df, le = add_temporal_features(df)
    """
    df_temp = df.copy()

    if "Season" not in df_temp.columns:
        logger.warning("'Season' column not found, skipping temporal features")
        return df_temp, LabelEncoder()

    le = LabelEncoder()
    df_temp["Season_Encoded"] = le.fit_transform(df_temp["Season"])

    if "month" in df_temp.columns:
        df_temp["Month_Sin"] = np.sin(2 * np.pi * df_temp["month"] / 12)
        df_temp["Month_Cos"] = np.cos(2 * np.pi * df_temp["month"] / 12)

    logger.info(f"Added temporal features: {len(le.classes_)} seasons encoded")
    return df_temp, le


def add_climate_features(df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    """Merge weather data and calculate climate deviation features.

    Performs left join on District_Name, Crop_Year, and Season columns.
    Calculates rainfall deviation and normal rainfall for each district-season.

    Args:
        df: Crop yield DataFrame.
        weather_df: Weather data DataFrame with seasonal aggregations.

    Returns:
        Merged DataFrame with climate features.
    """
    df_climate = df.copy()

    if weather_df is None or weather_df.empty:
        logger.warning("No weather data provided, using defaults")
        for col in [
            "precipitation_mm",
            "avg_temp",
            "temp_stress",
            "rainfall_deviation",
        ]:
            df_climate[col] = 0.0
        return df_climate

    weather_renamed = weather_df.rename(
        columns={"year": "Crop_Year", "season": "Season"}
    )

    for col in ["District_Name", "Season"]:
        if col in df_climate.columns:
            df_climate[col] = df_climate[col].str.strip()
        if col in weather_renamed.columns:
            weather_renamed[col] = weather_renamed[col].str.strip()

    merged = pd.merge(
        df_climate,
        weather_renamed,
        on=["District_Name", "Crop_Year", "Season"],
        how="left",
    )

    normal_rain_lookup = weather_renamed.groupby(["District_Name", "Season"])[
        "precipitation_mm"
    ].mean()

    def get_normal_rain(row: pd.Series) -> float:
        key = (row["District_Name"], row["Season"])
        return normal_rain_lookup.get(key, 1000.0)

    merged["normal_rainfall"] = merged.apply(get_normal_rain, axis=1)
    merged["rainfall_deviation"] = (
        merged["precipitation_mm"] - merged["normal_rainfall"]
    ).abs()

    for col in ["avg_temp", "precipitation_mm", "max_temp", "min_temp", "humidity"]:
        if col in merged.columns:
            merged[col] = merged[col].fillna(merged[col].mean())

    merged["temp_stress"] = 0.0

    logger.info(f"Added climate features: {len(merged)} rows after merge")
    return merged


def process_soil_data(df: pd.DataFrame) -> pd.DataFrame:
    """Process soil features, adding defaults for missing columns.

    Standard crop yield datasets often lack soil data (N, P, K, pH).
    This function adds sensible defaults when these columns are missing.
    In production, this data should come from Soil Health Card API.

    Args:
        df: Input DataFrame that may or may not contain soil columns.

    Returns:
        DataFrame with guaranteed soil columns (N, P, K, ph).
    """
    df_soil = df.copy()

    for col, default_val in DEFAULT_SOIL_VALUES.items():
        if col not in df_soil.columns:
            df_soil[col] = default_val
            logger.debug(f"Added default soil column '{col}'={default_val}")

    return df_soil


def feature_engineering_pipeline(
    yield_df: pd.DataFrame, weather_df: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """Execute complete feature engineering pipeline.

    Orchestrates the full preprocessing workflow:
    1. Data cleaning
    2. Temporal feature generation
    3. Climate feature merging
    4. Soil data processing
    5. Categorical encoding (District, Crop)

    Args:
        yield_df: Raw crop yield DataFrame.
        weather_df: Weather data DataFrame.

    Returns:
        Tuple of (processed DataFrame, dictionary of fitted encoders).

    Example:
        >>> processed_df, encoders = feature_engineering_pipeline(yield_df, weather_df)
        >>> print(encoders.keys())
        dict_keys(['season_le', 'district_le', 'crop_le'])
    """
    logger.info("Starting feature engineering pipeline")

    df = clean_data(yield_df)
    df, season_le = add_temporal_features(df)
    df = add_climate_features(df, weather_df)
    df = process_soil_data(df)

    le_district = LabelEncoder()
    df["District_Encoded"] = le_district.fit_transform(df["District_Name"])

    le_crop = LabelEncoder()
    df["Crop_Encoded"] = le_crop.fit_transform(df["Crop"])

    encoders = {"season_le": season_le, "district_le": le_district, "crop_le": le_crop}

    logger.info(
        f"Pipeline complete: {len(df)} rows, "
        f"{len(df.columns)} features, "
        f"{len(le_district.classes_)} districts, "
        f"{len(le_crop.classes_)} crops"
    )

    return df, encoders
