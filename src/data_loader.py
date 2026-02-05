"""Data loading and weather data acquisition module for Agri-Data ML API.

Handles downloading crop datasets, geocoding districts, fetching historical
weather data from Open-Meteo API, and managing local data caches.
"""

import time
from pathlib import Path
from typing import List, Optional, Set, Tuple

import pandas as pd
import requests
from geopy.exc import GeocoderServiceError, GeocoderTimedOut
from geopy.geocoders import Nominatim

from config import DATA_DIR, data_config
from logging_config import get_logger

logger = get_logger(__name__)


def download_file(url: str, filename: str) -> Optional[Path]:
    """Download a file from URL to the data directory with streaming.

    Uses streaming download with chunked reading to handle large files
    efficiently without loading entire file into memory.

    Args:
        url: Source URL for the file.
        filename: Target filename in data directory.

    Returns:
        Path to downloaded file or None if download failed.

    Example:
        >>> path = download_file("https://example.com/data.csv", "data.csv")
        >>> if path:
        ...     print(f"Downloaded to {path}")
    """
    filepath = DATA_DIR / filename

    if filepath.exists():
        logger.info(f"File already exists: {filepath}")
        return filepath

    logger.info(f"Downloading {filename} from {url}...")

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()

        with open(filepath, "wb") as f:
            for chunk in response.iter_content(
                chunk_size=data_config.download_chunk_size
            ):
                if chunk:
                    f.write(chunk)

        logger.info(f"Successfully downloaded to {filepath}")
        return filepath

    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to download {filename}: {e}")
        return None


def load_crop_datasets() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load crop yield and recommendation datasets.

    Downloads datasets if not present locally, then loads into DataFrames.

    Returns:
        Tuple of (yield DataFrame, recommendation DataFrame).
        Either may be None if loading fails.
    """
    yield_path = download_file(data_config.crop_yield_url, "crop_yield.csv")
    rec_path = download_file(
        data_config.crop_recommendation_url, "crop_recommendation.csv"
    )

    df_yield = pd.read_csv(yield_path) if yield_path else None
    df_rec = pd.read_csv(rec_path) if rec_path else None

    if df_yield is not None:
        logger.info(f"Loaded yield dataset: {len(df_yield)} rows")
    if df_rec is not None:
        logger.info(f"Loaded recommendation dataset: {len(df_rec)} rows")

    return df_yield, df_rec


def get_district_coordinates(
    district_name: str, cache_file: str = "district_coords.csv"
) -> Tuple[Optional[float], Optional[float]]:
    """Get coordinates for a district using cache or Nominatim geocoding.

    Maintains a local CSV cache to avoid repeated geocoding API calls.
    Rate-limits requests to respect Nominatim's usage policy.

    Args:
        district_name: Name of the district to geocode.
        cache_file: Filename for coordinate cache in data directory.

    Returns:
        Tuple of (latitude, longitude) or (None, None) if not found.
    """
    cache_path = DATA_DIR / cache_file

    if cache_path.exists():
        cache_df = pd.read_csv(cache_path)
        cached = cache_df[cache_df["District"].str.lower() == district_name.lower()]
        if not cached.empty:
            lat = cached.iloc[0]["Latitude"]
            lon = cached.iloc[0]["Longitude"]
            logger.debug(f"Cache hit for {district_name}: ({lat}, {lon})")
            return float(lat), float(lon)
    else:
        cache_df = pd.DataFrame(columns=["District", "Latitude", "Longitude"])

    logger.info(f"Geocoding {district_name}...")
    geolocator = Nominatim(user_agent="AgriData_Hackathon/1.0")

    try:
        location = geolocator.geocode(
            f"{district_name}, India", timeout=data_config.geocode_timeout
        )

        if location:
            lat, lon = location.latitude, location.longitude

            new_row = pd.DataFrame(
                {"District": [district_name], "Latitude": [lat], "Longitude": [lon]}
            )
            cache_df = pd.concat([cache_df, new_row], ignore_index=True)
            cache_df.to_csv(cache_path, index=False)

            time.sleep(1.1)
            logger.info(f"Geocoded {district_name}: ({lat:.4f}, {lon:.4f})")
            return lat, lon
        else:
            logger.warning(f"Could not geocode {district_name}")
            return None, None

    except (GeocoderTimedOut, GeocoderServiceError) as e:
        logger.error(f"Geocoding error for {district_name}: {e}")
        return None, None


def fetch_weather_data(
    latitude: float,
    longitude: float,
    start_date: str = "2014-01-01",
    end_date: str = "2023-12-31",
) -> pd.DataFrame:
    """Fetch historical weather data from Open-Meteo API.

    Retrieves daily weather aggregates including temperature, precipitation,
    humidity, and wind speed for the specified coordinates and date range.

    Args:
        latitude: Location latitude.
        longitude: Location longitude.
        start_date: Start date in YYYY-MM-DD format.
        end_date: End date in YYYY-MM-DD format.

    Returns:
        DataFrame with daily weather data or empty DataFrame on failure.
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": [
            "temperature_2m_mean",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "relative_humidity_2m_mean",
            "wind_speed_10m_max",
        ],
        "timezone": "Asia/Kolkata",
    }

    try:
        response = requests.get(data_config.open_meteo_url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        if "daily" not in data:
            logger.warning(f"No daily data available for ({latitude}, {longitude})")
            return pd.DataFrame()

        daily = data["daily"]
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(daily["time"]),
                "avg_temp": daily["temperature_2m_mean"],
                "max_temp": daily["temperature_2m_max"],
                "min_temp": daily["temperature_2m_min"],
                "precipitation_mm": daily["precipitation_sum"],
                "humidity": daily["relative_humidity_2m_mean"],
                "wind_speed": daily["wind_speed_10m_max"],
            }
        )

        logger.debug(f"Fetched {len(df)} days of weather data")
        return df

    except requests.exceptions.RequestException as e:
        logger.error(f"Weather API error for ({latitude}, {longitude}): {e}")
        return pd.DataFrame()


def get_season(month: int) -> str:
    """Determine farming season based on month number.

    Args:
        month: Month number (1-12).

    Returns:
        Season name: 'Kharif', 'Rabi', or 'Summer'.
    """
    if month in [6, 7, 8, 9, 10]:
        return "Kharif"
    elif month in [11, 12, 1, 2, 3]:
        return "Rabi"
    else:
        return "Summer"


def aggregate_weather_seasonal(df: pd.DataFrame, district_name: str) -> pd.DataFrame:
    """Aggregate daily weather into seasonal summaries.

    Groups daily data by year and season, calculating:
    - Sum of precipitation
    - Mean of temperature, humidity, wind speed

    Args:
        df: Daily weather DataFrame.
        district_name: Name of district for the data.

    Returns:
        Seasonally aggregated DataFrame.
    """
    if df.empty:
        return df

    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["season"] = df["month"].apply(get_season)

    seasonal = (
        df.groupby(["year", "season"])
        .agg(
            {
                "precipitation_mm": "sum",
                "avg_temp": "mean",
                "max_temp": "mean",
                "min_temp": "mean",
                "humidity": "mean",
                "wind_speed": "mean",
            }
        )
        .reset_index()
    )

    seasonal["District_Name"] = district_name
    return seasonal


def load_all_district_weather(districts: Optional[List[str]] = None) -> pd.DataFrame:
    """Load weather data for specified districts with caching.

    Checks local cache first, then fetches missing data from Open-Meteo API.
    Updates cache with newly fetched data.

    Args:
        districts: List of district names to fetch weather for.
                  If None or empty, returns cached data only.

    Returns:
        DataFrame with weather data for requested districts.
    """
    cache_path = DATA_DIR / "weather_aggregated.csv"

    cached_df = pd.DataFrame()
    if cache_path.exists():
        cached_df = pd.read_csv(cache_path)
        logger.info(f"Loaded {len(cached_df)} rows from weather cache")

    if not districts:
        logger.debug("No districts specified, returning cached data only")
        return cached_df

    cached_districts: Set[str] = set()
    if not cached_df.empty:
        cached_districts = set(cached_df["District_Name"].unique())

    missing_districts = [d for d in districts if d not in cached_districts]

    if not missing_districts:
        logger.info("All requested districts found in cache")
        return cached_df[cached_df["District_Name"].isin(districts)]

    logger.info(f"Fetching weather for {len(missing_districts)} new districts")

    new_weather: List[pd.DataFrame] = []

    for district in missing_districts:
        lat, lon = get_district_coordinates(district)

        if lat is None or lon is None:
            logger.warning(f"Skipping {district} - no coordinates available")
            continue

        logger.info(f"Fetching weather for {district} ({lat:.2f}, {lon:.2f})")
        time.sleep(data_config.api_rate_limit_delay)

        daily_df = fetch_weather_data(
            lat, lon, data_config.weather_start_date, data_config.weather_end_date
        )

        if not daily_df.empty:
            seasonal_df = aggregate_weather_seasonal(daily_df, district)
            new_weather.append(seasonal_df)

    if new_weather:
        new_weather_df = pd.concat(new_weather, ignore_index=True)
        final_df = pd.concat([cached_df, new_weather_df], ignore_index=True)
        final_df.to_csv(cache_path, index=False)
        logger.info(f"Updated cache with {len(new_weather_df)} new rows")
        return final_df[final_df["District_Name"].isin(districts)]

    return (
        cached_df[cached_df["District_Name"].isin(districts)]
        if not cached_df.empty
        else pd.DataFrame()
    )
