# Architecture Documentation - Agri-Data ML API

This document provides a detailed overview of the system architecture for the Agri-Data ML API, describing the components, data flows, and key technical decisions.

## 1. System Overview

The Agri-Data ML API is a specialized decision support system designed to assist agricultural stakeholders in India. It leverages historical crop yields, weather patterns, soil data, and economic indicators to provide predictive insights and risk evaluations.

### High-Level Architecture

```mermaid
graph TD
    User([API Client]) --> API[FastAPI Application Layer]
    
    subgraph Core_Logic [Core Application Logic]
        API --> RiskModel[Vectorized Risk Engine]
        API --> MLInference[ML Inference Engine]
    end

    subgraph Artifacts [Model Artifacts]
        MLInference --> YieldModel[.pkl Artifacts]
        MLInference --> RecModel[.pkl Artifacts]
        MLInference --> Encoders[Label Encoders]
    end

    subgraph Data_Infra [Data Infrastructure]
        DataLoader[Data Loader] --> WeatherAPI[Open-Meteo API]
        DataLoader --> LocalCache[(CSV Caches)]
        TrainPipeline[Training Pipeline] --> DataLoader
        TrainPipeline --> Preprocessing[Feature Engineering]
        Preprocessing --> MLInference
    end

    API --> Config[Centralized Configuration]
    API --> Logging[Structured Logging]
```

## 2. Component Responsibilities

### 2.1 API Layer (`src/app.py`)
- **Framework**: FastAPI with Pydantic v2 validation.
- **State Management**: Uses a `lifespan` handler to load ML models and encoders into memory once during startup, ensuring minimal latency for subsequent requests.
- **Endpoints**: Provides RESTful interfaces for yield prediction, crop recommendation, and risk assessment.
- **Standardization**: Uses Pydantic aliases to provide a clean Pythonic API (`snake_case`) while remaining compatible with external data formats (`PascalCase`).

### 2.2 Risk Assessment Engine (`src/risk_model.py`)
- **Algorithm**: Implements a weighted multi-component risk scoring system (Rainfall, Temperature, Soil, Pest, and Market).
- **Performance**: High-performance implementation using NumPy vectorized operations. This allows the system to process large datasets (e.g., thousands of scenarios) with minimal overhead.
- **Classification**: Categorizes raw numerical scores into qualitative levels (Low, Medium, High) based on configurable thresholds.

### 2.3 ML Inference Engine (`src/models.py`, `src/models_advanced.py`)
- **Models**: Supports both baseline Random Forest (Scikit-learn) and production-grade XGBoost models.
- **Abstracted Factory**: Uses factory functions to instantiate models with consistent hyperparameters defined in the centralized configuration.

### 2.4 Data Infrastructure (`src/data_loader.py`, `src/preprocessing.py`)
- **Data Acquisition**: Streaming downloads for large datasets from remote repositories.
- **External Integrations**: Integrated with Open-Meteo for historical weather data and Nominatim for district-level geocoding.
- **Caching**: Implements a local CSV caching strategy for geocoding coordinates and seasonal weather aggregates to reduce API dependency and improve performance.
- **Preprocessing Pipeline**: Orchestrates cleaning, temporal feature generation (cyclical encoding), and automated handling of missing data using regional medians.

## 3. Data Flows

### 3.1 Inference Flow (Request-Response)
1. Client sends a POST request with environmental or soil parameters.
2. FastAPI validates the input via Pydantic schemas.
3. Preprocessing module prepares the feature vector (encoding categoricals, injecting defaults).
4. For Yield/Recommendation: The appropriate model performs inference.
5. For Risk: The vectorized engine calculates the composite score.
6. Results are returned as structured JSON.

### 3.2 Training Flow
1. `src/train.py` is invoked (manually or via CI).
2. `DataLoader` fetches raw crop and weather data.
3. `Preprocessing` pipeline cleans the data and engineers features (e.g., rainfall deviation).
4. Models are trained according to the specified type (`baseline` or `xgboost`).
5. Artifacts (models and encoders) are serialized to the `models/` directory using Joblib.

## 4. Key Design Decisions

### 4.1 Performance-First Risk Engine
**Decision**: Implementing the risk assessment logic using NumPy vectorization instead of standard Python loops.
**Rationale**: In agricultural planning, users may need to run "what-if" simulations across entire districts. Vectorization achieved a ~50x-100x performance increase, making the system viable for real-time batch processing.

### 4.2 Modern FastAPI Lifecycle
**Decision**: Using the `lifespan` pattern for model loading.
**Rationale**: ML models are heavy artifacts. Loading them per request is prohibitive. The lifespan pattern ensures they are loaded exactly once and shared across all workers, maximizing memory efficiency.

### 4.3 Centralized Configuration (`src/config.py`)
**Decision**: Using frozen dataclasses for all application constants and hyperparameters.
**Rationale**: Improves maintainability by providing a single source of truth for validation limits, model paths, and algorithm weights, while preventing accidental runtime modifications.

### 4.4 Package Management with `uv`
**Decision**: Standardizing the project on `uv`.
**Rationale**: `uv` provides significant speed improvements for dependency resolution and ensures reproducible environments across development and production.

## 5. Security Model
- **Input Sanitization**: Strict Pydantic validation for all API inputs to prevent malformed data processing.
- **Environment Separation**: Separation of configuration from code, allowing for environment-specific settings (though currently defaults are provided).
- **No Persistence of Sensitive Data**: The system is designed to be stateless regarding user data; it processes inputs and returns results without permanent storage of user-provided agricultural parameters.
