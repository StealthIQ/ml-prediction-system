"""Random Forest model configurations for Agri-Data ML API.

Provides baseline Random Forest models for crop yield prediction
and crop recommendation tasks.
"""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from config import rf_config


def get_yield_model() -> RandomForestRegressor:
    """Create and configure a Random Forest Regressor for crop yield prediction.

    Returns:
        Configured RandomForestRegressor instance with optimized hyperparameters
        for agricultural yield forecasting.

    Example:
        >>> model = get_yield_model()
        >>> model.fit(X_train, y_train)
        >>> predictions = model.predict(X_test)
    """
    return RandomForestRegressor(
        n_estimators=rf_config.yield_n_estimators,
        max_depth=rf_config.yield_max_depth,
        min_samples_split=rf_config.yield_min_samples_split,
        min_samples_leaf=rf_config.yield_min_samples_leaf,
        random_state=rf_config.yield_n_estimators + rf_config.rec_n_estimators,
        n_jobs=-1,
    )


def get_recommendation_model() -> RandomForestClassifier:
    """Create and configure a Random Forest Classifier for crop recommendation.

    Returns:
        Configured RandomForestClassifier instance with balanced class weights
        to handle imbalanced crop distribution in training data.

    Example:
        >>> model = get_recommendation_model()
        >>> model.fit(X_train, y_train)
        >>> recommended_crop = model.predict(X_test)
    """
    return RandomForestClassifier(
        n_estimators=rf_config.rec_n_estimators,
        max_depth=rf_config.rec_max_depth,
        class_weight="balanced",
        random_state=rf_config.yield_n_estimators + rf_config.rec_n_estimators,
        n_jobs=-1,
    )


def get_risk_model() -> RandomForestRegressor:
    """Create and configure a Random Forest Regressor for risk score prediction.

    This is an optional model that can learn to predict risk scores directly
    from historical data, complementing the rule-based risk calculation.

    Returns:
        Configured RandomForestRegressor instance for risk score prediction.
    """
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=rf_config.yield_n_estimators + rf_config.rec_n_estimators,
        n_jobs=-1,
    )
