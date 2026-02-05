"""XGBoost model configurations for Agri-Data ML API.

Provides advanced gradient boosting models using XGBoost for improved
accuracy in crop yield prediction and recommendation tasks.
"""

import xgboost as xgb

from config import model_config, xgb_config


def get_xgboost_yield_model() -> xgb.XGBRegressor:
    """Create and configure an XGBoost Regressor for crop yield prediction.

    Uses gradient boosting with squared error objective for regression tasks.
    Optimized hyperparameters for agricultural yield forecasting with
    regularization to prevent overfitting.

    Returns:
        Configured XGBRegressor instance with optimized hyperparameters.

    Example:
        >>> model = get_xgboost_yield_model()
        >>> model.fit(X_train, y_train)
        >>> predictions = model.predict(X_test)
    """
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=xgb_config.yield_n_estimators,
        learning_rate=xgb_config.yield_learning_rate,
        max_depth=xgb_config.yield_max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=model_config.random_state,
    )


def get_xgboost_rec_model() -> xgb.XGBClassifier:
    """Create and configure an XGBoost Classifier for crop recommendation.

    Uses multi-class softmax probability objective for classification tasks.
    Returns probability distributions across all crop classes, enabling
    confidence scoring for recommendations.

    Returns:
        Configured XGBClassifier instance with multi:softprob objective.

    Example:
        >>> model = get_xgboost_rec_model()
        >>> model.fit(X_train, y_train)
        >>> probs = model.predict_proba(X_test)
        >>> crops = model.predict(X_test)
    """
    return xgb.XGBClassifier(
        objective="multi:softprob",
        n_estimators=xgb_config.rec_n_estimators,
        learning_rate=xgb_config.rec_learning_rate,
        max_depth=xgb_config.rec_max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=model_config.random_state,
        eval_metric="mlogloss",
    )
