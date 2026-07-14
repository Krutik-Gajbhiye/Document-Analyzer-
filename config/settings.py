"""
Configuration settings for the Document Classification System
"""

# Document Classification Classes
DOCUMENT_CLASSES = {
    0: "Invoice",
    1: "Contract",
    2: "Medical Record",
    3: "Form",
    4: "Report",
    5: "Letter",
    6: "Receipt",
    7: "Claim"
}

# Feature Extraction Configuration
OCR_CONFIG = {
    "language": "eng",
    "config": "--psm 6"
}

CNN_CONFIG = {
    "model": "resnet50",
    "pretrained": True,
    "image_size": 224,
    "feature_dim": 512
}

LAYOUT_CONFIG = {
    "model_name": "microsoft/layoutlmv3-base",
    "max_position_embeddings": 512,
    "feature_dim": 256
}

# Feature Fusion Configuration
FUSION_CONFIG = {
    "strategy": "concatenation",  # or "weighted" or "attention"
    "weighted_alpha": 0.33,
    "weighted_beta": 0.33,
    "weighted_gamma": 0.34
}

# Ensemble Classification Configuration
ENSEMBLE_CONFIG = {
    "classifiers": ["random_forest", "xgboost", "catboost"],
    "voting_strategy": "soft",
    "weights": [0.33, 0.33, 0.34]
}

# Random Forest Config
RF_CONFIG = {
    "n_estimators": 50,
    "max_depth": 8,
    "min_samples_split": 5,
    "random_state": 42
}

# XGBoost Config
XGB_CONFIG = {
    "n_estimators": 50,
    "max_depth": 6,
    "learning_rate": 0.1,
    "random_state": 42,
    "eval_metric": "mlogloss"
}

# CatBoost Config
CAT_CONFIG = {
    "iterations": 50,
    "depth": 6,
    "learning_rate": 0.1,
    "random_seed": 42,
    "verbose": False,
    "task_type": "CPU"
}

# Output Configuration
OUTPUT_CONFIG = {
    "formats": ["pdf", "docx", "json"],
    "include_confidence": True,
    "include_recommendations": True
}

# Confidence Thresholds
CONFIDENCE_THRESHOLDS = {
    "high": 0.85,
    "medium": 0.70,
    "low": 0.50
}
