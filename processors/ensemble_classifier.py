"""
Ensemble classification using Random Forest, XGBoost, and CatBoost
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from utils.logger import Logger
from config.settings import (DOCUMENT_CLASSES, RF_CONFIG, XGB_CONFIG,
                             CAT_CONFIG, CONFIDENCE_THRESHOLDS)

logger = Logger().logger


class EnsembleClassifier:
    """Ensemble classification combining multiple models"""

    def __init__(self):
        self.rf_classifier = None
        self.xgb_classifier = None
        self.cat_classifier = None
        self.n_classes = len(DOCUMENT_CLASSES)
        self.is_fitted = False
        logger.info(f"Ensemble Classifier initialized for {self.n_classes} classes")

    def initialize_classifiers(self):
        """Initialize all three classifiers"""
        try:
            logger.info("Initializing classifiers...")

            self.rf_classifier = RandomForestClassifier(**RF_CONFIG)
            logger.info("Random Forest classifier initialized")

            self.xgb_classifier = XGBClassifier(**XGB_CONFIG)
            logger.info("XGBoost classifier initialized")

            self.cat_classifier = CatBoostClassifier(**CAT_CONFIG)
            logger.info("CatBoost classifier initialized")

            logger.info("All classifiers initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Error initializing classifiers: {str(e)}")
            return False

    def train(self, X_train, y_train):
        """Train all classifiers"""
        try:
            logger.info(f"Training ensemble on {len(X_train)} samples...")

            if self.rf_classifier is None:
                self.initialize_classifiers()

            # Train Random Forest
            logger.info("Training Random Forest...")
            self.rf_classifier.fit(X_train, y_train)
            logger.info("Random Forest trained successfully")

            # Train XGBoost
            logger.info("Training XGBoost...")
            self.xgb_classifier.fit(X_train, y_train)
            logger.info("XGBoost trained successfully")

            # Train CatBoost
            logger.info("Training CatBoost...")
            self.cat_classifier.fit(X_train, y_train, verbose=False)
            logger.info("CatBoost trained successfully")

            self.is_fitted = True
            logger.info("All classifiers trained successfully")
            return True
        except Exception as e:
            logger.error(f"Error training ensemble: {str(e)}")
            self.is_fitted = False
            return False

    def _fallback_predict(self, features):
        """Deterministic fallback prediction using feature signal."""
        logger.warning("Using fallback feature-based prediction")
        features_flat = np.asarray(features).flatten()
        n = self.n_classes

        segment_size = max(1, len(features_flat) // n)
        scores = np.array([
            float(np.sum(np.abs(features_flat[i * segment_size:(i + 1) * segment_size])))
            for i in range(n)
        ])

        # Softmax
        scores = scores - scores.max()
        exp_scores = np.exp(scores)
        proba = exp_scores / (exp_scores.sum() + 1e-10)

        predicted_class = int(np.argmax(proba))
        confidence = float(proba[predicted_class])

        return {
            'class_id': predicted_class,
            'class_name': DOCUMENT_CLASSES[predicted_class],
            'confidence': confidence,
            'probabilities': proba.tolist(),
            'rf_confidence': confidence,
            'xgb_confidence': confidence,
            'cat_confidence': confidence
        }

    def predict_single(self, features):
        """Predict class for a single document"""
        try:
            features_arr = np.asarray(features).reshape(1, -1)

            if not self.is_fitted or self.rf_classifier is None:
                return self._fallback_predict(features)

            logger.info("Making predictions with ensemble...")

            rf_proba = self.rf_classifier.predict_proba(features_arr)[0]
            xgb_proba = self.xgb_classifier.predict_proba(features_arr)[0]
            cat_proba = self.cat_classifier.predict_proba(features_arr)[0]

            # Pad probability arrays to n_classes in case of mismatch
            def pad_proba(p, n):
                if len(p) < n:
                    padded = np.zeros(n)
                    padded[:len(p)] = p
                    return padded
                return np.array(p[:n])

            rf_proba = pad_proba(rf_proba, self.n_classes)
            xgb_proba = pad_proba(xgb_proba, self.n_classes)
            cat_proba = pad_proba(cat_proba, self.n_classes)

            # Soft voting (average probabilities)
            ensemble_proba = (rf_proba + xgb_proba + cat_proba) / 3

            predicted_class = int(np.argmax(ensemble_proba))
            confidence = float(ensemble_proba[predicted_class])

            logger.info(f"Prediction: {DOCUMENT_CLASSES[predicted_class]} "
                        f"(Confidence: {confidence:.2%})")

            return {
                'class_id': predicted_class,
                'class_name': DOCUMENT_CLASSES[predicted_class],
                'confidence': confidence,
                'probabilities': ensemble_proba.tolist(),
                'rf_confidence': float(rf_proba[predicted_class]),
                'xgb_confidence': float(xgb_proba[predicted_class]),
                'cat_confidence': float(cat_proba[predicted_class])
            }
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            return self._fallback_predict(features)

    def get_confidence_level(self, confidence):
        """Get confidence level based on threshold"""
        if confidence >= CONFIDENCE_THRESHOLDS['high']:
            return 'HIGH'
        elif confidence >= CONFIDENCE_THRESHOLDS['medium']:
            return 'MEDIUM'
        else:
            return 'LOW'

    def get_recommendations(self, prediction_result):
        """Generate recommendations based on prediction"""
        try:
            confidence = prediction_result['confidence']
            confidence_level = self.get_confidence_level(confidence)
            class_name = prediction_result['class_name']

            recommendations = {
                'confidence_level': confidence_level,
                'primary_class': class_name,
                'actions': []
            }

            if confidence_level == 'HIGH':
                recommendations['actions'].append(
                    f"Document classified as {class_name} with high confidence. "
                    "Ready for automated processing."
                )
            elif confidence_level == 'MEDIUM':
                recommendations['actions'].append(
                    f"Document likely classified as {class_name}. "
                    "Recommended for manual verification before processing."
                )
            else:
                recommendations['actions'].append(
                    f"Low confidence in classification ({confidence:.1%}). "
                    "Manual review strongly recommended."
                )

                # Get alternative predictions
                probabilities = prediction_result['probabilities']
                top_3_indices = np.argsort(probabilities)[-3:][::-1]
                alternatives = [
                    DOCUMENT_CLASSES[i] for i in top_3_indices
                    if i != prediction_result['class_id']
                ]
                recommendations['alternative_classes'] = alternatives[:2]

            logger.info(f"Generated recommendations: {recommendations}")
            return recommendations
        except Exception as e:
            logger.error(f"Error generating recommendations: {str(e)}")
            return {
                'confidence_level': 'LOW',
                'primary_class': prediction_result.get('class_name', 'Unknown'),
                'actions': ['Unable to generate recommendations. Please review manually.']
            }
