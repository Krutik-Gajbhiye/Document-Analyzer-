"""
Feature fusion module combining OCR, CNN, and LayoutLMv3 features
"""

import numpy as np
from utils.logger import Logger
from config.settings import FUSION_CONFIG

logger = Logger().logger

class FeatureProcessor:
    """Fuses features from multiple modalities"""
    
    def __init__(self, fusion_strategy='concatenation'):
        self.fusion_strategy = fusion_strategy
        logger.info(f"Feature Processor initialized with {fusion_strategy} fusion")
    
    def concatenate_features(self, ocr_features, cnn_features, layout_features):
        """Concatenate features from all modalities"""
        try:
            logger.info("Applying concatenation-based feature fusion...")
            
            # Ensure all features are 1D numpy arrays
            ocr_features = np.asarray(ocr_features).flatten()
            cnn_features = np.asarray(cnn_features).flatten()
            layout_features = np.asarray(layout_features).flatten()
            
            # Concatenate
            fused_features = np.concatenate([ocr_features, cnn_features, layout_features])
            
            logger.info(f"Fused feature dimension: {len(fused_features)}")
            return fused_features
        except Exception as e:
            logger.error(f"Error in concatenation fusion: {str(e)}")
            return None
    
    def weighted_features(self, ocr_features, cnn_features, layout_features, 
                         alpha=None, beta=None, gamma=None):
        """Weighted feature fusion"""
        try:
            logger.info("Applying weighted feature fusion...")
            
            if alpha is None:
                alpha = FUSION_CONFIG.get('weighted_alpha', 0.33)
            if beta is None:
                beta = FUSION_CONFIG.get('weighted_beta', 0.33)
            if gamma is None:
                gamma = FUSION_CONFIG.get('weighted_gamma', 0.34)
            
            # Ensure all features are 1D numpy arrays
            ocr_features = np.asarray(ocr_features).flatten()
            cnn_features = np.asarray(cnn_features).flatten()
            layout_features = np.asarray(layout_features).flatten()
            
            # Pad shorter vectors
            max_len = max(len(ocr_features), len(cnn_features), len(layout_features))
            ocr_features = np.pad(ocr_features, (0, max_len - len(ocr_features)))
            cnn_features = np.pad(cnn_features, (0, max_len - len(cnn_features)))
            layout_features = np.pad(layout_features, (0, max_len - len(layout_features)))
            
            # Normalize features
            ocr_features = ocr_features / (np.linalg.norm(ocr_features) + 1e-8)
            cnn_features = cnn_features / (np.linalg.norm(cnn_features) + 1e-8)
            layout_features = layout_features / (np.linalg.norm(layout_features) + 1e-8)
            
            # Apply weights
            fused_features = (alpha * ocr_features + 
                            beta * cnn_features + 
                            gamma * layout_features)
            
            logger.info(f"Applied weights: α={alpha}, β={beta}, γ={gamma}")
            logger.info(f"Fused feature dimension: {len(fused_features)}")
            return fused_features
        except Exception as e:
            logger.error(f"Error in weighted fusion: {str(e)}")
            return None
    
    def normalize_features(self, features):
        """Normalize feature vector"""
        try:
            logger.info("Normalizing features...")
            
            features = np.asarray(features).flatten()
            
            # Standard normalization (z-score)
            mean = np.mean(features)
            std = np.std(features)
            
            if std < 1e-8:
                logger.warning("Feature standard deviation too small, using unit normalization")
                features = features / (np.linalg.norm(features) + 1e-8)
            else:
                features = (features - mean) / std
            
            logger.info("Features normalized successfully")
            return features
        except Exception as e:
            logger.error(f"Error normalizing features: {str(e)}")
            return None
    
    def fuse_features(self, ocr_features, cnn_features, layout_features):
        """Complete feature fusion pipeline"""
        try:
            logger.info("Starting feature fusion pipeline...")
            
            strategy = self.fusion_strategy.lower()
            
            if strategy == 'concatenation':
                fused = self.concatenate_features(ocr_features, cnn_features, layout_features)
            elif strategy == 'weighted':
                fused = self.weighted_features(ocr_features, cnn_features, layout_features)
            else:
                logger.warning(f"Unknown fusion strategy {strategy}, using concatenation")
                fused = self.concatenate_features(ocr_features, cnn_features, layout_features)
            
            if fused is None:
                logger.error("Feature fusion failed")
                return None
            
            # Normalize
            fused = self.normalize_features(fused)
            
            logger.info("Feature fusion pipeline completed")
            return fused
        except Exception as e:
            logger.error(f"Error in feature fusion pipeline: {str(e)}")
            return None
