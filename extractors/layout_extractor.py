"""
LayoutLMv3-based layout-aware feature extraction
"""

import numpy as np
from utils.logger import Logger

try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    torch = None
    AutoTokenizer = None
    AutoModel = None

logger = Logger().logger

class LayoutExtractor:
    """Extracts layout-aware features using LayoutLMv3"""
    
    def __init__(self, model_name='microsoft/layoutlmv3-base', feature_dim=768):
        self.model_name = model_name
        self.feature_dim = feature_dim
        
        if TRANSFORMERS_AVAILABLE and torch:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = 'cpu'
            
        self.tokenizer = None
        self.model = None
        
        if TRANSFORMERS_AVAILABLE:
            self._load_model()
            
        logger.info(f"Layout Extractor initialized with {model_name} on {self.device}")
    
    def _load_model(self):
        """Load LayoutLMv3 model and tokenizer"""
        try:
            if not TRANSFORMERS_AVAILABLE or AutoTokenizer is None:
                self.model = None
                return
                
            logger.info(f"Loading {self.model_name}...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            self.model = AutoModel.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Model {self.model_name} loaded successfully")
        except Exception as e:
            logger.error(f"Error loading LayoutLMv3: {str(e)}")
            logger.warning("Using fallback feature generation")
            self.model = None
    
    def extract_features_from_text(self, text):
        """Extract layout-aware features from text"""
        try:
            logger.info("Extracting layout-aware features...")
            
            if not text.strip():
                logger.warning("Empty text")
                return np.zeros(self.feature_dim)
            
            if self.model is None:
                logger.warning("Model not available, using fallback features")
                return self._generate_fallback_features(text)
            
            # Tokenize
            inputs = self.tokenizer(
                text,
                return_tensors='pt',
                max_length=512,
                truncation=True,
                padding='max_length'
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Extract features
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Get last hidden state
            last_hidden_state = outputs.last_hidden_state
            
            # Pool features (mean pooling)
            features = last_hidden_state.mean(dim=1)[0].cpu().numpy()
            
            # Ensure correct dimensionality
            if len(features) < self.feature_dim:
                features = np.pad(features, (0, self.feature_dim - len(features)))
            elif len(features) > self.feature_dim:
                features = features[:self.feature_dim]
            
            logger.info(f"Extracted {len(features)} layout-aware features")
            return features
        except Exception as e:
            logger.error(f"Error extracting layout features: {str(e)}")
            return self._generate_fallback_features(text)
    
    def _generate_fallback_features(self, text):
        """Generate fallback features based on text statistics"""
        try:
            logger.info("Generating fallback layout features...")
            
            features = np.zeros(self.feature_dim)
            
            # Text statistics as features
            text_lower = text.lower()
            
            # Character-level statistics
            features[0] = len(text)
            features[1] = len(text.split())
            features[2] = text.count('\n')
            features[3] = text.count('\t')
            
            # Keyword indicators
            keywords = ['invoice', 'contract', 'medical', 'form', 'report', 'letter', 'receipt', 'claim']
            for i, keyword in enumerate(keywords):
                if i < len(features):
                    features[i + 4] = text_lower.count(keyword)
            
            # Normalize
            features = features / (np.max(features) + 1e-8)
            
            logger.info(f"Generated {len(features)} fallback features")
            return features
        except Exception as e:
            logger.error(f"Error generating fallback features: {str(e)}")
            return np.zeros(self.feature_dim)
