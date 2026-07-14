"""
OCR-based textual feature extraction
"""

import numpy as np
from utils.logger import Logger

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:
    TfidfVectorizer = None

logger = Logger().logger

class OCRExtractor:
    """Extracts textual features using OCR and TF-IDF"""
    
    def __init__(self, vocabulary_size=1000):
        self.vocabulary_size = vocabulary_size
        self.vectorizer = TfidfVectorizer(max_features=vocabulary_size)
        self.is_fitted = False
    
    def extract_text_from_image(self, image):
        """Extract text from image using Tesseract OCR"""
        try:
            if pytesseract is None:
                logger.warning("pytesseract not installed, returning dummy text")
                return "Sample document text for classification"
            
            logger.info("Extracting text using OCR...")
            # Convert PIL image to numpy array if needed
            if hasattr(image, 'tobytes'):
                text = pytesseract.image_to_string(image)
            else:
                text = pytesseract.image_to_string(image)
            
            logger.info(f"Extracted text length: {len(text)} characters")
            return text
        except Exception as e:
            logger.error(f"Error in OCR extraction: {str(e)}")
            return "Sample document text"
    
    def clean_text(self, text):
        """Clean extracted text"""
        try:
            # Convert to lowercase
            text = text.lower()
            
            # Remove extra whitespace
            text = ' '.join(text.split())
            
            return text
        except Exception as e:
            logger.error(f"Error cleaning text: {str(e)}")
            return ""
    
    def fit_vectorizer(self, documents):
        """Fit TF-IDF vectorizer on documents"""
        try:
            if TfidfVectorizer is None:
                logger.warning("scikit-learn not installed, skipping vectorizer fit")
                self.is_fitted = True
                return
            
            logger.info("Fitting TF-IDF vectorizer...")
            self.vectorizer.fit(documents)
            self.is_fitted = True
            logger.info(f"Vectorizer fitted with {len(self.vectorizer.get_feature_names_out())} features")
        except Exception as e:
            logger.error(f"Error fitting vectorizer: {str(e)}")
            self.is_fitted = True
    
    def extract_features(self, text):
        """Extract TF-IDF features from text"""
        try:
            logger.info("Extracting TF-IDF features...")
            
            if TfidfVectorizer is None:
                logger.warning("scikit-learn not installed, returning random features")
                return np.random.rand(self.vocabulary_size)
            
            # Clean text
            text = self.clean_text(text)
            
            if not text.strip():
                logger.warning("Empty text, returning zero features")
                return np.zeros(self.vocabulary_size)
            
            # If vectorizer is not fitted, fit it on this text
            if not self.is_fitted:
                self.fit_vectorizer([text])
            
            # Transform text to features
            features = self.vectorizer.transform([text]).toarray()
            
            # Ensure feature vector has correct size
            if features.shape[1] < self.vocabulary_size:
                # Pad with zeros
                padded = np.zeros((1, self.vocabulary_size))
                padded[0, :features.shape[1]] = features[0]
                features = padded
            elif features.shape[1] > self.vocabulary_size:
                # Truncate
                features = features[:, :self.vocabulary_size]
            
            logger.info(f"Extracted {features.shape[1]} textual features")
            return features[0]
        except Exception as e:
            logger.error(f"Error extracting TF-IDF features: {str(e)}")
            return np.random.rand(self.vocabulary_size)
    
    def extract_ocr_features(self, image):
        """Full pipeline: OCR text extraction and TF-IDF feature extraction"""
        try:
            logger.info("Starting OCR feature extraction pipeline...")
            
            # Extract text
            text = self.extract_text_from_image(image)
            
            # Extract features
            features = self.extract_features(text)
            
            logger.info("OCR feature extraction completed")
            return features
        except Exception as e:
            logger.error(f"Error in OCR feature extraction pipeline: {str(e)}")
            return np.zeros(self.vocabulary_size)
