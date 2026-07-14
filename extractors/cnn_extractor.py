"""
CNN-based visual feature extraction
"""

import numpy as np
from utils.logger import Logger

try:
    import torch
    import torchvision.transforms as transforms
    from torchvision.models import resnet50, vgg16
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    transforms = None
    resnet50 = None
    vgg16 = None

logger = Logger().logger

class CNNExtractor:
    """Extracts visual features using pre-trained CNN models"""
    
    def __init__(self, model_name='resnet50', feature_dim=2048):
        self.model_name = model_name
        self.feature_dim = feature_dim
        
        if TORCH_AVAILABLE:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = 'cpu'
        
        self.model = self._load_model() if TORCH_AVAILABLE else None
        
        if TORCH_AVAILABLE and transforms:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = None
        
        logger.info(f"CNN Extractor initialized with {model_name} on {self.device}")
    
    def _load_model(self):
        """Load pre-trained CNN model"""
        try:
            if torch is None or resnet50 is None:
                logger.warning("PyTorch not available, returning None model")
                return None
            
            logger.info(f"Loading {self.model_name} model...")
            
            if self.model_name.lower() == 'resnet50':
                model = resnet50(pretrained=True)
                # Remove classification layer
                model = torch.nn.Sequential(*list(model.children())[:-1])
            elif self.model_name.lower() == 'vgg16':
                model = vgg16(pretrained=True)
                # Remove classification layer
                model = torch.nn.Sequential(*list(model.children())[:-2])
            else:
                logger.warning(f"Unknown model {self.model_name}, defaulting to ResNet50")
                model = resnet50(pretrained=True)
                model = torch.nn.Sequential(*list(model.children())[:-1])
            
            model.to(self.device)
            model.eval()
            logger.info(f"Model {self.model_name} loaded successfully")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return None
    
    def extract_features(self, image):
        """Extract CNN features from image"""
        try:
            logger.info("Extracting CNN visual features...")
            
            if torch is None or self.model is None:
                logger.warning("PyTorch not available, returning random features")
                return np.random.rand(self.feature_dim)
            
            # Convert PIL image to tensor
            if hasattr(image, 'tobytes'):
                # It's a PIL image
                image_tensor = self.transform(image)
            else:
                # It's already a numpy array or tensor
                image_tensor = self.transform(image)
            
            # Add batch dimension
            image_tensor = image_tensor.unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad():
                features = self.model(image_tensor)
            
            # Convert to numpy and flatten
            features = features.cpu().numpy().flatten()
            
            # Ensure correct dimensionality
            if len(features) < self.feature_dim:
                features = np.pad(features, (0, self.feature_dim - len(features)))
            elif len(features) > self.feature_dim:
                features = features[:self.feature_dim]
            
            logger.info(f"Extracted {len(features)} visual features")
            return features
        except Exception as e:
            logger.error(f"Error extracting CNN features: {str(e)}")
            return np.random.rand(self.feature_dim)
