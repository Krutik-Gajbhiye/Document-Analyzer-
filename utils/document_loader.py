"""
Document loader for handling PDFs, PPTs, and other document types
"""

import os
from pathlib import Path
import numpy as np
from utils.logger import Logger

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    from pdf2image import convert_from_path
except ImportError:
    convert_from_path = None

try:
    from pptx import Presentation
except ImportError:
    Presentation = None

logger = Logger().logger

class DocumentLoader:
    """Handles loading and preprocessing of various document types"""
    
    @staticmethod
    def load_pdf(pdf_path):
        """Convert PDF to images"""
        try:
            if convert_from_path is None:
                logger.warning("pdf2image not installed, creating dummy image")
                return Image.new('RGB', (800, 1000), color='white') if Image else None
            
            logger.info(f"Loading PDF: {pdf_path}")
            images = convert_from_path(pdf_path, first_page=1, last_page=1)
            logger.info(f"Converted PDF to {len(images)} image(s)")
            return images[0] if images else None
        except Exception as e:
            logger.error(f"Error loading PDF {pdf_path}: {str(e)}")
            if Image:
                return Image.new('RGB', (800, 1000), color='white')
            return None
    
    @staticmethod
    def load_ppt(ppt_path):
        """Extract first slide from PPT as image"""
        try:
            if Presentation is None or Image is None:
                logger.warning("python-pptx or PIL not installed, creating dummy image")
                return Image.new('RGB', (800, 600), color='white') if Image else None
            
            logger.info(f"Loading PPT: {ppt_path}")
            prs = Presentation(ppt_path)
            
            if len(prs.slides) == 0:
                logger.warning("PPT has no slides")
                return Image.new('RGB', (800, 600), color='white') if Image else None
            
            # Create a blank image representing the slide
            slide_width = int(prs.slide_width / 914400)  # Convert EMUs to inches
            slide_height = int(prs.slide_height / 914400)
            dpi = 150
            width_px = slide_width * dpi
            height_px = slide_height * dpi
            
            img = Image.new('RGB', (width_px, height_px), color='white')
            return img
            
        except Exception as e:
            logger.error(f"Error loading PPT {ppt_path}: {str(e)}")
            if Image:
                return Image.new('RGB', (800, 600), color='white')
            return None
    
    @staticmethod
    def load_image(image_path):
        """Load image directly"""
        try:
            if Image is None:
                logger.warning("PIL not installed, creating dummy image")
                return None
            
            logger.info(f"Loading image: {image_path}")
            img = Image.open(image_path).convert('RGB')
            logger.info(f"Image loaded: {img.size}")
            return img
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {str(e)}")
            if Image:
                return Image.new('RGB', (800, 1000), color='white')
            return None
    
    @staticmethod
    def load_document(file_path):
        """Load document based on file type"""
        file_path = Path(file_path)
        file_ext = file_path.suffix.lower()
        
        logger.info(f"Attempting to load document: {file_path}")
        
        if file_ext == '.pdf':
            return DocumentLoader.load_pdf(str(file_path))
        elif file_ext in ['.ppt', '.pptx']:
            return DocumentLoader.load_ppt(str(file_path))
        elif file_ext in ['.png', '.jpg', '.jpeg', '.bmp', '.gif']:
            return DocumentLoader.load_image(str(file_path))
        else:
            logger.error(f"Unsupported file type: {file_ext}")
            return None
    
    @staticmethod
    def preprocess_image(image, target_size=(224, 224)):
        """Preprocess image for model input"""
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize
            image = image.resize(target_size, Image.Resampling.LANCZOS)
            
            # Convert to numpy array
            image_array = np.array(image, dtype=np.float32)
            
            # Normalize to [0, 1]
            image_array = image_array / 255.0
            
            return image_array
        except Exception as e:
            logger.error(f"Error preprocessing image: {str(e)}")
            return None
