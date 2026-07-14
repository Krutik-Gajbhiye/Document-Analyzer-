# Document Classification System
## Multimodal Feature Fusion Framework with OCR, CNN, and LayoutLMv3

A comprehensive machine learning project for intelligent document classification using multimodal feature extraction and ensemble learning.

### Features

✅ **Multimodal Feature Extraction**
- **OCR Features**: Text extraction using Tesseract OCR with TF-IDF vectorization
- **CNN Features**: Visual feature extraction using pre-trained ResNet-50
- **Layout Features**: Layout-aware embeddings using LayoutLMv3 transformer

✅ **Feature Fusion**
- Concatenation-based fusion strategy
- Weighted fusion with adaptive importance scoring
- Feature normalization for stable training

✅ **Ensemble Classification**
- Random Forest classifier
- XGBoost gradient boosting
- CatBoost classifier
- Soft voting mechanism for final predictions

✅ **Multiple Output Formats**
- PDF reports with detailed analysis
- DOCX documents for easy sharing
- JSON data export for integration

✅ **Comprehensive Support**
- PDF documents
- PowerPoint presentations (PPTX)
- Image files (PNG, JPG, BMP, GIF)

### Project Structure

```
Internship_OCR/
├── app.py                          # Main application entry point
├── requirements.txt                # Project dependencies
├── README.md                       # This file
│
├── config/
│   └── settings.py                 # Configuration and constants
│
├── extractors/
│   ├── ocr_extractor.py           # OCR-based text feature extraction
│   ├── cnn_extractor.py           # CNN-based visual feature extraction
│   └── layout_extractor.py        # LayoutLMv3-based layout features
│
├── processors/
│   ├── feature_processor.py       # Feature fusion module
│   ├── ensemble_classifier.py     # Ensemble classification
│   └── output_generator.py        # Report generation
│
├── utils/
│   ├── document_loader.py         # Document loading and preprocessing
│   └── logger.py                  # Logging utility
│
└── outputs/                        # Generated reports directory
```

### Installation

1. **Clone or download the project**
   ```bash
   cd Internship_OCR
   ```

2. **Create a Python virtual environment (recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # or
   source venv/bin/activate  # On Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Tesseract OCR** (required for OCR feature extraction)
   
   **Windows:**
   - Download from: https://github.com/UB-Mannheim/tesseract/wiki
   - Install to default location or note the installation path
   - Update pytesseract path in code if needed
   
   **Linux:**
   ```bash
   sudo apt-get install tesseract-ocr
   ```
   
   **Mac:**
   ```bash
   brew install tesseract
   ```

### Usage

#### Basic Usage

```bash
python app.py --file "path/to/document.pdf"
```

#### With Custom Output Formats

```bash
python app.py --file "document.pdf" --output-format pdf,docx,json
```

#### Command Line Options

- `--file`, `-f` (required): Path to the document file
  - Supported formats: PDF, PPT/PPTX, PNG, JPG, JPEG, BMP, GIF
  
- `--output-format`, `-o` (optional): Output report formats
  - Default: `pdf,json`
  - Valid options: `pdf`, `docx`, `json`
  - Separate multiple formats with commas

#### Examples

```bash
# Classify a PDF and generate all output formats
python app.py -f invoice.pdf -o pdf,docx,json

# Classify a PowerPoint presentation
python app.py -f presentation.pptx

# Classify an image
python app.py -f document_scan.jpg -o pdf
```

### Document Classification Categories

The system can classify documents into the following categories:

1. **Invoice** - Purchase invoices, billing documents
2. **Contract** - Agreements, contracts, legal documents
3. **Medical Record** - Patient records, medical documents
4. **Form** - Application forms, questionnaires
5. **Report** - Business reports, analysis documents
6. **Letter** - Correspondence, official letters
7. **Receipt** - Purchase receipts, transaction records
8. **Claim** - Insurance claims, claim forms

### Output

The system generates comprehensive reports with:

- **Classification Result**
  - Predicted document class
  - Confidence score (0-100%)
  - Confidence level (HIGH, MEDIUM, LOW)

- **Model Scores**
  - Individual scores from Random Forest, XGBoost, CatBoost
  - Ensemble average confidence

- **Recommendations**
  - Action items based on confidence level
  - Alternative classifications for low-confidence predictions
  - Processing status (APPROVED / REVIEW REQUIRED)

- **Output Formats**
  - **PDF**: Professional formatted report with tables and styling
  - **DOCX**: Editable Word document for sharing
  - **JSON**: Machine-readable data format for integration

### Configuration

Edit `config/settings.py` to customize:

- Document classes
- Model architectures and parameters
- Feature extraction settings
- Ensemble classifier configurations
- Output preferences

### System Requirements

- **Python**: 3.8 or higher
- **RAM**: 4GB minimum (8GB+ recommended)
- **Storage**: 2GB for model weights and dependencies
- **GPU** (optional): CUDA-enabled GPU for faster inference

### Model Architecture

### 1. Feature Extraction Layer
```
Document Image (PDF/PPT/Image)
    ↓
    ├─→ OCR Branch (Tesseract)
    │       ↓
    │   Text Extraction
    │       ↓
    │   TF-IDF Vectorization (1000 features)
    │
    ├─→ CNN Branch (ResNet-50)
    │       ↓
    │   Image Preprocessing
    │       ↓
    │   Feature Maps
    │       ↓
    │   Global Average Pooling (2048 features)
    │
    └─→ Layout Branch (LayoutLMv3)
            ↓
        Text + Layout Processing
            ↓
        Transformer Encoding (768 features)
```

### 2. Feature Fusion Layer
```
OCR (1000) + CNN (2048) + Layout (768)
    ↓
Concatenation (3816 features)
    ↓
Normalization
    ↓
Fused Vector (3816 dimensions)
```

### 3. Classification Layer
```
Fused Features
    ↓
    ├─→ Random Forest Classifier
    │       ↓ Probability Distribution
    │
    ├─→ XGBoost Classifier
    │       ↓ Probability Distribution
    │
    └─→ CatBoost Classifier
            ↓ Probability Distribution
    ↓
Soft Voting (Average Probabilities)
    ↓
Final Prediction + Confidence Score
    ↓
Recommendations
```

### Performance Metrics

Expected accuracy ranges:
- **High confidence (>85%)**: ~95% accuracy
- **Medium confidence (70-85%)**: ~85% accuracy
- **Low confidence (<70%)**: ~70% accuracy

*Actual performance depends on document quality and complexity*

### Troubleshooting

#### "No module named 'pytesseract'"
- Install: `pip install pytesseract`
- Ensure Tesseract OCR is installed on your system

#### "CUDA out of memory"
- Reduce batch size or use CPU
- Set `device = 'cpu'` in extractors

#### "Cannot find Tesseract"
- Update pytesseract config in `extractors/ocr_extractor.py`
- Point to your Tesseract installation path

#### Poor classification accuracy
- Ensure document image quality
- Check if document type is in supported categories
- Provide more training examples for ensemble models

### Extending the System

#### Add New Document Classes
1. Update `DOCUMENT_CLASSES` in `config/settings.py`
2. Retrain ensemble classifiers with new labeled data

#### Use Different CNN Models
1. Modify `CNN_CONFIG` in `config/settings.py`
2. Options: VGG16, EfficientNet, MobileNet, etc.

#### Implement Custom Fusion Strategy
1. Add new method in `processors/feature_processor.py`
2. Update `FUSION_CONFIG` in settings

### License

This project is part of an internship program.

### References

- **LayoutLMv3**: Huang et al., "LayoutLMv3: Pre-training for Document AI"
- **ResNet**: He et al., "Deep Residual Learning for Image Recognition"
- **XGBoost**: Chen & Guestrin, "XGBoost: A Scalable Tree Boosting System"
- **CatBoost**: Prokhorenkova et al., "CatBoost: Gradient Boosting with Categorical Features"

### Contact & Support

For issues or questions, please check the logs in `outputs/` directory for detailed error information.

---

**Happy Classifying! 📄**
