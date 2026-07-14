"""
Quick start guide - Run this to verify the installation
"""

import sys
from pathlib import Path

print("""
╔════════════════════════════════════════════════════════════════════════════════╗
║                  DOCUMENT CLASSIFICATION SYSTEM - QUICK START                  ║
╚════════════════════════════════════════════════════════════════════════════════╝

This project implements a multimodal document classification system combining:
  • OCR-based text feature extraction
  • CNN-based visual feature extraction
  • LayoutLMv3-based layout-aware features
  • Ensemble learning with Random Forest, XGBoost, and CatBoost

═══════════════════════════════════════════════════════════════════════════════

INSTALLATION STEPS:

1. Install Python dependencies:
   
   pip install -r requirements.txt

2. Install Tesseract OCR (required):
   
   Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki
   Linux:   sudo apt-get install tesseract-ocr
   Mac:     brew install tesseract

3. Verify installation:
   
   python test_system.py

═══════════════════════════════════════════════════════════════════════════════

BASIC USAGE:

Classify a document and generate reports:

   python app.py --file document.pdf

With custom output formats:

   python app.py --file document.pdf --output-format pdf,docx,json

═══════════════════════════════════════════════════════════════════════════════

SUPPORTED DOCUMENT TYPES:

  ✓ PDF files (.pdf)
  ✓ PowerPoint presentations (.ppt, .pptx)
  ✓ Images (.png, .jpg, .jpeg, .bmp, .gif)

CLASSIFICATION CATEGORIES:

  1. Invoice       - Purchase invoices and billing documents
  2. Contract      - Legal agreements and contracts
  3. Medical Record - Patient records and medical documents
  4. Form          - Application forms and questionnaires
  5. Report        - Business reports and analysis
  6. Letter        - Correspondence and official letters
  7. Receipt       - Purchase receipts and transactions
  8. Claim         - Insurance claims and claim forms

═══════════════════════════════════════════════════════════════════════════════

OUTPUT:

The system generates comprehensive reports in multiple formats:

  📄 PDF Report
     - Professional formatted document
     - Classification results and confidence scores
     - Model performance metrics
     - Recommendations

  📋 DOCX Report
     - Editable Word document
     - Easy sharing and collaboration
     - Structured tables and sections

  📊 JSON Report
     - Machine-readable format
     - Integration with other systems
     - Raw confidence scores and probabilities

═══════════════════════════════════════════════════════════════════════════════

PROJECT STRUCTURE:

Internship_OCR/
  ├── app.py                    # Main application
  ├── test_system.py            # Test script
  ├── requirements.txt          # Dependencies
  ├── README.md                 # Full documentation
  │
  ├── config/settings.py        # Configuration
  ├── extractors/               # Feature extraction modules
  ├── processors/               # Feature fusion & classification
  ├── utils/                    # Helper utilities
  └── outputs/                  # Generated reports

═══════════════════════════════════════════════════════════════════════════════

TROUBLESHOOTING:

Q: "No module named 'pytesseract'"
A: Run: pip install -r requirements.txt

Q: "Tesseract not found"
A: Install Tesseract OCR separately (see installation steps above)

Q: "CUDA out of memory"
A: The system will automatically fall back to CPU

═══════════════════════════════════════════════════════════════════════════════

For detailed documentation, see README.md

Ready to get started? Run: python test_system.py

═══════════════════════════════════════════════════════════════════════════════
""")
