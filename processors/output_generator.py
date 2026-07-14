"""
Output generation in multiple formats (PDF, DOCX, JSON)
"""

import json
from pathlib import Path
from datetime import datetime
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from utils.logger import Logger

logger = Logger().logger

class OutputGenerator:
    """Generates output in multiple formats"""
    
    def __init__(self, output_dir='./outputs'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        logger.info(f"Output directory: {self.output_dir}")
    
    def generate_json_output(self, filename, prediction_result, recommendations, original_file):
        """Generate JSON output"""
        try:
            logger.info("Generating JSON output...")
            
            output_data = {
                'timestamp': datetime.now().isoformat(),
                'original_file': str(original_file),
                'prediction': {
                    'class_id': prediction_result['class_id'],
                    'class_name': prediction_result['class_name'],
                    'confidence': prediction_result['confidence'],
                    'confidence_level': recommendations['confidence_level'],
                    'probabilities': {
                        str(i): prob for i, prob in enumerate(prediction_result['probabilities'])
                    },
                    'model_scores': {
                        'random_forest': prediction_result['rf_confidence'],
                        'xgboost': prediction_result['xgb_confidence'],
                        'catboost': prediction_result['cat_confidence']
                    }
                },
                'recommendations': recommendations
            }
            
            output_path = self.output_dir / f"{filename}_report.json"
            with open(output_path, 'w') as f:
                json.dump(output_data, f, indent=2)
            
            logger.info(f"JSON output saved: {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"Error generating JSON output: {str(e)}")
            return None
    
    def generate_pdf_output(self, filename, prediction_result, recommendations, original_file):
        """Generate PDF output"""
        try:
            logger.info("Generating PDF output...")
            
            output_path = self.output_dir / f"{filename}_report.pdf"
            doc = SimpleDocTemplate(str(output_path), pagesize=letter)
            story = []
            styles = getSampleStyleSheet()
            
            # Title
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#1f77b4'),
                spaceAfter=30,
                alignment=1
            )
            story.append(Paragraph("Document Classification Report", title_style))
            story.append(Spacer(1, 0.3*inch))
            
            # Document Info
            info_data = [
                ['Original File:', str(original_file)],
                ['Processing Time:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            ]
            info_table = Table(info_data, colWidths=[2*inch, 4*inch])
            info_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ]))
            story.append(info_table)
            story.append(Spacer(1, 0.5*inch))
            
            # Classification Result
            story.append(Paragraph("Classification Result", styles['Heading2']))
            result_data = [
                ['Predicted Class:', prediction_result['class_name']],
                ['Confidence:', f"{prediction_result['confidence']:.2%}"],
                ['Confidence Level:', recommendations['confidence_level']],
            ]
            result_table = Table(result_data, colWidths=[2*inch, 4*inch])
            result_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.lightblue),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 11),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ]))
            story.append(result_table)
            story.append(Spacer(1, 0.3*inch))
            
            # Model Scores
            story.append(Paragraph("Model Scores", styles['Heading2']))
            scores_data = [
                ['Model', 'Confidence Score'],
                ['Random Forest', f"{prediction_result['rf_confidence']:.2%}"],
                ['XGBoost', f"{prediction_result['xgb_confidence']:.2%}"],
                ['CatBoost', f"{prediction_result['cat_confidence']:.2%}"],
            ]
            scores_table = Table(scores_data, colWidths=[2.5*inch, 2.5*inch])
            scores_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey),
            ]))
            story.append(scores_table)
            story.append(Spacer(1, 0.3*inch))
            
            # Recommendations
            story.append(Paragraph("Recommendations", styles['Heading2']))
            for action in recommendations['actions']:
                story.append(Paragraph(f"• {action}", styles['Normal']))
            
            if 'alternative_classes' in recommendations and recommendations['alternative_classes']:
                story.append(Spacer(1, 0.2*inch))
                story.append(Paragraph("Alternative Classifications:", styles['Heading3']))
                for alt_class in recommendations['alternative_classes']:
                    story.append(Paragraph(f"• {alt_class}", styles['Normal']))
            
            doc.build(story)
            logger.info(f"PDF output saved: {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"Error generating PDF output: {str(e)}")
            return None
    
    def generate_docx_output(self, filename, prediction_result, recommendations, original_file):
        """Generate DOCX output"""
        try:
            logger.info("Generating DOCX output...")
            
            doc = Document()
            
            # Title
            title = doc.add_heading('Document Classification Report', 0)
            title.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
            
            # Document Info
            doc.add_heading('Document Information', level=2)
            info_table = doc.add_table(rows=3, cols=2)
            info_table.style = 'Light Grid Accent 1'
            info_table.cell(0, 0).text = 'Original File'
            info_table.cell(0, 1).text = str(original_file)
            info_table.cell(1, 0).text = 'Processing Time'
            info_table.cell(1, 1).text = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            info_table.cell(2, 0).text = 'Report Generated'
            info_table.cell(2, 1).text = 'Yes'
            
            doc.add_paragraph()
            
            # Classification Result
            doc.add_heading('Classification Result', level=2)
            result_table = doc.add_table(rows=4, cols=2)
            result_table.style = 'Light Grid Accent 1'
            result_table.cell(0, 0).text = 'Predicted Class'
            result_table.cell(0, 1).text = prediction_result['class_name']
            result_table.cell(1, 0).text = 'Confidence Score'
            result_table.cell(1, 1).text = f"{prediction_result['confidence']:.2%}"
            result_table.cell(2, 0).text = 'Confidence Level'
            result_table.cell(2, 1).text = recommendations['confidence_level']
            result_table.cell(3, 0).text = 'Recommendation Status'
            status = 'APPROVED' if recommendations['confidence_level'] == 'HIGH' else 'REVIEW REQUIRED'
            result_table.cell(3, 1).text = status
            
            doc.add_paragraph()
            
            # Model Scores
            doc.add_heading('Model Scores', level=2)
            scores_table = doc.add_table(rows=4, cols=2)
            scores_table.style = 'Light Grid Accent 1'
            scores_table.cell(0, 0).text = 'Random Forest'
            scores_table.cell(0, 1).text = f"{prediction_result['rf_confidence']:.2%}"
            scores_table.cell(1, 0).text = 'XGBoost'
            scores_table.cell(1, 1).text = f"{prediction_result['xgb_confidence']:.2%}"
            scores_table.cell(2, 0).text = 'CatBoost'
            scores_table.cell(2, 1).text = f"{prediction_result['cat_confidence']:.2%}"
            scores_table.cell(3, 0).text = 'Ensemble Average'
            scores_table.cell(3, 1).text = f"{prediction_result['confidence']:.2%}"
            
            doc.add_paragraph()
            
            # Recommendations
            doc.add_heading('Recommendations', level=2)
            for action in recommendations['actions']:
                p = doc.add_paragraph(action, style='List Bullet')
            
            if 'alternative_classes' in recommendations and recommendations['alternative_classes']:
                doc.add_paragraph()
                doc.add_heading('Alternative Classifications', level=3)
                for alt_class in recommendations['alternative_classes']:
                    doc.add_paragraph(alt_class, style='List Bullet')
            
            output_path = self.output_dir / f"{filename}_report.docx"
            doc.save(str(output_path))
            logger.info(f"DOCX output saved: {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"Error generating DOCX output: {str(e)}")
            return None
    
    def generate_output(self, filename, prediction_result, recommendations, original_file, formats=['pdf', 'json']):
        """Generate output in specified formats"""
        try:
            logger.info(f"Generating output in formats: {formats}")
            
            outputs = {}
            
            if 'json' in formats:
                json_path = self.generate_json_output(filename, prediction_result, recommendations, original_file)
                if json_path:
                    outputs['json'] = json_path
            
            if 'pdf' in formats:
                pdf_path = self.generate_pdf_output(filename, prediction_result, recommendations, original_file)
                if pdf_path:
                    outputs['pdf'] = pdf_path
            
            if 'docx' in formats:
                docx_path = self.generate_docx_output(filename, prediction_result, recommendations, original_file)
                if docx_path:
                    outputs['docx'] = docx_path
            
            logger.info(f"Output generation completed. Generated formats: {list(outputs.keys())}")
            return outputs
        except Exception as e:
            logger.error(f"Error generating outputs: {str(e)}")
            return None
