"""
Batch processing script - Process multiple documents at once

Usage:
    python batch_process.py --input-dir ./documents --output-format pdf,json
"""

import click
import sys
from pathlib import Path
from app import DocumentClassificationSystem
from utils.logger import Logger

logger = Logger().logger

@click.command()
@click.option('--input-dir', '-i', required=True, type=click.Path(exists=True),
              help='Directory containing documents to process')
@click.option('--output-format', '-o', default='pdf,json',
              help='Output formats (comma-separated): pdf,docx,json')
@click.option('--recursive', '-r', is_flag=True, 
              help='Process subdirectories recursively')
def batch_process(input_dir, output_format, recursive):
    """
    Batch Process Documents
    
    Process multiple documents in a directory with a single command.
    """
    try:
        logger.info(f"Starting batch processing from {input_dir}")
        
        # Parse output formats
        formats = [fmt.strip().lower() for fmt in output_format.split(',')]
        valid_formats = ['pdf', 'docx', 'json']
        formats = [f for f in formats if f in valid_formats]
        
        if not formats:
            logger.error(f"Invalid output formats. Valid formats: {valid_formats}")
            sys.exit(1)
        
        # Find documents
        input_path = Path(input_dir)
        supported_extensions = {'.pdf', '.ppt', '.pptx', '.png', '.jpg', '.jpeg', '.bmp', '.gif'}
        
        if recursive:
            documents = [f for f in input_path.rglob('*') 
                        if f.is_file() and f.suffix.lower() in supported_extensions]
        else:
            documents = [f for f in input_path.iterdir() 
                        if f.is_file() and f.suffix.lower() in supported_extensions]
        
        if not documents:
            logger.warning(f"No supported documents found in {input_dir}")
            sys.exit(1)
        
        logger.info(f"Found {len(documents)} documents to process")
        
        # Initialize system
        system = DocumentClassificationSystem()
        
        # Process documents
        results = []
        successful = 0
        failed = 0
        
        print("\n" + "="*70)
        print("BATCH PROCESSING DOCUMENTS")
        print("="*70)
        
        for idx, doc_path in enumerate(documents, 1):
            print(f"\n[{idx}/{len(documents)}] Processing: {doc_path.name}")
            
            result = system.process_document(str(doc_path), output_formats=formats)
            
            if result:
                results.append(result)
                successful += 1
                print(f"  ✓ Classification: {result['prediction']['class_name']}")
                print(f"  ✓ Confidence: {result['prediction']['confidence']:.2%}")
            else:
                failed += 1
                print(f"  ✗ Failed to process")
        
        # Print summary
        print("\n" + "="*70)
        print("BATCH PROCESSING SUMMARY")
        print("="*70)
        print(f"Total documents: {len(documents)}")
        print(f"Successfully processed: {successful}")
        print(f"Failed: {failed}")
        print(f"Output formats: {', '.join(formats).upper()}")
        print(f"Output directory: ./outputs/")
        print("="*70 + "\n")
        
        if successful > 0:
            sys.exit(0)
        else:
            sys.exit(1)
        
    except Exception as e:
        logger.error(f"Batch processing failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    batch_process()
