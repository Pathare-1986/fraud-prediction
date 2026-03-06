"""
Tests for image dataset audit.
"""

import pytest
import tempfile
import os
import pandas as pd
import numpy as np
from PIL import Image

from biai_fraud.vision.image_audit import ImageAuditor


class TestImageAuditor:
    def test_audit_basic(self):
        """Test audit on images_labels.csv and images_dataset/"""
        auditor = ImageAuditor('images_labels.csv', 'images_dataset')
        results = auditor.audit()
        
        # Check structure
        assert 'csv_stats' in results
        assert 'file_existence' in results
        assert 'file_corruption' in results
        assert 'class_imbalance' in results
        assert 'summary' in results
        
        # CSV stats
        assert results['csv_stats']['total_rows'] == 8079
        assert results['csv_stats']['label_0_count'] == 7614
        assert results['csv_stats']['label_1_count'] == 465
        
        # Imbalance
        assert results['csv_stats']['imbalance_ratio'] > 16
        
    def test_file_existence_no_missing(self):
        """Verify no missing files."""
        auditor = ImageAuditor('images_labels.csv', 'images_dataset')
        results = auditor.audit()
        
        assert results['file_existence']['csv_files_exist'], "CSV files should all exist"
        assert results['file_existence']['total_missing'] == 0, "No missing files expected"
        
    def test_no_corruption(self):
        """Verify all images are readable."""
        auditor = ImageAuditor('images_labels.csv', 'images_dataset')
        results = auditor.audit()
        
        assert results['file_corruption']['all_readable'], "All images should be readable"
        assert results['file_corruption']['total_corrupt'] == 0, "No corrupt files expected"
        
    def test_resolution_info(self):
        """Check resolution consistency."""
        auditor = ImageAuditor('images_labels.csv', 'images_dataset')
        results = auditor.audit()
        
        assert 'unique_resolutions' in results['image_resolution']
        assert 'most_common' in results['image_resolution']
        assert results['image_resolution']['unique_resolutions'] > 0
        
    def test_audit_report_generation(self):
        """Test report string generation."""
        auditor = ImageAuditor('images_labels.csv', 'images_dataset')
        auditor.audit()
        report = auditor.report()
        
        assert 'IMAGE DATASET AUDIT REPORT' in report
        assert 'CSV STATISTICS' in report
        assert '8079' in report
        assert 'READY FOR TRAINING' not in report.lower() or auditor.audit_results['summary']['ready_for_training']
        
    def test_class_imbalance_detection(self):
        """Test imbalance severity classification."""
        auditor = ImageAuditor('images_labels.csv', 'images_dataset')
        results = auditor.audit()
        
        imb = results['class_imbalance']
        assert imb['class_0_count'] > 0
        assert imb['class_1_count'] > 0
        assert imb['severity'] in ['Acceptable', 'Moderate', 'Severe']
        assert imb['severity'] == 'Severe'  # 16:1 ratio


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
