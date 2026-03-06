"""
Image dataset audit for fraud detection.

Validates:
- Missing files
- Corrupt/unreadable images
- Resolution consistency
- Duplicate images (MD5)
- Class imbalance
- File size anomalies
"""

import os
import pandas as pd
import numpy as np
import hashlib
import logging
from pathlib import Path
from PIL import Image
from typing import Dict, List, Tuple
from collections import Counter

logger = logging.getLogger(__name__)


class ImageAuditor:
    """Comprehensive image dataset audit."""

    def __init__(self, csv_path: str, img_dir: str):
        """
        Initialize auditor.

        Parameters
        ----------
        csv_path : str
            Path to images_labels.csv
        img_dir : str
            Path to images_dataset directory
        """
        self.csv_path = csv_path
        self.img_dir = img_dir
        self.df = pd.read_csv(csv_path)
        self.audit_results = {}

    def audit(self) -> Dict:
        """Run full audit and return findings."""
        logger.info("Starting image dataset audit...")

        self.audit_results = {
            'csv_stats': self._csv_stats(),
            'file_existence': self._check_file_existence(),
            'file_corruption': self._check_corruption(),
            'image_resolution': self._check_resolution(),
            'duplicates': self._check_duplicates(),
            'file_sizes': self._check_file_sizes(),
            'class_imbalance': self._check_imbalance(),
            'summary': {}
        }

        self._generate_summary()
        return self.audit_results

    def _csv_stats(self) -> Dict:
        """Basic CSV statistics."""
        return {
            'total_rows': len(self.df),
            'columns': list(self.df.columns),
            'label_0_count': (self.df['label'] == 0).sum(),
            'label_1_count': (self.df['label'] == 1).sum(),
            'imbalance_ratio': (self.df['label'] == 0).sum() / (self.df['label'] == 1).sum()
        }

    def _check_file_existence(self) -> Dict:
        """Check if all CSV filenames exist in directory."""
        missing = []
        for idx, row in self.df.iterrows():
            fname = row['filename']
            fpath = os.path.join(self.img_dir, fname)
            if not os.path.exists(fpath):
                missing.append({'row': idx, 'filename': fname})

        orphan = []
        for f in os.listdir(self.img_dir):
            if f.endswith('.jpg'):
                if f not in self.df['filename'].values:
                    orphan.append(f)

        return {
            'csv_files_exist': len(missing) == 0,
            'missing_files': missing,
            'orphan_files': orphan,
            'total_missing': len(missing),
            'total_orphan': len(orphan)
        }

    def _check_corruption(self) -> Dict:
        """Check for corrupt/unreadable images."""
        corrupt = []
        for idx, row in self.df.iterrows():
            fname = row['filename']
            fpath = os.path.join(self.img_dir, fname)
            if not os.path.exists(fpath):
                continue
            try:
                img = Image.open(fpath)
                img.verify()
            except Exception as e:
                corrupt.append({
                    'row': idx,
                    'filename': fname,
                    'error': str(e)
                })

        return {
            'all_readable': len(corrupt) == 0,
            'corrupt_files': corrupt,
            'total_corrupt': len(corrupt)
        }

    def _check_resolution(self) -> Dict:
        """Check image resolution consistency."""
        resolutions = {}
        for idx, row in self.df.iterrows():
            fname = row['filename']
            fpath = os.path.join(self.img_dir, fname)
            if not os.path.exists(fpath):
                continue
            try:
                img = Image.open(fpath)
                res = img.size
                if res not in resolutions:
                    resolutions[res] = 0
                resolutions[res] += 1
            except:
                pass

        return {
            'unique_resolutions': len(resolutions),
            'resolution_counts': dict(sorted(resolutions.items(), key=lambda x: x[1], reverse=True)),
            'most_common': max(resolutions.items(), key=lambda x: x[1])[0] if resolutions else None,
            'inconsistency': len(resolutions) > 1
        }

    def _check_duplicates(self) -> Dict:
        """Check for duplicate images via SHA256 hash."""
        hashes = {}
        duplicates = []
        for idx, row in self.df.iterrows():
            fname = row['filename']
            fpath = os.path.join(self.img_dir, fname)
            if not os.path.exists(fpath):
                continue
            try:
                with open(fpath, 'rb') as f:
                    h = hashlib.sha256(f.read()).hexdigest()
                if h in hashes:
                    duplicates.append({
                        'file1': hashes[h]['filename'],
                        'file2': fname,
                        'hash': h
                    })
                else:
                    hashes[h] = {'filename': fname, 'row': idx}
            except:
                pass

        return {
            'unique_images': len(hashes),
            'duplicates_found': len(duplicates),
            'duplicate_pairs': duplicates[:5]  # Show first 5
        }

    def _check_file_sizes(self) -> Dict:
        """Check file size statistics."""
        sizes = []
        for idx, row in self.df.iterrows():
            fname = row['filename']
            fpath = os.path.join(self.img_dir, fname)
            if os.path.exists(fpath):
                size_mb = os.path.getsize(fpath) / (1024 * 1024)
                sizes.append(size_mb)

        if sizes:
            return {
                'mean_size_mb': float(np.mean(sizes)),
                'median_size_mb': float(np.median(sizes)),
                'min_size_mb': float(np.min(sizes)),
                'max_size_mb': float(np.max(sizes)),
                'std_size_mb': float(np.std(sizes))
            }
        return {}

    def _check_imbalance(self) -> Dict:
        """Assess class imbalance."""
        counts = self.df['label'].value_counts().to_dict()
        total = len(self.df)
        return {
            'class_0_count': counts.get(0, 0),
            'class_1_count': counts.get(1, 0),
            'class_0_pct': round(100 * counts.get(0, 0) / total, 2),
            'class_1_pct': round(100 * counts.get(1, 0) / total, 2),
            'imbalance_ratio': counts.get(0, 1) / counts.get(1, 1) if counts.get(1, 0) > 0 else float('inf'),
            'severity': 'Severe' if counts.get(0, 1) / counts.get(1, 1) > 10 else 'Moderate' if counts.get(0, 1) / counts.get(1, 1) > 5 else 'Acceptable'
        }

    def _generate_summary(self):
        """Generate executive summary."""
        health_checks = []

        if self.audit_results['file_existence']['total_missing'] == 0:
            health_checks.append('✓ All files present')
        else:
            health_checks.append(f"✗ {self.audit_results['file_existence']['total_missing']} missing files")

        if self.audit_results['file_corruption']['total_corrupt'] == 0:
            health_checks.append('✓ No corrupt files')
        else:
            health_checks.append(f"✗ {self.audit_results['file_corruption']['total_corrupt']} corrupt files")

        if not self.audit_results['image_resolution']['inconsistency']:
            health_checks.append('✓ Consistent resolution')
        else:
            health_checks.append(f"✗ {self.audit_results['image_resolution']['unique_resolutions']} different resolutions")

        if self.audit_results['duplicates']['duplicates_found'] == 0:
            health_checks.append('✓ No duplicates')
        else:
            health_checks.append(f"⚠ {self.audit_results['duplicates']['duplicates_found']} duplicate pairs")

        self.audit_results['summary'] = {
            'status': 'Pass' if all('✓' in check for check in health_checks) else 'Warnings',
            'health_checks': health_checks,
            'ready_for_training': self.audit_results['file_existence']['total_missing'] == 0 and self.audit_results['file_corruption']['total_corrupt'] == 0
        }

    def report(self) -> str:
        """Return formatted audit report."""
        if not self.audit_results:
            raise ValueError("Run audit() first")

        lines = [
            "=" * 70,
            "IMAGE DATASET AUDIT REPORT",
            "=" * 70,
            "",
            "CSV STATISTICS:",
            f"  Total images: {self.audit_results['csv_stats']['total_rows']}",
            f"  Label 0 (non-fraud): {self.audit_results['csv_stats']['label_0_count']}",
            f"  Label 1 (fraud): {self.audit_results['csv_stats']['label_1_count']}",
            f"  Imbalance ratio: {self.audit_results['csv_stats']['imbalance_ratio']:.2f}:1",
            "",
            "FILE EXISTENCE:",
            f"  All files exist: {self.audit_results['file_existence']['csv_files_exist']}",
            f"  Missing files: {self.audit_results['file_existence']['total_missing']}",
            f"  Orphan files: {self.audit_results['file_existence']['total_orphan']}",
            "",
            "CORRUPTION CHECK:",
            f"  All readable: {self.audit_results['file_corruption']['all_readable']}",
            f"  Corrupt files: {self.audit_results['file_corruption']['total_corrupt']}",
            "",
            "RESOLUTION:",
            f"  Unique resolutions: {self.audit_results['image_resolution']['unique_resolutions']}",
            f"  Most common: {self.audit_results['image_resolution']['most_common']}",
            f"  Inconsistency: {self.audit_results['image_resolution']['inconsistency']}",
            "",
            "DUPLICATES:",
            f"  Unique images: {self.audit_results['duplicates']['unique_images']}",
            f"  Duplicate pairs: {self.audit_results['duplicates']['duplicates_found']}",
            "",
            "FILE SIZES:",
            f"  Mean: {self.audit_results['file_sizes'].get('mean_size_mb', 0):.3f} MB",
            f"  Median: {self.audit_results['file_sizes'].get('median_size_mb', 0):.3f} MB",
            f"  Std Dev: {self.audit_results['file_sizes'].get('std_size_mb', 0):.3f} MB",
            "",
            "CLASS IMBALANCE:",
            f"  Class 0: {self.audit_results['class_imbalance']['class_0_count']} ({self.audit_results['class_imbalance']['class_0_pct']}%)",
            f"  Class 1: {self.audit_results['class_imbalance']['class_1_count']} ({self.audit_results['class_imbalance']['class_1_pct']}%)",
            f"  Severity: {self.audit_results['class_imbalance']['severity']}",
            "",
            "SUMMARY:",
            f"  Status: {self.audit_results['summary']['status']}",
            f"  Ready for training: {self.audit_results['summary']['ready_for_training']}",
        ]
        for check in self.audit_results['summary']['health_checks']:
            lines.append(f"  {check}")

        lines.append("=" * 70)
        return "\n".join(lines)
