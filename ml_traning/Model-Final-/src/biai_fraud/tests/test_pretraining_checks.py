"""
Tests for pre-training validation checks.
"""

import pytest
import numpy as np
from biai_fraud.vision.pretraining_checks import PretrainingChecks


class TestPretrainingChecks:
    def test_all_checks_run(self):
        """Test that all checks execute without error."""
        checks = PretrainingChecks(
            csv_path='images_labels.csv',
            img_dir='images_dataset',
            seed=100
        )
        results = checks.run_all_checks()
        
        assert 'split_verification' in results
        assert 'visual_sanity' in results
        assert 'dataloader_smoke_test' in results
        assert 'class_weights' in results
        assert 'baseline_metrics' in results
        assert 'overfit_minibatch' in results

    def test_split_stratification(self):
        """Test that splits are properly stratified."""
        checks = PretrainingChecks(seed=100)
        checks.check_split_verification()
        
        results = checks.results['split_verification']
        for split in ['train', 'val', 'test']:
            assert results[split]['stratified'], f"{split} not stratified"
            assert results[split]['deviation'] <= 0.01, f"{split} deviation too high"

    def test_dataloader_works(self):
        """Test DataLoader produces correct tensor shapes."""
        checks = PretrainingChecks(seed=100)
        checks.check_split_verification()
        checks.check_dataloader_smoke_test()
        
        results = checks.results['dataloader_smoke_test']
        assert results['all_valid'], "DataLoader test failed"
        assert results['batches_processed'] >= 1

    def test_baseline_metrics_reasonable(self):
        """Test that baseline metrics are near random."""
        checks = PretrainingChecks(seed=100)
        checks.check_split_verification()
        checks.check_baseline_metrics()
        
        results = checks.results['baseline_metrics']
        roc_auc = results['roc_auc']
        
        # Should be close to 0.5 (random)
        assert 0.4 < roc_auc < 0.6, f"ROC-AUC {roc_auc} not near random baseline"

    def test_class_weights_computed(self):
        """Test that class weights are computed."""
        checks = PretrainingChecks(seed=100)
        checks.check_split_verification()
        checks.check_class_weights()
        
        results = checks.results['class_weights']
        assert 'train_pos_weight' in results
        assert results['train_pos_weight'] > 10  # Should be high due to imbalance


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
