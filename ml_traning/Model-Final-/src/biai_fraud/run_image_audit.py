"""
Simple script to run and display image audit report.
"""

from biai_fraud.vision.image_audit import ImageAuditor

if __name__ == '__main__':
    auditor = ImageAuditor('images_labels.csv', 'images_dataset')
    results = auditor.audit()
    print(auditor.report())
    print("\nReady for next step?" , results['summary']['ready_for_training'])
