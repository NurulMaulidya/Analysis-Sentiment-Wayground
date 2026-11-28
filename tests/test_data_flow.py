"""Verify data flow consistency"""
import sys
sys.path.insert(0, '.')
import pandas as pd
from pathlib import Path
import json

from shared.dataset_io import read_dataset
from shared.final_config import FINAL_METADATA_PATH, FINAL_PIPELINE_PATH


def test_raw_data():
    raw = Path('data/02_data_akhir.csv')
    assert raw.exists(), f"File NOT FOUND: {raw}"
    df_raw = pd.read_csv(raw)
    assert len(df_raw) > 0, "Raw data is empty"


def test_pipeline_stages():
    stages = [
        ('stage1_scraped', 'data/pipeline_output/stage1_scraped.csv'),
        ('stage2_preprocessed', 'data/pipeline_output/stage2_preprocessed_new.csv'),
        ('stage3_final_labeled', 'data/pipeline_output/stage3_final_labeled.csv'),
        ('stage4_aspects', 'data/pipeline_output/stage4_aspects.csv'),
    ]
    for name, path in stages:
        p = Path(path)
        assert p.exists(), f"{name} file not found at {path}"
        df = read_dataset(p)
        assert len(df) > 0, f"{name} is empty"


def test_train_test_split():
    train = Path('data/pipeline_output/stage5_split/development.csv')
    test = Path('data/pipeline_output/stage5_split/holdout.csv')
    assert train.exists() and test.exists(), "Train or test split file not found"
    df_train = read_dataset(train)
    df_test = read_dataset(test)
    metadata = json.loads(train.with_name('split_metadata.json').read_text(encoding='utf-8'))
    assert len(df_train) == metadata['development_rows']
    assert len(df_test) == metadata['holdout_rows']
    combined = pd.concat([df_train, df_test], ignore_index=True)
    assert len(combined) == metadata['total_rows']
    assert combined['sentiment_label_final'].value_counts().to_dict() == metadata['label_distribution_total']


def test_model_metadata():
    assert FINAL_PIPELINE_PATH.exists(), "Model file not found"
    with FINAL_METADATA_PATH.open(encoding='utf-8') as f:
        m = json.load(f)
    assert 0 <= m['evaluation']['accuracy'] <= 1
    assert 0 <= m['evaluation']['f1_macro'] <= 1


if __name__ == '__main__':
    print('=== END-TO-END DATA FLOW VERIFICATION ===')
    test_raw_data()
    print('  [STEP 1] Raw Data: OK')
    test_pipeline_stages()
    print('  [STEP 2] Pipeline Stages: OK')
    test_train_test_split()
    print('  [STEP 3] Train/Test Split: OK')
    test_model_metadata()
    print('  [STEP 4] Trained Model & Metadata: OK')
    print('=== DATA FLOW VERIFICATION COMPLETE: ALL PASS ===')
