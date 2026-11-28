"""Test Flask API endpoints"""
import sys
import json
import pytest
sys.path.insert(0, '.')

from backend.app import app
from shared.final_config import FINAL_MODEL_CONFIG
from shared.lexicon import LEXICON


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as c:
        yield c


def test_health_endpoint(client):
    resp = client.get('/api/v1/health')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get('status') == 'healthy'


def test_config_endpoint(client):
    resp = client.get('/api/v1/config')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get('success') is True
    assert data.get('split', {}).get('train_size') == 0.80
    assert data.get('split', {}).get('test_size') == 0.20
    assert data['svm'] == FINAL_MODEL_CONFIG['svm']
    assert data['neutral_threshold'] == data['initial_label_threshold'] == 0.0


def test_preprocess_endpoint(client):
    test_payload = json.dumps({'texts': ['Aplikasi bagus sekali', 'Error crash lag']})
    resp = client.post('/api/v1/preprocess',
                       data=test_payload,
                       content_type='application/json')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get('success') is True
    assert len(data.get('results', [])) == 2


def test_label_endpoint(client):
    test_payload = json.dumps({'texts': ['bagus sekali', 'error crash lag', 'netral text']})
    resp = client.post('/api/v1/label',
                       data=test_payload,
                       content_type='application/json')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get('success') is True
    assert len(data.get('results', [])) == 3


def test_label_endpoint_uses_zero_threshold_for_the_raw_score(client, monkeypatch):
    monkeypatch.setitem(LEXICON._single_weights, 'kataujibatas', -0.5)
    result = client.post('/api/v1/label', json={'texts': ['kataujibatas']}).get_json()['results'][0]
    assert result['sentiment_score'] == -0.5
    assert result['sentiment_label'] == 'Negatif'


def test_stats_endpoint(client):
    resp = client.get('/api/v1/stats')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get('success') is True


def test_model_stats_endpoint(client):
    resp = client.get('/api/v1/model/stats')
    assert resp.status_code == 200
    stats = resp.get_json()['stats']
    assert stats['model_loaded']
    assert 0 <= stats['f1_macro'] <= 1


def test_aspects_endpoint(client):
    test_payload = json.dumps({'texts': ['Aplikasi bagus tapi error login']})
    resp = client.post('/api/v1/aspects',
                       data=test_payload,
                       content_type='application/json')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get('success') is True
    assert len(data.get('results', [])) > 0
