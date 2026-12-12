"""
Unit & Integration Tests for GraphShield aiohttp Backend Server
"""

import sys
import os
import unittest
import json

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from graphshield.backend.server import (
    handle_health,
    handle_get_models,
    handle_select_model,
    handle_metrics_comparison,
    handle_predict,
    handle_explain,
    handle_get_alerts,
    handle_get_topology,
    handle_get_datasets_sample,
    handle_get_pipeline,
    handle_generate_sar,
    handle_serve_index,
    create_app
)


class MockRequest:
    """Zero-overhead mock request for testing aiohttp route handlers."""
    def __init__(self, method="GET", path="/", data=None, match_info=None):
        self.method = method
        self.path = path
        self._data = data or {}
        self.match_info = match_info or {}

    async def json(self):
        return self._data


def run_coro(coro):
    """Drive a coroutine to completion synchronously without creating IOCP loop handles."""
    try:
        coro.send(None)
    except StopIteration as e:
        return e.value
    # If it awaits an inner coro (like request.json())
    try:
        coro.send(None)
    except StopIteration as e:
        return e.value
    raise RuntimeError("Coroutine did not finish within 2 steps")


class TestBackendServer(unittest.TestCase):

    def test_app_creation(self):
        app = create_app()
        self.assertIsNotNone(app)
        self.assertGreater(len(app.router.routes()), 10)

    def test_health_endpoint(self):
        res = run_coro(handle_health(MockRequest("GET", "/health")))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertEqual(data["status"], "healthy")
        self.assertIn("torch_runtime", data)
        self.assertIn("active_model", data)

    def test_get_models_endpoint(self):
        res = run_coro(handle_get_models(MockRequest("GET", "/v1/models")))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIn("catalog", data)
        self.assertEqual(len(data["catalog"]), 3)

    def test_select_model_endpoint(self):
        req = MockRequest("POST", "/v1/models/select", data={"key": "gradient_boosting"})
        res = run_coro(handle_select_model(req))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["active_model_key"], "gradient_boosting")

    def test_metrics_comparison_endpoint(self):
        res = run_coro(handle_metrics_comparison(MockRequest("GET", "/v1/metrics/comparison")))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertTrue("models" in data or "summary" in data)

    def test_predict_endpoint(self):
        payload = {
            "edges": [
                {"source": "MULE_A", "target": "MULE_B", "amount": 100.0},
                {"source": "MULE_B", "target": "EXCHANGE", "amount": 95.0}
            ]
        }
        req = MockRequest("POST", "/v1/predict", data=payload)
        res = run_coro(handle_predict(req))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 2)
        self.assertIn("risk", data[0])
        self.assertIn("classification", data[0])

    def test_explain_endpoint(self):
        req = MockRequest("POST", "/v1/explain", data={"node_id": "NODE_MIXER_01"})
        res = run_coro(handle_explain(req))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertEqual(data["node_id"], "NODE_MIXER_01")
        self.assertIn("features", data)
        self.assertIn("ego_subgraph", data)

    def test_alerts_endpoint(self):
        res = run_coro(handle_get_alerts(MockRequest("GET", "/v1/alerts")))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIsInstance(data, list)
        self.assertGreater(len(data), 0)

    def test_topology_endpoint(self):
        res = run_coro(handle_get_topology(MockRequest("GET", "/v1/graph/topology")))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIn("nodes", data)
        self.assertIn("edges", data)

    def test_datasets_sample_endpoint(self):
        res = run_coro(handle_get_datasets_sample(MockRequest("GET", "/v1/datasets/sample")))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIn("datasets", data)

    def test_pipeline_endpoint(self):
        res = run_coro(handle_get_pipeline(MockRequest("GET", "/v1/pipeline")))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIn("stages", data)
        self.assertEqual(len(data["stages"]), 6)
        self.assertEqual(data["stages"][0]["name"], "Financial Transaction Datasets")
        self.assertEqual(data["stages"][5]["name"], "Web Dashboard and Visualization")

    def test_generate_sar_endpoint(self):
        req = MockRequest("POST", "/v1/audit/sar", data={"account": "NODE_MIXER_01", "risk": 0.96})
        res = run_coro(handle_generate_sar(req))
        self.assertEqual(res.status, 200)
        data = json.loads(res.body.decode("utf-8"))
        self.assertIn("report_id", data)
        self.assertIn("narrative", data)

    def test_serve_index_endpoint(self):
        res = run_coro(handle_serve_index(MockRequest("GET", "/")))
        self.assertEqual(res.status, 200)
        self.assertIn("GraphShield", res.text)


if __name__ == "__main__":
    unittest.main()
