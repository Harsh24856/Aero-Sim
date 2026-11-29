"""POST /copilot through FastAPI's TestClient (own process: main reads the physics version once).

Run from backend/:  .venv/bin/python -m unittest tests.test_copilot_api_v5
"""
import os
import sys
import time
import unittest

os.environ["AERO_PHYSICS_VERSION"] = "v5"
os.environ.pop("GROQ_API_KEY", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx                                     # noqa: E402
from fastapi.testclient import TestClient        # noqa: E402

import main                                      # noqa: E402

if main.PHYSICS_VERSION != os.environ["AERO_PHYSICS_VERSION"]:
    raise ImportError(f"main is already loaded as physics {main.PHYSICS_VERSION}, this module needs "
                      f"{os.environ['AERO_PHYSICS_VERSION']} - run it in its own process (scripts/test_all.sh)")

ENGINES = ["Rotax_914_ULF", "Rotax_912_ULS", "Rotax_915_iS", "Rotax_916_iS"]


def fake_ai(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/health":
        return httpx.Response(200, json={"status": "alive", "model_version": "v5", "available_engines": ENGINES,
                                         "placeholder_engines": ENGINES[1:]})
    if request.url.path == "/step":
        return httpx.Response(200, json={"status": "warming_up", "steps_collected": 1, "steps_needed": 128})
    return httpx.Response(200, json={"status": "ok"})


class CopilotApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import copilot
        copilot._client = None      # load_dotenv() in copilot may have re-read a real GROQ_API_KEY
        main.ai_client = httpx.AsyncClient(transport=httpx.MockTransport(fake_ai))
        cls.client = TestClient(main.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.post("/stop", json={"final": True})
        cls.client.__exit__(None, None, None)

    def setUp(self):
        self.client.post("/stop", json={"final": True})

    def test_before_flight(self):
        r = self.client.post("/copilot", json={"question": "can I fly today?"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["source"], "local")

    def test_empty_question(self):
        self.assertEqual(self.client.post("/copilot", json={"question": ""}).status_code, 422)

    def test_context_has_telemetry(self):
        self.client.post("/start", json={})
        for _ in range(100):
            time.sleep(0.1)
            r = self.client.post("/copilot", json={"question": "how is oil pressure?"})
            if "engine_rpm" in (r.json()["context"].get("telemetry") or {}):
                break
        body = r.json()
        self.assertEqual(r.status_code, 200)
        self.assertIn("engine_rpm", body["context"]["telemetry"])
        self.assertEqual(body["source"], "local")
        self.assertIn("cht_limit_c", body["context"]["limits"])

    def test_stale_forecast_is_left_out(self):
        self.client.post("/start", json={})
        for _ in range(100):
            time.sleep(0.1)
            if main.state["last_good_telemetry"]:
                break
        now = main.state["last_good_telemetry"]["time"]
        main.state["last_forecast"] = {"horizon_s": 1200, "recommended_throttle": None, "lines": ["Land now."]}
        main.state["last_forecast_t"] = now
        ctx = self.client.post("/copilot", json={"question": "what now?"}).json()["context"]
        self.assertIn("forecast", ctx)
        main.state["last_forecast_t"] = now - 100
        ctx = self.client.post("/copilot", json={"question": "what now?"}).json()["context"]
        self.assertNotIn("forecast", ctx)


if __name__ == "__main__":
    unittest.main()
