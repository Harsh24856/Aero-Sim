"""POST /forecast through FastAPI's TestClient (own process: main reads the physics version once).

Run from backend/:  .venv/bin/python -m unittest tests.test_forecast_api_v5
"""
import os
import sys
import time
import unittest

os.environ["AERO_PHYSICS_VERSION"] = "v5"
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


class ForecastApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        main.ai_client = httpx.AsyncClient(transport=httpx.MockTransport(fake_ai))
        cls.client = TestClient(main.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.post("/stop", json={"final": True})
        cls.client.__exit__(None, None, None)

    def setUp(self):
        self.client.post("/stop", json={"final": True})

    def test_forecast_needs_a_flight(self):
        self.assertEqual(self.client.post("/forecast", json={}).status_code, 409)

    def test_forecast_returns_options(self):
        self.assertEqual(self.client.post("/start", json={}).status_code, 200)
        for _ in range(50):
            if self.client.get("/state").json().get("running"):
                break
            time.sleep(0.1)
        r = self.client.post("/forecast", json={"horizon_s": 120})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertIn(len(body["options"]), (4, 5))
        self.assertTrue(body["lines"])

    def test_concurrent_forecast_is_refused(self):
        import asyncio
        self.client.post("/start", json={})
        for _ in range(50):
            if self.client.get("/state").json().get("running"):
                break
            time.sleep(0.1)
        asyncio.run(main._forecast_lock.acquire())
        try:
            r = self.client.post("/forecast", json={"horizon_s": 5})
        finally:
            main._forecast_lock.release()
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json(), {"detail": "forecast already running"})

    def test_v4_twin_is_refused(self):
        from twin_v4 import UAVEngineTwinV4
        old, running = main.twin, main.state["running"]
        try:
            main.twin, main.state["running"] = UAVEngineTwinV4(engine_model="Rotax_914_ULF", seed=1), True
            self.assertEqual(self.client.post("/forecast", json={}).status_code, 409)
        finally:
            main.twin, main.state["running"] = old, running

    def test_bad_horizon(self):
        for body in ({"horizon_s": 0}, {"horizon_s": 7200}, {"fuel_l": -1}):
            self.assertEqual(self.client.post("/forecast", json=body).status_code, 422, body)


if __name__ == "__main__":
    unittest.main()
