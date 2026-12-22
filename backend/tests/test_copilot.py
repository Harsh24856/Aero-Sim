"""copilot.py: trends, context, local answers and the Groq grounding check (no main import).

Run from backend/:  .venv/bin/python -m unittest tests.test_copilot -v
"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copilot  # noqa: E402

LIMITS = {"cht_limit_c": 135.0, "egt_limit_c": 950.0, "oil_temp_limit_c": 130.0, "oil_press_min_bar": 0.8}
AI = {"status": "ok", "faults_present": ["oil_pump_degradation"],
      "fault_modes": {"oil_pump_degradation": {"present": True, "severity": 0.4}}}


def feed():
    copilot._buf.clear()
    for t in range(0, 2401, 60):
        copilot.record({"sample_new": True, "time": t, "oil_pressure": 2.56 - 0.46 * t / 2400, "oil_temp": 90,
                        "cht": 100, "egt": 700, "engine_rpm": 5000, "fuel_flow": 20})


def fake_groq(text=None, boom=False):
    def create(**kw):
        if boom:
            raise TimeoutError("groq down")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class CopilotTest(unittest.TestCase):
    def setUp(self):
        feed()
        self.addCleanup(setattr, copilot, "_client", copilot._client)
        copilot._client = None
        self.tele = {"oil_pressure": 2.10, "oil_temp": 90, "cht": 100, "egt": 700, "engine_rpm": 5000, "fuel_flow": 20}
        self.ctx = copilot.build_context(self.tele, AI, None, LIMITS, None)

    def test_trend_pct(self):
        t = copilot.trend("oil_pressure", 40)
        self.assertAlmostEqual(t["pct_change"], -18.0, delta=0.1)
        self.assertEqual(t["minutes"], 40)

    def test_trend_needs_two_samples(self):
        copilot._buf.clear()
        self.assertIsNone(copilot.trend("oil_pressure", 10))

    def test_record_ignores_repeats(self):
        n = len(copilot._buf)
        copilot.record({"sample_new": False, "time": 9999, "oil_pressure": 1})
        self.assertEqual(len(copilot._buf), n)

    def test_context_has_limits_and_ai(self):
        s = str(self.ctx)
        self.assertIn("oil_pump_degradation", s)
        self.assertIn("0.4", s)
        for k in LIMITS:
            self.assertIn(k, self.ctx["limits"])

    def test_oil_floor_is_piecewise(self):
        lim = {**LIMITS, "oil_press_min_bar": 2.0, "oil_press_min_low_bar": 0.8, "oil_press_split_rpm": 3000}
        low = copilot.build_context({"oil_pressure": 1.6, "engine_rpm": 2000}, None, None, lim, None)
        self.assertEqual(low["margins_to_limit"]["oil_pressure"], 0.8)
        high = copilot.build_context({"oil_pressure": 1.6, "engine_rpm": 5000}, None, None, lim, None)
        self.assertEqual(high["margins_to_limit"]["oil_pressure"], -0.4)

    def test_local_answer_cites_numbers(self):
        r = copilot.ask("why is oil pressure dropping?", self.ctx)
        self.assertEqual(r["source"], "local")
        for s in ("2.1 bar", "18%", "oil_pump_degradation"):
            self.assertIn(s, r["answer"])

    def test_groq_failure_falls_back(self):
        copilot._client = fake_groq(boom=True)
        self.assertEqual(copilot.ask("why is oil pressure dropping?", self.ctx)["source"], "local")

    def test_groq_grounded_answer_used(self):
        copilot._client = fake_groq("Oil pressure is 2.1 bar, down 18% in 40 minutes. Reduce power.")
        self.assertEqual(copilot.ask("why is oil pressure dropping?", self.ctx)["source"], "groq")

    def test_no_telemetry(self):
        r = copilot.ask("can I fly today?", copilot.build_context(None, None, None, LIMITS, None))
        self.assertEqual(r["source"], "local")
        self.assertIn("no live data", r["answer"].lower())

    def test_grounding_check(self):
        copilot._client = fake_groq("Oil pressure is 7.7 bar.")
        r = copilot.ask("why is oil pressure dropping?", self.ctx)
        self.assertEqual(r["source"], "local")
        self.assertNotIn("7.7", r["answer"])

    def test_question_numbers_are_allowed(self):
        copilot._client = fake_groq("Over 55 minutes it is 2.1 bar.")
        self.assertEqual(copilot.ask("what happened in 55 minutes?", self.ctx)["source"], "groq")


if __name__ == "__main__":
    unittest.main()
