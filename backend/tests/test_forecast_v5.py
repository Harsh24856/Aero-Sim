"""Future-fork forecast: runs a copy of the twin ahead and never touches the live one."""
import os
import re
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import forecast_v5                                # noqa: E402
import physics_v5 as P                            # noqa: E402
from twin_v4 import STATE_FIELDS                  # noqa: E402
from twin_v5 import UAVEngineTwinV5               # noqa: E402


def twin():
    return UAVEngineTwinV5(engine_model="Rotax_914_ULF", seed=1)


class ForecastTest(unittest.TestCase):
    def test_does_not_touch_live_twin(self):
        tw = twin()
        snap = lambda: ({f: getattr(tw.eng, f) for f in STATE_FIELDS}, list(tw.deg.faults), vars(tw.health).copy())
        before = snap()
        forecast_v5.forecast(tw, horizon_s=120)
        self.assertEqual(before, snap())

    def test_healthy_engine_no_breach(self):
        tw = twin()
        tw.throttle = 0.8     # not in the alternates, so all 5 options are distinct
        t0 = time.time()
        r = forecast_v5.forecast(tw)
        self.assertLess(time.time() - t0, 3.0)
        self.assertEqual(len(r["options"]), 5)
        self.assertTrue(all(o["breach"] is None for o in r["options"]))
        self.assertEqual(sum(o["is_current"] for o in r["options"]), 1)
        self.assertIsNotNone(r["recommended_throttle"])
        self.assertFalse(r["divert"])

    def severe(self):
        tw = twin()
        tw.throttle = 1.0
        tw.inject_fault("cooling_degradation", 1.0)
        return forecast_v5.forecast(tw)

    def test_severe_cooling_fault_breaches_at_high_throttle(self):
        r = self.severe()
        cur = next(o for o in r["options"] if o["is_current"])
        self.assertEqual(cur["breach"]["limit"], "cht")
        self.assertTrue(0 < cur["breach"]["t_s"] <= 1200)
        ok = [o["throttle"] for o in r["options"] if o["breach"] is None]
        self.assertEqual(r["recommended_throttle"], max(ok))
        self.assertIsNone(cur["range_km"])

    def test_lines_format(self):
        lines = self.severe()["lines"]
        self.assertRegex(lines[0], r"^At current throttle: CHT redline in \d+ min \d+ s\.$")
        self.assertTrue(any(re.match(r"^Reduce to \d+%: stays under limit, \d+ km of range left\.$", l) for l in lines))
        self.assertRegex(lines[-1], r"^Recommended: \d+% power(, divert to nearest field)?\.$")

    def test_options_start_from_snapshot_not_live_twin(self):
        tw = twin()
        snap = forecast_v5.snapshot(tw)
        a = forecast_v5.forecast_from(snap, horizon_s=30)
        tw.throttle = 0.3
        for _ in range(500):
            tw.step()
        b = forecast_v5.forecast_from(snap, horizon_s=30)
        self.assertEqual(a, b)

    def test_zero_fuel_flow_range_none(self):
        self.assertIsNone(forecast_v5._range_km(60, 0.05, 40))
        self.assertAlmostEqual(forecast_v5._range_km(60, 20, 50), 540.0)

    def test_divert_uses_effective_severity(self):
        tw = twin()
        tw.severity = {"cooling_degradation": 0.2}
        with mock.patch.object(UAVEngineTwinV5, "effective_severity", return_value={"cooling_degradation": 0.05}):
            self.assertFalse(forecast_v5.forecast(tw, horizon_s=5)["divert"])

    def test_no_safe_option(self):
        real = P.PistonEngineV5.margins
        def breach(self, out):
            return {**real(self, out), "cht": 0.0, "health_index": 0.0}
        with mock.patch.object(P.PistonEngineV5, "margins", breach):
            r = forecast_v5.forecast(twin(), horizon_s=5)
        self.assertIsNone(r["recommended_throttle"])
        self.assertTrue(r["divert"])
        self.assertEqual(r["lines"][-1], "Recommended: lowest power, land as soon as possible.")


if __name__ == "__main__":
    unittest.main()
