"""用固定台账和累加结果核对两期变化，并确认错误输入能定位。"""
from __future__ import annotations

import json
import unittest

from .__main__ import HERE, finance, trace


class LessonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = json.loads((HERE / "periods.json").read_text())

    def test_second_period(self) -> None:
        for row, expectation in zip(self.rows, ("增加了20万元", "减少了10万元"), strict=True):
            _, cues, _, data = finance(row)
            self.assertIn(expectation, cues[4])
            self.assertEqual(data["current"], row["current"])

    def test_missing_and_mismatched_unit(self) -> None:
        missing = dict(self.rows[0])
        del missing["current"]
        for row, reason in [(missing, "current"), (dict(self.rows[0], unit="元"), "单位")]:
            with self.assertRaisesRegex(ValueError, reason):
                finance(row)

    def test_trace(self) -> None:
        for values, expected in [([2, 5, 1], [2, 7, 8]), ([0, 3, 0], [0, 3, 3])]:
            _, _, _, data = trace(values)
            self.assertEqual([s["after"] for s in data["steps"]], expected)


if __name__ == "__main__":
    unittest.main()
