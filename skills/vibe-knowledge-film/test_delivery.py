"""用损坏的样例副本验证交付诊断，不改动教学原件。"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE / "scripts"))
from check_film import run


class DeliveryTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name) / "film-project"
        shutil.copytree(PACKAGE / "assets/example-project", self.project,
                        ignore=shutil.ignore_patterns("out"))

    def test_missing_voice(self) -> None:
        for mode, state in [(None, None), ("no-voice", None), ("voice", False)]:
            findings = {f.check: f for f in run(self.project, mode).findings}
            self.assertIs(findings["旁白对齐"].ok, state)
            if mode:
                self.assertFalse(findings["交付文件"].ok)

    def test_short_storyboard_row(self) -> None:
        path = self.project / "plan/storyboard.md"
        rows = path.read_text().splitlines()
        index = next(i for i, row in enumerate(rows) if row.startswith("| 1 |"))
        rows[index] = rows[index].rsplit("|", 2)[0] + "|"
        path.write_text("\n".join(rows))
        self.assertIn("第 1 镜", run(self.project).failed[0].detail)

    def test_long_voice(self) -> None:
        cues = json.loads((self.project / "plan/subtitles.json").read_text())["cues"]
        i = next(i for i, cue in enumerate(cues) if cue.get("kind") == "line")
        cue = cues[i]
        folder = self.project / "out/voice"
        folder.mkdir(parents=True)
        filename = f"{i:02d}.wav"
        with wave.open(str(folder / filename), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(bytes(8000 * 2 * 8))
        row = dict(index=i, text=cue["text"], hold=cue["hold"], start=cue["t"],
                   duration=8, speed=5, file=filename)
        (folder / "manifest.json").write_text(json.dumps({"lines": [row]}))
        self.assertIn("语音时长", run(self.project).failed[0].detail)

    def test_scene_overruns(self) -> None:
        path = self.project / "plan/timeline.json"
        data = json.loads(path.read_text())
        data["scenes"][-1]["t1"] += 1
        path.write_text(json.dumps(data))
        self.assertIn("场景铺满", {f.check for f in run(self.project).failed})


if __name__ == "__main__":
    unittest.main()
