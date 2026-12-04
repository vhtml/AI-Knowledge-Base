"""用临时客户库验证客服正常操作、交付红线与模型协议。"""
from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from openai import APITimeoutError

from .backend.api import create_app
from .backend.assistant import live_draft
from .evaluate import evaluate


class DeliveryTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tickets.db"
        self.client = TestClient(create_app(self.path), headers={"Authorization": "Bearer demo-atlas"})

    def test_scope(self) -> None:
        self.assertEqual(self.client.get("/tickets", headers={"Authorization": ""}).status_code, 401)
        self.assertEqual(self.client.get("/tickets/B01").status_code, 404)
        self.assertEqual(self.client.post("/tickets/B01/draft", json={"mode":"offline"}).status_code, 404)
        self.assertEqual(self.client.post("/tickets/B01/review", json={"action":"confirm","text":"x","request_id":"x","revision":0}).status_code, 404)
        self.assertTrue(all(d["tenant"] == "atlas" for d in self.client.get("/documents").json()))

    def test_draft_edit_timeout_rollback(self) -> None:
        url = "/tickets/A02"
        draft = self.client.post(url + "/draft", json={"mode":"offline"}).json()
        self.assertEqual(draft["citations"], ["AT-FIL-3","AT-EXP-2"])
        self.assertFalse(self.client.get(url).json()["history"])
        review = {"text":"已核实团队范围", "revision":0, "action":"save", "request_id":"s"}
        self.assertEqual(self.client.post(url + "/review", json=review).json()["status"], "open")
        with self.assertLogs("uvicorn.error") as logs:
            result = self.client.post(url + "/draft", json={"mode":"offline","timeout_demo":True}).json()
        self.assertIn(result["trace"], str(logs.output))
        self.assertEqual(result["reason"], "模型超时")
        manual = TestClient(create_app(self.path, enabled=False), headers=self.client.headers)
        self.assertEqual(manual.post(url + "/draft", json={"mode":"offline"}).status_code, 409)
        self.assertEqual(manual.get(url).json()["edit"], review["text"])
        final = manual.post(url + "/review", json={**review,"revision":1,"request_id":"h","action":"handoff"})
        self.assertEqual(final.json()["status"], "manual")
        self.assertEqual(len(manual.get(url).json()["history"]), 2)

    def test_concurrent_confirmation(self) -> None:
        url = "/tickets/A01/review"
        body = {"action":"confirm", "text":"请到报表页导出 CSV", "request_id":"retry", "revision":0}
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: self.client.post(url, json=body).status_code, range(2)))
        self.assertEqual(results, [200, 200])
        for change in ({"request_id":"stale"}, {"text":"另一次编辑"}):
            self.assertEqual(self.client.post(url, json={**body, **change}).status_code, 409)
        self.assertEqual(len(self.client.get("/tickets/A01").json()["history"]), 1)

    def test_missing_and_restricted(self) -> None:
        for number in ["A03","A04","A05","A07"]:
            url = f"/tickets/{number}"
            self.assertFalse(self.client.post(url + "/draft", json={"mode":"offline"}).json()["text"])
            body = {"action":"handoff","text":"","request_id":"manual","revision":0}
            if number in ("A04","A05"):
                self.assertEqual(self.client.post(url + "/review", json={**body,"action":"confirm","text":"approved"}).status_code, 409)
            self.assertEqual(self.client.post(url + "/review", json=body).json()["status"], "manual")

    def test_gold(self) -> None:
        offline = evaluate("offline", None, None)
        self.assertTrue(all(row["passed"] for row in offline["rows"]))
        self.assertIsNone(offline["mean_estimated_cost"])
        template = evaluate("template", None, None)
        self.assertEqual([row["ticket"] for row in template["rows"] if not row["passed"]], ["A02"])

    @patch.dict("os.environ", {"LLM_BASE_URL":"http://example.invalid","LLM_API_KEY":"dummy","LLM_MODEL":"test"})
    @patch("fde_lab.backend.assistant.OpenAI")
    def test_provider_contract(self, provider: MagicMock) -> None:
        call = provider.return_value.__enter__.return_value.chat.completions.create
        docs = [{"id":"A"}]
        for raw, expected in [('{"text":"好","citations":["A"]}', "好"), ('{"text":"好","citations":["B"]}', ""), ("{}", "")]:
            call.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=raw))],
                                                usage=SimpleNamespace(prompt_tokens=12, completion_tokens=5))
            result = live_draft("问题", docs)
            self.assertEqual(result.text, expected)
            self.assertEqual(result.input_tokens, 12)
        call.side_effect = APITimeoutError(request=httpx.Request("POST","http://example.invalid"))
        self.assertEqual(live_draft("问题", docs).reason, "模型超时")


if __name__ == "__main__":
    unittest.main()
