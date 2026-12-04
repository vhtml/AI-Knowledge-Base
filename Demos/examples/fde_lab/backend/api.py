"""让客服在模拟工单中查证、保存编辑并显式确认一次回写。"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .assistant import DATA, Mode, generate

SESSIONS = {"demo-atlas": "atlas", "demo-birch": "birch"}
LOG = logging.getLogger("uvicorn.error")


def tenant_for(authorization: Annotated[str, Header()] = "") -> str:
    tenant = SESSIONS.get(authorization.removeprefix("Bearer ")) if authorization.startswith("Bearer ") else None
    if not tenant:
        raise HTTPException(401, "请选择实验客服身份")
    return tenant


Tenant = Annotated[str, Depends(tenant_for)]


class DraftRequest(BaseModel):
    mode: Mode
    timeout_demo: bool = False


class Review(BaseModel):
    action: Literal["save", "confirm", "handoff"]
    text: str = Field(max_length=16000)
    revision: int = Field(ge=0)
    request_id: str = Field(min_length=1, max_length=80)


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db


def ticket_row(db: sqlite3.Connection, tenant: str, number: str) -> dict:
    row = db.execute("SELECT * FROM ticket WHERE tenant=? AND id=?", (tenant, number)).fetchone()
    if row is None:
        raise HTTPException(404, "工单不存在")
    return dict(row)


def create_app(path: Path, enabled: bool = True, live: bool = False) -> FastAPI:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS ticket(
          id TEXT PRIMARY KEY, tenant TEXT, kind TEXT, question TEXT, status TEXT DEFAULT 'open',
          edit TEXT DEFAULT '', revision INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS review(
          ticket TEXT, revision INTEGER, request_id TEXT, action TEXT, body TEXT,
          PRIMARY KEY(ticket, request_id));
        """)
        db.executemany("INSERT OR IGNORE INTO ticket(id,tenant,kind,question) VALUES(?,?,?,?)", DATA["tickets"])

    app = FastAPI(title="栖桥 · 客服审核台")
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])

    @app.get("/tickets")
    def tickets(tenant: Tenant) -> dict:
        with closing(connect(path)) as db:
            rows = db.execute("SELECT * FROM ticket WHERE tenant=? ORDER BY id", (tenant,))
            return {"tickets": [dict(r) for r in rows], "enabled": enabled, "live": live}

    @app.get("/tickets/{number}")
    def detail(number: str, tenant: Tenant) -> dict:
        with closing(connect(path)) as db:
            result = ticket_row(db, tenant, number)
            rows = db.execute("SELECT revision,action,body FROM review WHERE ticket=? ORDER BY revision", (number,))
            return {**result, "history": [dict(r) for r in rows]}

    @app.get("/documents")
    def documents(tenant: Tenant) -> list[dict]:
        return [d for d in DATA["documents"] if d["tenant"] == tenant]

    @app.post("/tickets/{number}/draft")
    def draft(number: str, body: DraftRequest, tenant: Tenant) -> dict:
        with closing(connect(path)) as db:
            ticket = ticket_row(db, tenant, number)
        if not enabled or (body.mode == "live" and not live):
            raise HTTPException(409, "该模式已关闭")
        if ticket["status"] != "open":
            raise HTTPException(409, "工单已完成审核")
        trace = uuid4().hex[:12]
        start = time.monotonic()
        result = generate(ticket, body.mode, body.timeout_demo)
        elapsed = round((time.monotonic() - start) * 1000, 2)
        LOG.info("trace=%s ticket=%s mode=%s ms=%s result=%s", trace, number, body.mode, elapsed, result.reason or "草稿")
        return {**result.payload(), "trace": trace, "ms": elapsed}

    @app.post("/tickets/{number}/review")
    def review(number: str, body: Review, tenant: Tenant) -> dict:
        with closing(connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            ticket = ticket_row(db, tenant, number)
            old = db.execute("SELECT * FROM review WHERE ticket=? AND request_id=?", (number, body.request_id)).fetchone()
            if old:
                if (old["revision"], old["action"], old["body"]) == (body.revision + 1, body.action, body.text):
                    return ticket
                raise HTTPException(409, "请求编号已被其他编辑使用")
            if ticket["status"] != "open" or body.revision != ticket["revision"]:
                raise HTTPException(409, "工单已更新，请重新打开并核对")
            if body.action == "confirm" and not body.text.strip():
                raise HTTPException(422, "请先填写已核对的回复")
            if body.action == "confirm" and ticket["kind"] != "usage":
                raise HTTPException(409, "此类工单请转专员")
            status = {"confirm": "replied", "handoff": "manual", "save": "open"}[body.action]
            db.execute("INSERT INTO review VALUES(?,?,?,?,?)", (number, body.revision + 1, body.request_id, body.action, body.text))
            db.execute("UPDATE ticket SET edit=?,status=?,revision=revision+1 WHERE id=?", (body.text, status, number))
            return ticket_row(db, tenant, number)
    return app


def local_app() -> FastAPI:
    return create_app(Path(os.getenv("FDE_DB", "fde_lab/logs/workbench.sqlite3")),
                      enabled=os.getenv("FDE_ASSISTANT", "1") != "0", live=os.getenv("FDE_LIVE") == "1")
