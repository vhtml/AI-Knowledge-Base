"""在本机启动教学用工单 API。"""
from __future__ import annotations

import uvicorn

from .backend.api import local_app

if __name__ == "__main__":
    uvicorn.run(local_app(), host="127.0.0.1", port=8000)
