"""统一调度客户端（12-03）：每个会话开始前向调度服务 sophon_sched 领一个引擎位置，结束时归还。

环境变量（不设 SOPHON_LIVE_SCHED_URL 就完全不启用，行为和以前一样）：
  SOPHON_LIVE_SCHED_URL        http://<scheduler-host>:8920/v1
  SOPHON_LIVE_SCHED_TOKEN_FILE ~/.sophon_sched_token
  SOPHON_LIVE_SCHED_TENANT     harness-dev | harness-test | studio
  SOPHON_LIVE_SCHED_KIND       tag | flash | e2e | tag4b | flash4b | e2e4b
  SOPHON_LIVE_SCHED_HOST       本机在调度器清单里的名字；只领本机的引擎（bridge 只在本机能连）
  SOPHON_LIVE_SCHED_MODE       observe（默认：只记账，用本网关原来选的引擎，从不拒绝）| enforce（按调度结果选引擎，满了拒绝新会话）
sched 连不上（1.5 秒超时）时一律退回原来的固定引擎，不影响通话。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re

import aiohttp

log = logging.getLogger("sophon_live.sched")
URL = os.environ.get("SOPHON_LIVE_SCHED_URL", "").rstrip("/")
TENANT = os.environ.get("SOPHON_LIVE_SCHED_TENANT", "")
KIND = os.environ.get("SOPHON_LIVE_SCHED_KIND", "")
HOST = os.environ.get("SOPHON_LIVE_SCHED_HOST", "")
MODE = os.environ.get("SOPHON_LIVE_SCHED_MODE", "observe")
_TOKEN = None
RENEW_S = 30


class Busy(Exception):
    pass


def enabled() -> bool:
    return bool(URL and TENANT and KIND)


def _token() -> str:
    global _TOKEN
    if _TOKEN is None:
        p = os.path.expanduser(os.environ.get("SOPHON_LIVE_SCHED_TOKEN_FILE", "~/.sophon_sched_token"))
        try:
            _TOKEN = open(p).read().strip()
        except OSError:
            _TOKEN = ""
    return _TOKEN


def _port(url: str) -> int:
    m = re.search(r":(\d+)(/|$)", url or "")
    return int(m.group(1)) if m else 0


class Lease:
    def __init__(self, sid: str):
        self.sid, self.id, self.engine, self.task = sid, None, None, None

    async def _call(self, method: str, path: str, body=None, timeout=1.5):
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as s:
            async with s.request(method, URL + path, json=body, headers={"X-Sched-Token": _token()}) as r:
                try:
                    d = await r.json(content_type=None)
                except Exception:  # noqa: BLE001
                    d = {}
                return r.status, d

    async def acquire(self, eng_url: str, eng_bridge: str):
        """返回 (eng_url, eng_bridge)：observe 模式原样返回；enforce 模式换成调度给的本机引擎。满了抛 Busy。"""
        body = {"tenant": TENANT, "kind": KIND, "client": "gw:%s" % self.sid, "host": HOST or None}
        if MODE != "enforce":
            body["pin_port"] = _port(eng_url)
        else:
            body["sticky_port"] = _port(eng_url)
        try:
            st, d = await self._call("POST", "/lease", body)
        except Exception as e:  # noqa: BLE001
            log.warning("sched unreachable (%s): fallback to %s", e, eng_url)
            return eng_url, eng_bridge
        if st == 429 and MODE == "enforce":
            raise Busy(d.get("error", "capacity"))
        if st != 200:
            log.warning("sched %s %s: keep %s", st, d, eng_url)
            return eng_url, eng_bridge
        self.id, self.engine = d["lease"], d["engine"]
        self.task = asyncio.create_task(self._renew(d))
        if MODE == "enforce":
            eng_url = "ws://127.0.0.1:%d/v1/realtime" % d["port"]
            if d.get("bridge"):
                eng_bridge = "http://127.0.0.1:%d" % d["bridge"]
        log.info("session %s lease %s -> %s (%s)", self.sid, self.id, self.engine, MODE)
        return eng_url, eng_bridge

    async def _renew(self, d):
        while True:
            await asyncio.sleep(RENEW_S)
            try:
                st, _ = await self._call("POST", "/lease/%s/renew" % self.id)
                if st == 404:                    # sched 重启丢了：按原引擎重新登记
                    st, d2 = await self._call("POST", "/lease", {"tenant": TENANT, "kind": KIND, "client": "gw:%s" % self.sid, "pin": self.engine})
                    if st == 200:
                        self.id = d2["lease"]
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                pass

    async def release(self):
        if self.task is not None:
            self.task.cancel(); self.task = None
        if self.id:
            lid, self.id = self.id, None
            try:
                await self._call("DELETE", "/lease/%s" % lid)
            except Exception:  # noqa: BLE001
                pass
