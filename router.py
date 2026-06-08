"""vLLM Sleep Router — auto-discovers models from models.d/*.yml compose files."""
import asyncio
import json
import logging
import subprocess
import time
from pathlib import Path

import docker
import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

LOG = logging.getLogger("router")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)

HTTP_TIMEOUT = 120.0
REAPER_INTERVAL = 30


# ── Model ──────────────────────────────────────────────────────────────────

class Model:
    def __init__(self, name: str, compose_file: str, cfg: dict):
        self.name: str = name
        self.compose_file: str = compose_file
        self.container: str = cfg["container"]
        self.url: str = cfg["url"]
        self.mode: str = cfg.get("mode", "hot")
        self.display_name: str = cfg.get("display_name", name)
        self.idle_timeout: int = cfg.get("idle_timeout", 300)
        self.idle_stop_timeout: int | None = cfg.get("idle_stop_timeout")
        self.is_default: bool = cfg.get("default", False)
        self.state: str = "stopped"
        self._last_used: float = 0.0
        self._sleep_at: float = 0.0

    @property
    def is_awake(self) -> bool:
        return self.state == "awake"

    @property
    def idle_seconds(self) -> float:
        return time.time() - self._last_used if self._last_used else 0.0

    @property
    def sleeping_seconds(self) -> float:
        return time.time() - self._sleep_at if self._sleep_at else 0.0

    @property
    def stop_timeout(self) -> int:
        return self.idle_stop_timeout if self.idle_stop_timeout else self.idle_timeout * 2

    def touch(self):
        self._last_used = time.time()
        self._sleep_at = 0.0


# ── Scheduler ──────────────────────────────────────────────────────────────

class Scheduler:
    def __init__(self, models_dir: str = "models.d"):
        self.models: dict[str, Model] = {}
        self.active: str | None = None
        self._lock = asyncio.Lock()
        self._http = httpx.AsyncClient(timeout=HTTP_TIMEOUT)
        self._docker = docker.from_env()
        self._reaper: asyncio.Task | None = None

        self._load_models(models_dir)

    def _load_models(self, models_dir: str):
        """Discover models from compose files in models.d/."""
        models_path = Path(models_dir)
        if not models_path.exists():
            LOG.warning("Models directory %s not found", models_dir)
            return

        for f in sorted(models_path.glob("*.yml")):
            name = f.stem  # qwen36-35b
            cfg = self._parse_compose(f)
            if cfg:
                self.models[name] = Model(name, str(f), cfg)
                LOG.info("  Discovered %s → %s (%s)", f.name, cfg["container"], cfg.get("mode", "hot"))

    @staticmethod
    def _parse_compose(compose_file: Path) -> dict | None:
        """Parse a model compose file, extract config from labels."""
        data = yaml.safe_load(compose_file.read_text())
        services = data.get("services", {})
        if not services:
            return None

        _, svc = next(iter(services.items()))
        container = svc.get("container_name", next(iter(services)))
        labels = svc.get("labels", {})

        # Derive internal port from --port flag
        port = 8000
        cmd = svc.get("command", [])
        if isinstance(cmd, list):
            for i, arg in enumerate(cmd):
                if arg == "--port" and i + 1 < len(cmd):
                    port = int(cmd[i + 1])

        cfg = {
            "container": container,
            "url": f"http://{container}:{port}",
            "mode": labels.get("vllm-router.mode", "hot"),
            "idle_timeout": int(labels.get("vllm-router.idle-timeout", "300")),
            "display_name": labels.get("vllm-router.display-name", container),
            "default": labels.get("vllm-router.default", "false").lower() == "true",
        }
        stop_to = labels.get("vllm-router.idle-stop-timeout")
        if stop_to:
            cfg["idle_stop_timeout"] = int(stop_to)
        return cfg

    # ── lifecycle ──────────────────────────────────────────────────────

    async def start(self):
        self._ensure_network()
        await self._ensure_containers()
        await self._detect_states()
        self._reaper = asyncio.create_task(self._idle_reaper())

    def _ensure_network(self):
        """Create vllm-net network if it doesn't exist."""
        try:
            self._docker.networks.get("vllm-net")
        except docker.errors.NotFound:
            self._docker.networks.create("vllm-net", driver="bridge")
            LOG.info("Created network vllm-net")

    async def _ensure_containers(self):
        """Create model containers via docker compose."""
        for name, m in self.models.items():
            try:
                result = subprocess.run(
                    ["docker", "compose", "-f", m.compose_file,
                     "up", "-d", "--no-start"],
                    capture_output=True, text=True, timeout=60,
                )
                if result.returncode != 0:
                    LOG.warning("  %s create: %s", name, result.stderr.strip()[:200])
                else:
                    LOG.info("  %s: container ready", name)
            except Exception as e:
                LOG.warning("  %s create failed: %s", name, e)

    async def _detect_states(self):
        """Detect current model states from Docker + vLLM API."""
        for name, m in self.models.items():
            try:
                c = self._docker.containers.get(m.container)
                if c.status != "running":
                    m.state = "stopped"
                    LOG.info("  %s: stopped (%s)", name, c.status)
                    continue
                r = await self._http.get(f"{m.url}/health", timeout=5.0)
                if r.status_code != 200:
                    m.state = "stopped"
                    continue
                r = await self._http.get(f"{m.url}/is_sleeping", timeout=5.0)
                sleeping = r.json().get("is_sleeping", False) if r.status_code == 200 else False
                m.state = "sleeping" if sleeping else "awake"
                if m.state == "awake":
                    m.touch()
                    self.active = name
                LOG.info("  %s: %s", name, m.state)
            except Exception:
                m.state = "stopped"
                LOG.info("  %s: stopped", name)

        LOG.info("Scheduler started. Active: %s, Models: %d", self.active, len(self.models))

    # ── sleep / stop ──────────────────────────────────────────────────

    async def sleep(self, name: str):
        m = self.models.get(name)
        if not m or m.state == "stopped":
            return

        if m.mode == "hot" and m.state != "stopped":
            LOG.info("Sleeping %s (hot, level 2)...", name)
            try:
                r = await self._http.post(
                    f"{m.url}/sleep?level=2", json={}, timeout=HTTP_TIMEOUT
                )
                if r.status_code == 200:
                    m.state = "sleeping"
                    m._sleep_at = time.time()
                    LOG.info("  %s: asleep", name)
                else:
                    LOG.warning("  %s sleep: %d", name, r.status_code)
            except Exception as e:
                LOG.error("  %s sleep error: %s", name, e)

        elif m.mode == "cold" and m.state != "stopped":
            LOG.info("Stopping %s (cold)...", name)
            try:
                self._docker.containers.get(m.container).stop(timeout=30)
                m.state = "stopped"
                LOG.info("  %s: stopped", name)
            except Exception as e:
                LOG.error("  %s stop error: %s", name, e)

        if self.active == name:
            self.active = None

    async def _docker_stop(self, name: str):
        m = self.models.get(name)
        if not m or m.state != "sleeping":
            return
        LOG.info("Reaper: stopping %s (slept %.0fs / %ds)...",
                 name, m.sleeping_seconds, m.stop_timeout)
        try:
            self._docker.containers.get(m.container).stop(timeout=30)
            m.state = "stopped"
            m._sleep_at = 0.0
            LOG.info("  %s: stopped", name)
        except Exception as e:
            LOG.error("  %s stop error: %s", name, e)

    # ── wake ───────────────────────────────────────────────────────────

    async def wake(self, name: str) -> bool:
        m = self.models.get(name)
        if not m or m.state == "awake":
            return True

        # hot + sleeping: just wake from sleep
        if m.mode == "hot" and m.state == "sleeping":
            LOG.info("Waking %s (hot)...", name)
            try:
                r = await self._http.post(
                    f"{m.url}/wake_up", json={}, timeout=HTTP_TIMEOUT
                )
                if r.status_code != 200:
                    LOG.warning("  %s wake: %d", name, r.status_code)
                    return False
            except Exception as e:
                LOG.error("  %s wake error: %s", name, e)
                return False
            m.state = "awake"
            m.touch()
            self.active = name
            return await self._health_poll(m)

        # stopped (hot or cold): start container + wait
        LOG.info("Starting %s (%s)...", name, m.mode)
        try:
            c = self._docker.containers.get(m.container)
            if c.status != "running":
                c.start()
            m.state = "starting"
        except Exception as e:
            LOG.error("  %s start error: %s", name, e)
            m.state = "stopped"
            return False

        for attempt in range(90):
            try:
                hr = await self._http.get(f"{m.url}/health", timeout=5.0)
                if hr.status_code == 200:
                    m.state = "awake"
                    m.touch()
                    self.active = name
                    LOG.info("  %s: ready (%.0fs)", name, (attempt + 1) * 2)
                    return True
            except Exception:
                pass
            await asyncio.sleep(2)

        LOG.error("  %s: health timed out", name)
        m.state = "stopped"
        return False

    async def _health_poll(self, m: Model) -> bool:
        for attempt in range(6):
            try:
                hr = await self._http.get(f"{m.url}/health", timeout=5.0)
                if hr.status_code == 200:
                    LOG.info("  %s: health ok", m.name)
                    return True
            except Exception:
                pass
            await asyncio.sleep(1)
        return True

    # ── ensure_awake ───────────────────────────────────────────────────

    async def ensure_awake(self, name: str) -> Model | None:
        m = self.models.get(name)
        if not m:
            return None
        if m.state == "awake":
            m.touch()
            return m
        async with self._lock:
            if m.state == "awake":
                m.touch()
                return m
            if self.active and self.models.get(self.active):
                await self.sleep(self.active)
            ok = await self.wake(name)
            return m if ok else None

    # ── idle reaper ────────────────────────────────────────────────────

    async def _idle_reaper(self):
        while True:
            await asyncio.sleep(REAPER_INTERVAL)

            if self.active:
                m = self.models.get(self.active)
                if m and m.is_awake and m.idle_seconds > m.idle_timeout:
                    LOG.info("Reaper: %s idle %.0fs > %ds → sleep",
                             m.name, m.idle_seconds, m.idle_timeout)
                    await self.sleep(m.name)

            for name, m in self.models.items():
                if m.mode == "hot" and m.state == "sleeping" and m._sleep_at:
                    if m.sleeping_seconds > m.stop_timeout:
                        await self._docker_stop(name)

    # ── proxy helpers ──────────────────────────────────────────────────

    async def proxy(self, model: Model, method: str, path: str,
                    headers: dict, body: bytes | None = None):
        url = f"{model.url}{path}"
        hdrs = {k: v for k, v in headers.items()
                if k.lower() not in ("host", "content-length")}
        r = await self._http.request(method, url, headers=hdrs, content=body)
        return JSONResponse(content=r.json(), status_code=r.status_code,
                            headers={"X-Model": model.name})

    async def proxy_stream(self, model: Model, path: str, body: bytes):
        async def _gen():
            async with self._http.stream(
                "POST", f"{model.url}{path}",
                headers={"Content-Type": "application/json"},
                content=body,
            ) as resp:
                if resp.status_code != 200:
                    error_body = await resp.aread()
                    LOG.error("vLLM %s %s → %d: %s",
                              model.url, path, resp.status_code, error_body[:300])
                    yield error_body
                    return
                async for chunk in resp.aiter_bytes():
                    yield chunk

        return StreamingResponse(
            _gen(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )


# ── Fuzzy model name matching ─────────────────────────────────────────────

def _resolve_model(name: str) -> Model | None:
    if name in scheduler.models:
        return scheduler.models[name]
    for key in scheduler.models:
        if name in key or key in name:
            return scheduler.models[key]
    return None


# ── FastAPI app ────────────────────────────────────────────────────────────

app = FastAPI(title="vLLM Sleep Router")
scheduler = Scheduler()


@app.on_event("startup")
async def on_startup():
    await scheduler.start()


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/status")
async def get_status():
    models_info = {}
    for name, m in scheduler.models.items():
        info = {"state": m.state, "mode": m.mode, "display_name": m.display_name}
        if m._last_used:
            info["idle_seconds"] = round(m.idle_seconds, 1)
        if m.state == "sleeping" and m.mode == "hot":
            info["sleeping_seconds"] = round(m.sleeping_seconds, 1)
            info["stop_timeout"] = m.stop_timeout
        models_info[name] = info
    return {"active": scheduler.active, "models": models_info}


@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [
        {"id": n, "object": "model", "owned_by": "vllm-router"}
        for n in scheduler.models
    ]}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.body()
    data = json.loads(body)
    model_name = data.get("model", "")
    LOG.info("[REQ] model=%s stream=%s", model_name, data.get("stream"))
    m = _resolve_model(model_name)
    if not m:
        raise HTTPException(404, f"Model '{model_name}' not found")
    m = await scheduler.ensure_awake(m.name)
    if not m:
        raise HTTPException(503, f"Failed to activate model '{model_name}'")
    if data.get("stream", False):
        return await scheduler.proxy_stream(m, "/v1/chat/completions", body)
    return await scheduler.proxy(m, "POST", "/v1/chat/completions", dict(request.headers), body)


@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.body()
    data = json.loads(body)
    m = _resolve_model(data.get("model", ""))
    if not m:
        raise HTTPException(404, f"Model not found")
    m = await scheduler.ensure_awake(m.name)
    if not m:
        raise HTTPException(503, f"Failed to activate model")
    if data.get("stream", False):
        return await scheduler.proxy_stream(m, "/v1/completions", body)
    return await scheduler.proxy(m, "POST", "/v1/completions", dict(request.headers), body)


# ── Admin ──────────────────────────────────────────────────────────────────

@app.post("/admin/switch/{name}")
async def admin_switch(name: str):
    m = _resolve_model(name)
    if not m:
        raise HTTPException(404, f"Model '{name}' not found")
    m = await scheduler.ensure_awake(m.name)
    if not m:
        raise HTTPException(503, f"Failed to activate model '{name}'")
    return {"status": "ok", "active": m.name, "mode": m.mode}


@app.post("/admin/models/{name}/sleep")
async def admin_sleep(name: str):
    m = _resolve_model(name)
    if not m:
        raise HTTPException(404, f"Model '{name}' not found")
    await scheduler.sleep(m.name)
    return {"status": "ok", "model": m.name, "state": m.state}


@app.post("/admin/models/{name}/wake")
async def admin_wake(name: str):
    m = _resolve_model(name)
    if not m:
        raise HTTPException(404, f"Model '{name}' not found")
    if not await scheduler.wake(m.name):
        raise HTTPException(503, f"Failed to wake model '{name}'")
    return {"status": "ok", "model": m.name, "state": m.state}


# ── Catch-all /v1/* ───────────────────────────────────────────────────────

@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def proxy_v1(request: Request, path: str):
    body = await request.body()
    model_name = None
    if body:
        try:
            model_name = json.loads(body).get("model")
        except Exception:
            pass
    if not model_name and scheduler.active:
        model_name = scheduler.active
    if not model_name:
        raise HTTPException(400, "No model specified")
    m = _resolve_model(model_name)
    if not m:
        raise HTTPException(404, f"Model '{model_name}' not found")
    m = await scheduler.ensure_awake(m.name)
    if not m:
        raise HTTPException(503, f"Failed to activate model '{model_name}'")
    return await scheduler.proxy(m, request.method, f"/v1/{path}",
                                 dict(request.headers), body)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
