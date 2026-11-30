from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.pipeline import DrowsinessEngine

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "app" / "static"
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("obsera")

app = FastAPI(title="OBSERA", version="2.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok", "service": "OBSERA", "version": "2.0.0"})


@app.websocket("/ws/monitor")
async def monitor(websocket: WebSocket):
    await websocket.accept()
    queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=1)
    engine = DrowsinessEngine(MODEL_DIR)
    stopped = asyncio.Event()

    async def receive_frames():
        try:
            while not stopped.is_set():
                payload = await websocket.receive_bytes()
                if len(payload) > 1_500_000:
                    continue
                # Latest-frame-wins: discard stale frames instead of building latency.
                if queue.full():
                    try:
                        queue.get_nowait()
                        queue.task_done()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(payload)
                except asyncio.QueueFull:
                    pass
        except (WebSocketDisconnect, RuntimeError):
            stopped.set()
        finally:
            if queue.full():
                try:
                    queue.get_nowait()
                    queue.task_done()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    async def process_frames():
        try:
            while not stopped.is_set():
                payload = await queue.get()
                queue.task_done()
                if payload is None:
                    break
                try:
                    result = await asyncio.to_thread(engine.process_jpeg, payload)
                    await websocket.send_json(result)
                except WebSocketDisconnect:
                    stopped.set()
                    break
                except Exception:
                    log.exception("Frame processing failed")
                    try:
                        await websocket.send_json({"type": "error", "message": "Frame processing failed"})
                    except Exception:
                        stopped.set()
                        break
        finally:
            stopped.set()

    receiver = asyncio.create_task(receive_frames())
    processor = asyncio.create_task(process_frames())
    try:
        await asyncio.wait({receiver, processor}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopped.set()
        receiver.cancel()
        processor.cancel()
        await asyncio.gather(receiver, processor, return_exceptions=True)
        await asyncio.to_thread(engine.close)
