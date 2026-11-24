"""Compare the small model with a large hosted model on the same test images.

A paid run sends images to an outside service, so it needs an explicit flag, a
key, and prices supplied by the operator. Nothing here assumes a price.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.request
from typing import Any, Callable

import numpy as np
from PIL import Image

from .metrics import classification_report
from .task import Task, read_json, write_json

API_URL = "https://api.anthropic.com/v1/messages"
Transport = Callable[[dict[str, Any]], dict[str, Any]]


def plan(task: Task, limit: int | None) -> dict[str, Any]:
    rows = read_json(task.split_path)["splits"]["test"]
    return {
        "status": "NOT RUN",
        "images_that_would_be_sent": min(limit, len(rows)) if limit else len(rows),
        "needs": ["--run", "--model", "--input-price", "--output-price", "ANTHROPIC_API_KEY"],
        "note": "No model was called. No large-model accuracy, cost or speed exists yet.",
    }


def request_body(task: Task, model: str, image_png: bytes) -> dict[str, Any]:
    """Force a typed answer through a tool, so no reply text is ever parsed."""
    negative, positive = task.labels
    return {
        "model": model,
        "max_tokens": 64,
        "tools": [{
            "name": "record_answer",
            "description": "Record the answer to the question about the image.",
            "input_schema": {
                "type": "object",
                "properties": {"label": {"type": "string", "enum": [negative, positive]}},
                "required": ["label"],
            },
        }],
        "tool_choice": {"type": "tool", "name": "record_answer"},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png",
                    "data": base64.b64encode(image_png).decode("ascii"),
                }},
                {"type": "text", "text": task.config["question"]},
            ],
        }],
    }


def anthropic_transport(key: str) -> Transport:
    def send(body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            API_URL, data=json.dumps(body).encode(),
            headers={"content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    return send


def read_label(task: Task, reply: dict[str, Any]) -> str:
    for block in reply["content"]:
        if block["type"] == "tool_use" and block["input"].get("label") in task.labels:
            return block["input"]["label"]
    raise ValueError("The model did not return a valid label.")


def run(
    task: Task, model: str, input_price: float, output_price: float,
    limit: int | None = None, transport: Transport | None = None,
) -> dict[str, Any]:
    """Prices are in dollars per million tokens. Any failed call stops the run."""
    if transport is None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        transport = anthropic_transport(key)
    rows = read_json(task.split_path)["splits"]["test"]
    rows = rows[:limit] if limit else rows
    labels, scores, times = [], [], []
    tokens_in = tokens_out = 0
    for row in rows:
        with Image.open(task.images_dir / f"{row['sha256']}.png") as image:
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
        started = time.perf_counter()
        reply = transport(request_body(task, model, buffer.getvalue()))
        times.append((time.perf_counter() - started) * 1000)
        tokens_in += int(reply["usage"]["input_tokens"])
        tokens_out += int(reply["usage"]["output_tokens"])
        labels.append(int(row["label"] == task.labels[1]))
        scores.append(float(read_label(task, reply) == task.labels[1]))
    cost = tokens_in / 1e6 * input_price + tokens_out / 1e6 * output_price
    result = {
        "status": "RUN",
        "model": model,
        "images": len(rows),
        "metrics": classification_report(np.array(labels), np.array(scores), 0.5),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "price_per_million_tokens": {"input": input_price, "output": output_price},
        "cost_usd": cost,
        "latency_ms": {"p50": float(np.percentile(times, 50)), "p95": float(np.percentile(times, 95))},
    }
    write_json(task.results_dir / "comparison.json", result)
    return result
