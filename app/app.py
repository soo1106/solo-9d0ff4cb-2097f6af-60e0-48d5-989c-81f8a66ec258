"""Flask web UI/API for the continual-training linear softmax classifier."""

from __future__ import annotations

import os
from typing import Any

from flask import Flask, jsonify, render_template, request

from trainer import Trainer, TrainerConfig

MAX_CONTENT_LENGTH = 4 * 1024 * 1024


def create_app(config: TrainerConfig | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
    app.config["JSON_SORT_KEYS"] = False

    cfg = config or TrainerConfig(
        feature_dim=int(os.environ.get("FEATURE_DIM", "6")),
        initial_classes=tuple(
            c.strip()
            for c in os.environ.get(
                "INITIAL_CLASSES", "scratch,stain,pit,crack"
            ).split(",")
            if c.strip()
        ),
        learning_rate=float(os.environ.get("LEARNING_RATE", "0.1")),
        momentum=float(os.environ.get("MOMENTUM", "0.9")),
        default_delay_ms=float(os.environ.get("DEFAULT_DELAY_MS", "800")),
        max_delay_ms=float(os.environ.get("MAX_DELAY_MS", "30000")),
        max_classes=int(os.environ.get("MAX_CLASSES", "512")),
        max_batch_samples=int(os.environ.get("MAX_BATCH_SAMPLES", "2048")),
    )
    trainer = Trainer(cfg)
    app.extensions["trainer"] = trainer

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/state")
    def api_state() -> Any:
        # The web UI echoes the change marker of the last model it received.
        # A matching marker lets the trainer skip the model reading entirely
        # and answer with queue/job status only.  No marker (or any marker a
        # restarted/new server does not recognize) yields the full snapshot in
        # the original format.
        client_token = request.args.get("model_token")
        if not client_token:
            client_token = request.headers.get("X-Model-Token") or None
        return jsonify(trainer.state_snapshot(client_token=client_token))

    @app.get("/api/jobs/<job_id>")
    def api_job(job_id: str) -> Any:
        info = trainer.get_job(job_id)
        if info is None:
            return jsonify({"ok": False, "error": "unknown job id"}), 404
        return jsonify({"ok": True, "job": info})

    @app.post("/api/batches")
    def api_submit_batch() -> Any:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "request body must be a JSON object",
                    }
                ),
                400,
            )
        info, error = trainer.submit_batch(
            features=body.get("features"),
            labels=body.get("labels"),
            delay_ms=body.get("delay_ms"),
            note=body.get("note"),
        )
        if error is not None:
            return jsonify({"ok": False, "error": error, "job": info}), 400
        return jsonify({"ok": True, "job": info}), 202

    @app.post("/api/swaps")
    def api_submit_swap() -> Any:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "request body must be a JSON object",
                    }
                ),
                400,
            )
        raw_classes = body.get("classes")
        if isinstance(raw_classes, str):
            raw_classes = [
                c.strip() for c in raw_classes.split(",") if c.strip()
            ]
        elif isinstance(raw_classes, (int, float)) or raw_classes is None:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "classes must be a JSON array of names",
                    }
                ),
                400,
            )
        info, error = trainer.submit_swap(raw_classes)
        if error is not None:
            return jsonify({"ok": False, "error": error, "job": info}), 422
        return jsonify({"ok": True, "job": info}), 202

    @app.get("/healthz")
    def healthz() -> Any:
        return jsonify({"ok": True, "status": "healthy"})

    @app.errorhandler(413)
    def too_large(_exc: Any) -> Any:
        return (
            jsonify({"ok": False, "error": "request body too large"}),
            413,
        )

    @app.errorhandler(404)
    def not_found(_exc: Any) -> Any:
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "not found"}), 404
        return "Not found", 404

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        threaded=True,
        debug=False,
    )
