"""Loopback-only control surface. Each mutation runs on the single server thread."""

import json
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from .checkpoints import read
from .live_arena import LiveArena
from .session import Session

ROOT = Path(__file__).resolve().parents[1]


def serve(checkpoint, port=8765):
    model, meta, _ = read(checkpoint)
    session = Session(model)
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    journal = []
    arena = None

    def execute(target, op, data):
        if op == "/step":
            return target.step(**data)
        if op == "/consolidate":
            return target.consolidate()
        if op == "/edit":
            return target.edit_memory(**data)
        if op == "/import":
            return target.import_sensory(**data)
        if op == "/branch":
            target.mark()
        elif op == "/restore":
            target.restore()
        else:
            raise ValueError("unknown operation")
        return target.view()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, data, mime="application/json"):
            body = (
                data
                if isinstance(data, bytes)
                else json.dumps(data, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            nonlocal arena
            if self.headers.get("Host") not in (
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            ):
                return self.respond(403, {"error": "loopback host required"})
            if self.path in ("/", "/index.html"):
                self.respond(
                    200,
                    (ROOT / "web/index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif self.path in ("/arena.js", "/arena.css"):
                mime = "text/javascript" if self.path.endswith(".js") else "text/css"
                self.respond(200, (ROOT / "web" / self.path[1:]).read_bytes(), mime)
            elif self.path in ("/arena/state", "/arena/receipt"):
                if arena is None:
                    arena = LiveArena(model)
                self.respond(
                    200,
                    dict(checkpoint=digest, **arena.view())
                    if self.path == "/arena/state"
                    else arena.receipt(digest),
                )
            elif self.path == "/snapshot":
                self.respond(200, dict(version=1, checkpoint=digest, events=journal))
            elif self.path == "/state":
                self.respond(200, session.view())
            elif self.path.startswith("/memory/"):
                from .hierarchy import KINDS, recall

                kind = self.path.rsplit("/", 1)[-1]
                if kind not in KINDS:
                    return self.respond(400, {"error": "unknown tier"})
                self.respond(200, recall(session, kind))
            elif self.path == "/futures":
                self.respond(200, session.futures())
            elif self.path == "/research":
                mutations = ROOT / "results/plasticity-events.json"
                self.respond(
                    200,
                    dict(
                        history=meta["history"],
                        config=meta["config"],
                        step=meta["step"],
                        parameters=sum(p.numel() for p in model.parameters()),
                        topology={
                            r: c.weight_hh.detach()[-model.width :].tolist()
                            for r, c in model.cells.items()
                        },
                        mutations=json.loads(mutations.read_text())
                        if mutations.exists()
                        else [],
                    ),
                )
            elif self.path == "/results":
                file = ROOT / "results/full-pilot/raw.json"
                self.respond(200, json.loads(file.read_text()) if file.exists() else [])
            else:
                self.respond(404, {"error": "unknown route"})

        def do_POST(self):
            nonlocal session, journal, arena
            origin = self.headers.get("Origin")
            if self.headers.get("Host") not in (
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            ) or (origin and urlsplit(origin).netloc != self.headers["Host"]):
                return self.respond(403, {"error": "loopback origin required"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if (
                    not 0
                    <= length
                    <= (2**20 if self.path in ("/snapshot", "/arena/replay") else 8192)
                ):
                    raise ValueError("request too large")
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError("expected a JSON object")
                if self.path in ("/arena/start", "/arena/step", "/arena/replay"):
                    if (
                        arena is None
                        or data.get("run_id") != arena.run_id
                        or data.get("tick") != len(arena.history)
                    ):
                        return self.respond(
                            409, {"error": "The arena changed. Latest tick loaded."}
                        )
                    if self.path == "/arena/start":
                        arena = LiveArena(model, **data["config"])
                    elif self.path == "/arena/replay":
                        if not isinstance(data.get("receipt"), dict):
                            raise ValueError("expected an arena receipt")
                        arena = LiveArena.replay(model, digest, data["receipt"])
                    else:
                        arena.advance(data.get("action", 0))
                    return self.respond(200, dict(checkpoint=digest, **arena.view()))
                if self.path == "/snapshot":
                    events = data.get("events")
                    if (
                        data.get("version") != 1
                        or data.get("checkpoint") != digest
                        or not isinstance(events, list)
                        or len(events) > 512
                    ):
                        raise ValueError("incompatible snapshot or event cap exceeded")
                    candidate = Session(model)
                    for item in events:
                        execute(candidate, item["op"], item["data"])
                    session, journal = candidate, events
                elif self.path == "/reset":
                    session, journal = Session(model), []
                else:
                    if len(journal) >= 512:
                        raise ValueError(
                            "session reached 512 operations; export or reset"
                        )
                    state = execute(session, self.path, data)
                    journal.append(dict(op=self.path, data=data))
                    return self.respond(200, state)
                self.respond(200, session.view())
            except (ValueError, TypeError, KeyError) as exc:
                self.respond(400, {"error": str(exc)})

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"ONEIRIS observatory on http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
