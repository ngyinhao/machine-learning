import argparse
import json
from mimetypes import guess_type
import re
import sqlite3
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from dashboard_api import DashboardSession, training_hyperparameters, warehouse_payload
from scripts.build_hosted_dashboard import simulator_provenance


WEB = Path(__file__).resolve().parent / "web"
ASSETS = {
    "/": ("factory/floor.html", "text/html; charset=utf-8"),
    "/train/": ("index.html", "text/html; charset=utf-8"),
    "/train": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/site.css": ("site.css", "text/css; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/episode-grid.js": ("episode-grid.js", "text/javascript; charset=utf-8"),
    "/warehouse-map.js": ("warehouse-map.js", "text/javascript; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
    "/training-metrics.js": ("training-metrics.js", "text/javascript; charset=utf-8"),
    "/runs.html": ("runs.html", "text/html; charset=utf-8"),
    "/runs.css": ("runs.css", "text/css; charset=utf-8"),
    "/runs.js": ("runs.js", "text/javascript; charset=utf-8"),
}


class RunLibrary:
    retired_learners = ("actor_critic", "reinforce")

    def __init__(self, database):
        self.database = sqlite3.connect(database, check_same_thread=False)
        self.database.execute(
            "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, saved_at TEXT NOT NULL, record TEXT NOT NULL)"
        )

    def save(self, payload):
        archive = payload.get("archive")
        if not isinstance(archive, dict) or archive.get("schema_version") != 1:
            raise ValueError("Send a supported run archive.")
        name = archive.get("name")
        config = archive.get("config")
        summary = archive.get("summary")
        history = archive.get("history")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80:
            raise ValueError("Name the saved run using 1 to 80 characters.")
        if not isinstance(config, dict) or not isinstance(summary, dict) or not isinstance(history, list):
            raise ValueError("The run archive is missing its configuration or results.")
        if config.get("algorithm") in self.retired_learners:
            raise ValueError("This run uses an unavailable learner.")
        identifier = archive.get("run_id")
        if not isinstance(identifier, str) or not re.fullmatch("[a-f0-9]{32}", identifier):
            raise ValueError("The run archive is missing its training run ID.")
        saved_at = datetime.now(timezone.utc).isoformat()
        archive.update(name=name.strip(), saved_at=saved_at)
        record = {
            "id": identifier,
            "name": name.strip(),
            "saved_at": saved_at,
            "environment": config.get("environment", ""),
            "algorithm": config.get("algorithm", ""),
            "episodes": summary.get("episodes", len(history)),
            "archive": archive,
        }
        with self.database:
            self.database.execute(
                "INSERT OR IGNORE INTO runs (id, saved_at, record) VALUES (?, ?, ?)",
                (identifier, saved_at, json.dumps(record)),
            )
        return self.metadata(self.get(identifier))

    def list(self):
        records = (json.loads(record) for (record,) in self.database.execute(
            "SELECT record FROM runs ORDER BY saved_at DESC"
        ))
        return [self.metadata(record) for record in records if record.get("algorithm") not in self.retired_learners]

    def get(self, identifier):
        row = self.database.execute("SELECT record FROM runs WHERE id = ?", (identifier,)).fetchone()
        if row is None:
            raise LookupError("Saved run not found.")
        record = json.loads(row[0])
        if record.get("algorithm") in self.retired_learners:
            raise LookupError("Saved run not found.")
        return record

    def delete(self, identifier):
        with self.database:
            return self.database.execute("DELETE FROM runs WHERE id = ?", (identifier,)).rowcount == 1

    @staticmethod
    def metadata(record):
        return {key: value for key, value in record.items() if key != "archive"}


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address, runs_db=":memory:"):
        self.assets = {
            route: ((WEB / filename).read_bytes(), media_type)
            for route, (filename, media_type) in ASSETS.items()
        }
        self.provenance = simulator_provenance()
        super().__init__(address, DashboardHandler)
        self.session = DashboardSession()
        self.run_library = RunLibrary(runs_db)
        self.lock = threading.Lock()

    def server_close(self):
        super().server_close()
        self.run_library.database.close()


class DashboardHandler(BaseHTTPRequestHandler):
    def _respond(self, status, content, media_type):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, data, status=HTTPStatus.OK):
        self._respond(status, json.dumps(data).encode(), "application/json; charset=utf-8")

    def _factory_asset(self, route):
        relative = "index.html" if route == "/factory/" else route.removeprefix("/factory/")
        factory_root = (WEB / "factory").resolve()
        target = (factory_root / relative).resolve()
        if factory_root not in target.parents or not target.is_file():
            return None
        media_type = guess_type(target.name)[0] or "application/octet-stream"
        if media_type.startswith("text/") or media_type in ("application/javascript", "application/json"):
            media_type = f"{media_type}; charset=utf-8"
        return target.read_bytes(), media_type

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/hyperparameters":
            self._json(training_hyperparameters())
        elif route == "/api/warehouse":
            self._json(warehouse_payload())
        elif route == "/provenance.json":
            self._json(self.server.provenance)
        elif route == "/api/runs":
            with self.server.lock:
                self._json({"runs": self.server.run_library.list()})
        elif route.startswith("/api/runs/"):
            with self.server.lock:
                try:
                    record = self.server.run_library.get(route.removeprefix("/api/runs/"))
                except LookupError:
                    self._json({"error": "Saved run not found."}, HTTPStatus.NOT_FOUND)
                    return
            self._json(record)
        elif route in self.server.assets:
            content, media_type = self.server.assets[route]
            self._respond(HTTPStatus.OK, content, media_type)
        elif route == "/factory" or route.startswith("/factory/"):
            asset = self._factory_asset("/factory/" if route == "/factory" else route)
            if asset is None:
                self._json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)
                return
            self._respond(HTTPStatus.OK, *asset)
        else:
            self._json({"error": "Page not found."}, HTTPStatus.NOT_FOUND)

    def do_DELETE(self):
        route = urlsplit(self.path).path
        match = re.fullmatch(r"/api/runs/([a-f0-9]{32})", route)
        with self.server.lock:
            deleted = match is not None and self.server.run_library.delete(match[1])
        if not deleted:
            self._json({"error": "Saved run not found."}, HTTPStatus.NOT_FOUND)
            return
        self._json({"deleted": True})

    def do_POST(self):
        route = urlsplit(self.path).path
        if route not in ("/api/start", "/api/advance", "/api/replay", "/api/evaluate", "/api/runs",
                         "/api/checkpoint", "/api/factory-start", "/api/factory-step", "/api/study-evaluate"):
            self._json({"error": "Action not found."}, HTTPStatus.NOT_FOUND)
            return
        if self.headers.get_content_type() != "application/json":
            self._json({"error": "Send a JSON request."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            maximum = 12 * 1024 * 1024 if route == "/api/runs" else 4096
            if not 0 < length <= maximum:
                raise ValueError(f"The request body must be between 1 and {maximum:,} bytes.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Send a JSON object.")
            with self.server.lock:
                if route == "/api/factory-start":
                    identifier = payload.get("run_id")
                    if identifier is None and payload.get("sandbox") is True:
                        payload.pop("archive", None)
                    elif not isinstance(identifier, str):
                        raise ValueError("Open a saved training run first.")
                    else:
                        payload["archive"] = self.server.run_library.get(identifier)["archive"]
                response = self.server.run_library.save(payload) if route == "/api/runs" else (
                    self.server.session.dispatch(route.removeprefix("/api/"), payload)
                )
        except (ValueError, UnicodeError) as error:
            self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        except LookupError:
            self._json({"error": "This run has ended or was replaced. Start a new run."}, HTTPStatus.CONFLICT)
            return
        self._json(response)

    def log_message(self, format_string, *arguments):
        if self.path.startswith("/api/") and arguments[1] == "200":
            return
        super().log_message(format_string, *arguments)


def main():
    parser = argparse.ArgumentParser(description="Run the local warehouse training dashboard.")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765); use 0 for a free port.")
    parser.add_argument("--runs-db", default=str(WEB.parent / "sites" / "warehouse-rl-lab" / "local-runs.sqlite3"))
    options = parser.parse_args()
    if options.runs_db != ":memory:":
        Path(options.runs_db).parent.mkdir(parents=True, exist_ok=True)
    with DashboardServer(("127.0.0.1", options.port), runs_db=options.runs_db) as server:
        print(f"Warehouse training dashboard at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
