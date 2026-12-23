"""Serve the CUDA benchmark dashboard from SQLite with optional live results."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
import json
from pathlib import Path
import sqlite3
import sys
from urllib.parse import parse_qs, urlsplit

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard import db, history, live
from dashboard.priorities import model_name, priority_schedule, valid_weight


SITE = Path(__file__).resolve().parent / "static"
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/history.mjs": ("history.mjs", "text/javascript; charset=utf-8"),
    "/operators.mjs": ("operators.mjs", "text/javascript; charset=utf-8"),
    "/results.mjs": ("results.mjs", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


class DashboardHandler(BaseHTTPRequestHandler):
    def send_content(self, payload, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, document, status=200):
        payload = json.dumps(document, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_content(payload, "application/json; charset=utf-8", status)

    def results(self, *, include_commits=False, platform=None, protocol=None):
        with db.connect(self.server.db_path) as conn:
            catalog, all_runs = db.get_catalog(conn), db.get_runs(conn)
            opinfo_runs = db.get_opinfo_runs(conn, include_summary=False)
            baseline, weights = db.get_meta(conn, "baseline_progress"), db.get_weights(conn)
            commits = db.get_commits(conn) if include_commits else []
        if self.server.state_dirs:
            overlay = live.snapshot(self.server.state_dirs, catalog, (run["id"] for run in all_runs))
            all_runs = live.merge_runs(all_runs, overlay["runs"])
            baseline = overlay["baseline_progress"] or baseline
            if include_commits:
                commits = db.commit_records(db.observed_spans(all_runs), commits)
        platforms = db.available_platforms(all_runs, opinfo_runs)
        if platform == "all":
            active_platform = "all"
            runs = db.filter_runs(all_runs, protocol=protocol)
        else:
            default_plat = next((item["id"] for item in platforms if item["id"] == "cuda"),
                                platforms[0]["id"] if platforms else "cuda")
            active_platform = platform or default_plat
            runs = db.filter_runs(all_runs, platform=active_platform, protocol=protocol)
        if include_commits and active_platform != "all":
            observed_shas = {case.get("sha") for run in runs for case in run.get("cases", []) if case.get("sha")}
            commits = [c for c in commits if c.get("sha") in observed_shas]
        if active_platform != "cuda":
            baseline = None
        data = {
            "catalog": catalog,
            "runs": runs,
            "platforms": platforms,
            "active_platform": active_platform,
            "baseline_progress": baseline,
            "priorities": priority_schedule(catalog, runs, weights),
        }
        return data, commits

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in PAGES:
            name, content_type = PAGES[url.path]
            self.send_content((SITE / name).read_bytes(), content_type)
            return
        query = parse_qs(url.query, keep_blank_values=True)
        req_platform = (query.get("platform") or [None])[0] or None
        req_protocol = (query.get("protocol") or [None])[0] or None
        if url.path in {"/api/results", "/api/priorities"}:
            data, _ = self.results(platform=req_platform, protocol=req_protocol)
            self.send_json(data if url.path == "/api/results" else data["priorities"])
            return
        if url.path == "/api/opinfo":
            with db.connect(self.server.db_path) as conn:
                all_runs = db.get_runs(conn)
                op_runs = db.get_opinfo_runs(conn)
            platforms = db.available_platforms(all_runs, op_runs)
            if req_platform == "all":
                active_platform = "all"
                filtered = db.filter_opinfo_runs(op_runs, platform=None, protocol=req_protocol)
            else:
                default_plat = next((item["id"] for item in platforms if item["id"] == "cuda"),
                                    platforms[0]["id"] if platforms else "cuda")
                active_platform = req_platform or default_plat
                filtered = db.filter_opinfo_runs(op_runs, platform=active_platform, protocol=req_protocol)
            self.send_json({
                "runs": filtered,
                "platforms": platforms,
                "active_platform": active_platform,
            })
            return
        if url.path not in {"/api/commits", "/api/history", "/api/compare"}:
            self.send_error(404)
            return
        clean_query = {k: v for k, v in query.items() if k not in {"platform", "protocol"}}
        try:
            data, commits = self.results(include_commits=True, platform=req_platform, protocol=req_protocol)
            index = history.CommitHistory(data["catalog"], data["runs"], commits)
            if url.path == "/api/commits":
                response = index.timeline()
            elif url.path == "/api/history":
                if clean_query.keys() not in ({"case"}, {"model"}) or any(
                    len(values) != 1 or not values[0] for values in clean_query.values()
                ):
                    raise ValueError("Supply exactly one case or model")
                response = index.history(**{key: values[0] for key, values in clean_query.items()})
            else:
                if clean_query.keys() != {"base", "head"} or any(
                    len(values) != 1 or not values[0] for values in clean_query.values()
                ):
                    raise ValueError("Supply both base and head commit SHAs")
                response = index.compare(clean_query["base"][0], clean_query["head"][0])
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
            return
        self.send_json(response)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/priorities":
            self.send_error(404)
            return
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        try:
            loopback = (ip_address(self.client_address[0]).is_loopback
                        and urlsplit(f"//{host}").hostname in {"localhost", "127.0.0.1", "::1"})
        except ValueError:
            loopback = False
        if not loopback or (origin is not None and origin != f"http://{host}"):
            self.send_error(403)
            return
        with db.connect(self.server.db_path) as conn:
            models = {model_name(preset) for preset in db.get_catalog(conn)}
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2048 or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a JSON weight update")
            update = json.loads(self.rfile.read(length))
            if not isinstance(update, dict):
                raise ValueError("Expected a JSON object")
            model, weight = update.get("model"), update.get("weight")
            if not isinstance(model, str) or model not in models or not valid_weight(weight):
                raise ValueError("Expected a known model and nonnegative finite weight")
        except (ValueError, UnicodeError) as error:
            self.send_error(400, str(error))
            return
        post_query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        req_platform = update.get("platform") or (post_query.get("platform") or [None])[0] or None
        req_protocol = update.get("protocol") or (post_query.get("protocol") or [None])[0] or None
        db.update_weight(self.server.db_path, self.server.data_dir, model, weight)
        data, _ = self.results(platform=req_platform, protocol=req_protocol)
        self.send_json(data["priorities"])


def make_server(host, port, db_path, data_dir=None, labs=()):
    states = live.state_directories(labs)
    with db.connect(db_path) as conn:
        if db.get_meta(conn, "schema_version") != db.SCHEMA_VERSION:
            raise ValueError(f"{db_path} needs a database rebuild")
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    server.db_path = db_path
    server.data_dir = data_dir or db_path.parent
    server.state_dirs = states
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--data-dir", type=Path, help="JSON directory (defaults to the database directory)")
    parser.add_argument("--lab", type=Path, action="append", default=[])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18761)
    args = parser.parse_args()
    path = args.db or (args.data_dir or db.DEFAULT_DATA) / "benchmark.db"
    try:
        with make_server(args.host, args.port, path, data_dir=args.data_dir, labs=args.lab) as server:
            print(f"Serving {path} on {args.host}:{server.server_port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
