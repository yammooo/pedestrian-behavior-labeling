"""Serve and score the local Euro-PVI binary annotation pilot."""

import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from urllib.parse import urlparse


def valid_labels(labels, length, *, allow_blank=True):
    allowed = (-1, 0, 1) if allow_blank else (0, 1)
    return (isinstance(labels, list) and len(labels) == length
            and all(type(value) is int and value in allowed for value in labels))


class Study:
    def __init__(self, directory, clock=None):
        self.root = Path(directory)
        self.clock = clock or (lambda: time.time_ns() // 1_000_000)
        raw = (self.root / "manifest.json").read_bytes()
        self.manifest_hash = sha256(raw).hexdigest()
        manifest = json.loads(raw)
        self.provenance = manifest["provenance"]
        self.tasks = {}
        self.media = {}
        for task in manifest["tasks"]:
            key = task["id"]
            n = len(task["initial"])
            if (not re.fullmatch(r"[a-zA-Z0-9_-]+", key) or key in self.tasks or n == 0
                    or task["condition"] not in ("manual", "assisted")
                    or not valid_labels(task["initial"], n) or not valid_labels(task["reference"], n)
                    or all(value == -1 for value in task["reference"])):
                raise ValueError("Invalid annotation task in manifest")
            fully_labeled = -1 not in task["initial"]
            if (fully_labeled != task["auto"] or
                    (task["condition"] == "manual" and any(v != -1 for v in task["initial"]))):
                raise ValueError("Invalid initial labels in manifest")
            if not task["auto"]:
                name = task["media"]
                if not re.fullmatch(r"[a-zA-Z0-9_-]+\.mp4", name or "") or name in self.media:
                    raise ValueError("Invalid annotation media in manifest")
                path = self.root / "media" / name
                if not path.is_file():
                    raise FileNotFoundError(path)
                self.media[name] = path
            self.tasks[key] = task

        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.root / "annotations.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS manifest (sha256 TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS trials (
                id TEXT PRIMARY KEY, state TEXT NOT NULL, labels TEXT NOT NULL,
                started_ms INTEGER, active_since_ms INTEGER, active_ms INTEGER DEFAULT 0,
                submitted_ms INTEGER
            );
            CREATE TABLE IF NOT EXISTS timing (id TEXT, event TEXT, utc_ms INTEGER);
        """)
        row = self.db.execute("SELECT sha256 FROM manifest").fetchone()
        if row is not None and row["sha256"] != self.manifest_hash:
            self.db.close()
            raise ValueError("Manifest differs from the one used to start this study")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO manifest VALUES (?)", (self.manifest_hash,))
            self.db.executemany("INSERT OR IGNORE INTO trials (id, state, labels) VALUES (?, ?, ?)", [
                (key, "auto" if task["auto"] else "waiting", json.dumps(task["initial"]))
                for key, task in self.tasks.items()
            ])

    def close(self):
        self.db.close()

    def _rows(self):
        return {row["id"]: row for row in self.db.execute("SELECT * FROM trials")}

    def _pending(self, rows):
        return next((key for key in self.tasks if rows[key]["state"] not in ("auto", "submitted")), None)

    def _view(self, now):
        rows = self._rows()
        key = self._pending(rows)
        if key is None:
            return {"phase": "done", "completed": 0, "total": 0, "task": None}
        task, row = self.tasks[key], rows[key]
        visible = [t["id"] for t in self.tasks.values()
                   if t["practice"] == task["practice"] and not t["auto"]]
        active_ms = row["active_ms"]
        if row["active_since_ms"] is not None:
            active_ms += max(0, now - row["active_since_ms"])
        return {"phase": "practice" if task["practice"] else "study",
                "completed": sum(rows[i]["state"] == "submitted" for i in visible),
                "total": len(visible),
                "task": {"id": key, "condition": task["condition"], "initial": task["initial"],
                         "labels": json.loads(row["labels"]), "media": "/media/" + task["media"],
                         "state": row["state"], "active_ms": active_ms}}

    def current(self):
        with self.lock:
            return self._view(self.clock())

    def change(self, action, body):
        if not isinstance(body, dict) or not isinstance(body.get("id"), str):
            raise ValueError("Expected a task ID")
        key = body["id"]
        with self.lock, self.db:
            now = self.clock()
            rows = self._rows()
            if key not in rows:
                raise ValueError("Unknown task")
            row = rows[key]
            state = row["state"]
            if action == "submit" and state == "submitted":
                if json.loads(row["labels"]) != body.get("labels"):
                    raise ValueError("This timeline has already been submitted")
                return self._view(now)
            if key != self._pending(rows):
                raise ValueError("This task is no longer open")
            if action in ("draft", "pause", "submit"):
                labels = body.get("labels")
                if not valid_labels(labels, len(self.tasks[key]["initial"]), allow_blank=action != "submit"):
                    raise ValueError("Complete the timeline before submitting" if action == "submit"
                                     else "Invalid timeline")
                if state != "active":
                    if action == "pause" and state == "paused" and json.loads(row["labels"]) == labels:
                        return self._view(now)
                    raise ValueError("Resume the task before editing or submitting")
                encoded = json.dumps(labels)

            if action == "ready" and state == "waiting":
                self.db.execute("UPDATE trials SET state='active', started_ms=?, active_since_ms=? WHERE id=?",
                                (now, now, key))
            elif action == "resume" and state == "paused":
                self.db.execute("UPDATE trials SET state='active', active_since_ms=? WHERE id=?", (now, key))
            elif action in ("ready", "resume"):
                return self._view(now)
            elif action == "draft":
                self.db.execute("UPDATE trials SET labels=? WHERE id=?", (encoded, key))
                return self._view(now)
            elif action in ("pause", "submit"):
                total = row["active_ms"] + max(0, now - row["active_since_ms"])
                new_state = "submitted" if action == "submit" else "paused"
                self.db.execute("""UPDATE trials SET state=?, labels=?, active_ms=?, active_since_ms=NULL,
                                   submitted_ms=? WHERE id=?""",
                                (new_state, encoded, total, now if action == "submit" else None, key))
            else:
                raise ValueError("Unknown action")
            self.db.execute("INSERT INTO timing VALUES (?, ?, ?)", (key, action, now))
            return self._view(now)

    def media_path(self, name):
        current = self.current()["task"]
        if current is None or current["media"] != "/media/" + name:
            return None
        return self.media.get(name)

    def reports(self):
        with self.lock:
            rows = self._rows()
            events = list(self.db.execute("SELECT * FROM timing ORDER BY rowid"))
        if self._pending(rows) is not None:
            raise ValueError("Finish the study queue before exporting results")
        practice, study = [], []
        for key, task in self.tasks.items():
            row = rows[key]
            result = {k: task[k] for k in ("id", "condition", "fold", "group", "pair", "locator", "auto", "initial")}
            result.update(labels=json.loads(row["labels"]), active_seconds=row["active_ms"] / 1000,
                          elapsed_seconds=0 if task["auto"] else (row["submitted_ms"] - row["started_ms"]) / 1000,
                          timing=[dict(event) for event in events if event["id"] == key])
            result["scored_timesteps"] = sum(y != -1 for y in task["reference"])
            (practice if task["practice"] else study).append(result)
        partitions = {
            "manual": [row for row in study if row["condition"] == "manual"],
            "assisted": [row for row in study if row["condition"] == "assisted"],
            "auto_accepted": [row for row in study if row["auto"]],
        }
        summary = {k: self._summarize(v) for k, v in partitions.items()}
        manual_seconds = summary["manual"]["mean_human_seconds"]
        summary["time_saved_percent"] = (100 * (1 - summary["assisted"]["mean_human_seconds"] / manual_seconds)
                                         if manual_seconds and partitions["assisted"] else None)
        identity = {"manifest_sha256": self.manifest_hash, "provenance": self.provenance}
        return identity | {"summary": summary, "tracks": study}, identity | {"tracks": practice}

    def _summarize(self, tracks):
        tn = fp = fn = tp = 0.0
        for track in tracks:
            labels = self.tasks[track["id"]]["reference"]
            weight = 1 / track["scored_timesteps"]
            for true, pred in zip(labels, track["labels"], strict=True):
                if true == 0 and pred == 0:
                    tn += weight
                elif true == 0:
                    fp += weight
                elif true == 1 and pred == 0:
                    fn += weight
                elif true == 1:
                    tp += weight
        count = len(tracks)
        return {"tracks": count, "scored_timesteps": sum(t["scored_timesteps"] for t in tracks),
                "mean_human_seconds": sum(t["active_seconds"] for t in tracks) / count if count else None,
                "error": (fp + fn) / (tn + fp + fn + tp) if count else None,
                "crossing_precision": tp / (tp + fp) if tp + fp else None,
                "crossing_recall": tp / (tp + fn) if tp + fn else None}


def handler(study):
    assets = Path(__file__).parent

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, data, mime, headers=None):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, data):
            self.send_bytes(status, json.dumps(data).encode(), "application/json")

        def local(self):
            hosts = {f"{host}:{self.server.server_port}" for host in ("127.0.0.1", "localhost")}
            host = self.headers.get("Host")
            return host in hosts and self.headers.get("Origin", f"http://{host}") == f"http://{host}"

        def do_GET(self):
            if not self.local():
                self.send_error(403)
                return
            path = urlparse(self.path).path
            if path == "/":
                self.send_bytes(200, (assets / "annotation_pilot.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/annotation_pilot.js":
                self.send_bytes(200, (assets / "annotation_pilot.js").read_bytes(), "text/javascript; charset=utf-8")
            elif path == "/api/current":
                self.send_json(200, study.current())
            elif path.startswith("/media/"):
                media = study.media_path(path.removeprefix("/media/"))
                if media is None:
                    self.send_error(404)
                else:
                    self.video(media)
            else:
                self.send_error(404)

        def video(self, path):
            request = self.headers.get("Range")
            if not request:
                self.send_bytes(200, path.read_bytes(), "video/mp4", {"Accept-Ranges": "bytes"})
                return
            match = re.fullmatch(r"bytes=(\d{0,16})-(\d{0,16})", request)
            size = path.stat().st_size
            if not match or not any(match.groups()):
                self.send_bytes(416, b"", "video/mp4", {"Content-Range": f"bytes */{size}"})
                return
            first, last = match.groups()
            start = int(first) if first else max(0, size - int(last))
            end = min(size - 1, int(last)) if first and last else size - 1
            if start > end:
                self.send_bytes(416, b"", "video/mp4", {"Content-Range": f"bytes */{size}"})
                return
            with path.open("rb") as source:
                source.seek(start)
                data = source.read(end - start + 1)
            self.send_bytes(206, data, "video/mp4",
                            {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{size}"})

        def do_POST(self):
            action = self.path.removeprefix("/api/")
            if not self.local():
                self.send_error(403)
                return
            if action not in ("ready", "draft", "pause", "resume", "submit"):
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 16384:
                    raise ValueError("Expected a JSON timeline")
                body = json.loads(self.rfile.read(length))
                self.send_json(200, study.change(action, body))
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "report"))
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    study = Study(args.study)
    try:
        if args.command == "report":
            report, practice = study.reports()
            for name, result in (("results.json", report), ("practice.json", practice)):
                path = args.study / name
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(result, indent=2) + "\n")
                temp.replace(path)
            print(json.dumps(report["summary"], indent=2))
            return
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler(study)) as http:
            print(f"Annotation pilot running at http://127.0.0.1:{http.server_port}", flush=True)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass
    finally:
        study.close()


if __name__ == "__main__":
    main()
