#!/usr/bin/env python3
"""
Smart Store Camera
==================
Local-first retail camera analytics with face recognition.

Features
--------
- Face detection + recognition from a webcam or IP/RTSP camera
- Visit counting per person (how many times each customer entered)
- Dwell-time measurement per visit (how long each customer stays)
- Ban-list: instant console alert + snapshot when a flagged person appears
- SQLite event log + tiny web dashboard with daily stats

Everything runs on-device. No video or biometric data leaves the machine.

Quick start
-----------
    pip install -r requirements.txt
    mkdir -p known_faces
    # put one clear photo per known person in known_faces/ (file name = name)
    # optionally add banned names (one per line) to banlist.txt
    python app.py --camera 0                 # webcam with preview window
    python app.py --camera rtsp://user:pass@192.168.1.10/stream --no-display
    python app.py --dashboard                # stats at http://localhost:5000
"""

import argparse
import os
import sqlite3
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

try:
    import face_recognition
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "The 'face_recognition' package is required.\n"
        "Install it with:  pip install -r requirements.txt\n"
        f"(import error: {exc})"
    )


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description="Smart Store Camera - local face-recognition retail analytics")
    p.add_argument("--camera", default="0",
                   help="Camera source: webcam index (0) or stream URL (rtsp://..., http://...)")
    p.add_argument("--known-faces", default="known_faces",
                   help="Folder with one photo per known person (file-name stem = person name)")
    p.add_argument("--banlist", default="banlist.txt",
                   help="Text file with one banned name per line")
    p.add_argument("--db", default="visits.db", help="SQLite database file")
    p.add_argument("--alerts-dir", default="alerts",
                   help="Folder where ban-alert snapshots are saved")
    p.add_argument("--tolerance", type=float, default=0.55,
                   help="Face-match tolerance (lower = stricter)")
    p.add_argument("--frame-skip", type=int, default=2,
                   help="Run recognition every Nth frame (higher = faster)")
    p.add_argument("--track-timeout", type=float, default=5.0,
                   help="Seconds without seeing a face before its visit is closed")
    p.add_argument("--match-distance", type=float, default=70.0,
                   help="Max centroid distance (px) to keep tracking the same face")
    p.add_argument("--no-display", action="store_true",
                   help="Run headless (no preview window)")
    p.add_argument("--dashboard", action="store_true",
                   help="Run the stats web dashboard instead of the camera loop")
    p.add_argument("--port", type=int, default=5000, help="Dashboard port")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Storage (SQLite)
# --------------------------------------------------------------------------- #

SCHEMA = """
CREATE TABLE IF NOT EXISTS visits (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    identity    TEXT NOT NULL,
    entered_at  TEXT NOT NULL,
    exited_at   TEXT,
    dwell_sec   REAL,
    is_banned   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    type        TEXT NOT NULL,          -- entry | exit | ban_alert
    identity    TEXT,
    detail      TEXT
);
"""


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Store:
    """Tiny SQLite wrapper for visits and events."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def open_visit(self, identity, is_banned=False):
        cur = self.db.execute(
            "INSERT INTO visits (identity, entered_at, is_banned) VALUES (?, ?, ?)",
            (identity, now_str(), 1 if is_banned else 0),
        )
        self.db.commit()
        self.log_event("entry", identity, "customer entered")
        return cur.lastrowid

    def update_visit_identity(self, visit_id, identity, is_banned=False):
        self.db.execute(
            "UPDATE visits SET identity = ?, is_banned = ? WHERE id = ?",
            (identity, 1 if is_banned else 0, visit_id),
        )
        self.db.commit()

    def close_visit(self, visit_id, dwell_sec):
        self.db.execute(
            "UPDATE visits SET exited_at = ?, dwell_sec = ? WHERE id = ?",
            (now_str(), round(dwell_sec, 1), visit_id),
        )
        self.db.commit()

    def log_event(self, type_, identity, detail=""):
        self.db.execute(
            "INSERT INTO events (ts, type, identity, detail) VALUES (?, ?, ?, ?)",
            (now_str(), type_, identity, detail),
        )
        self.db.commit()

    def today_stats(self):
        cur = self.db.cursor()
        visits_today = cur.execute(
            "SELECT COUNT(*) FROM visits "
            "WHERE date(entered_at) = date('now', 'localtime')"
        ).fetchone()[0]
        unique_today = cur.execute(
            "SELECT COUNT(DISTINCT identity) FROM visits "
            "WHERE date(entered_at) = date('now', 'localtime')"
        ).fetchone()[0]
        avg_dwell = cur.execute(
            "SELECT AVG(dwell_sec) FROM visits "
            "WHERE date(entered_at) = date('now', 'localtime') AND dwell_sec IS NOT NULL"
        ).fetchone()[0]
        open_now = cur.execute(
            "SELECT COUNT(*) FROM visits WHERE exited_at IS NULL"
        ).fetchone()[0]
        ban_alerts = cur.execute(
            "SELECT COUNT(*) FROM events "
            "WHERE type = 'ban_alert' AND date(ts) = date('now', 'localtime')"
        ).fetchone()[0]
        per_person = cur.execute(
            "SELECT identity, COUNT(*) AS entries, "
            "       ROUND(AVG(dwell_sec), 1) AS avg_dwell "
            "FROM visits "
            "WHERE date(entered_at) = date('now', 'localtime') "
            "GROUP BY identity ORDER BY entries DESC"
        ).fetchall()
        recent = cur.execute(
            "SELECT ts, type, identity, detail FROM events "
            "ORDER BY id DESC LIMIT 25"
        ).fetchall()
        return {
            "visits_today": visits_today,
            "unique_customers_today": unique_today,
            "avg_dwell_sec": round(avg_dwell or 0, 1),
            "customers_inside_now": open_now,
            "ban_alerts_today": ban_alerts,
            "per_person": [
                {"identity": r[0], "entries": r[1], "avg_dwell_sec": r[2]}
                for r in per_person
            ],
            "recent_events": [
                {"ts": r[0], "type": r[1], "identity": r[2], "detail": r[3]}
                for r in recent
            ],
        }


# --------------------------------------------------------------------------- #
# Faces: registration, ban-list, matching
# --------------------------------------------------------------------------- #

def load_known_faces(folder):
    """Return (encodings, names) from one photo per person in *folder*."""
    encodings, names = [], []
    if not os.path.isdir(folder):
        print(f"[info] known-faces folder '{folder}' not found - "
              "everyone will be tracked as Visitor-N until you add photos")
        return encodings, names
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        image = face_recognition.load_image_file(os.path.join(folder, fname))
        encs = face_recognition.face_encodings(image)
        if not encs:
            print(f"[warn] no face found in {fname}; skipped")
            continue
        encodings.append(encs[0])
        name = os.path.splitext(fname)[0]
        names.append(name)
        print(f"[info] registered known face: {name}")
    return encodings, names


def load_banlist(path):
    banned = set()
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    banned.add(line.lower())
    if banned:
        print(f"[info] ban-list loaded: {', '.join(sorted(banned))}")
    return banned


def match_name(encoding, known_encodings, known_names, tolerance):
    """Best-match known name for a face encoding, or None."""
    if not known_encodings:
        return None
    matches = face_recognition.compare_faces(known_encodings, encoding, tolerance)
    if not any(matches):
        return None
    distances = face_recognition.face_distance(known_encodings, encoding)
    best = int(np.argmin(distances))
    return known_names[best] if matches[best] else None


# --------------------------------------------------------------------------- #
# Tracking: follow faces across frames, resolve stable identities
# --------------------------------------------------------------------------- #

class Track:
    _next_id = 1

    def __init__(self, centroid):
        self.id = Track._next_id
        Track._next_id += 1
        self.centroid = centroid
        self.votes = Counter()      # recognized-name votes across frames
        self.identity = None        # resolved stable identity
        self.first_seen = time.time()
        self.last_seen = self.first_seen
        self.visit_id = None
        self.ban_alerted = False

    @property
    def dwell(self):
        return time.time() - self.first_seen


def update_tracks(tracks, detections, max_distance):
    """Greedy centroid matching. *detections*: list of (centroid, name, box)."""
    unmatched_tracks = list(tracks)
    updated = []
    for centroid, name, box in detections:
        best, best_dist = None, None
        for tr in unmatched_tracks:
            dist = float(np.linalg.norm(np.array(tr.centroid) - np.array(centroid)))
            if dist <= max_distance and (best_dist is None or dist < best_dist):
                best, best_dist = tr, dist
        if best is None:
            best = Track(centroid)
            tracks.append(best)
        else:
            unmatched_tracks.remove(best)
        best.centroid = centroid
        best.box = box
        best.last_seen = time.time()
        if name:
            best.votes[name] += 1
        updated.append(best)
    return tracks


def resolve_identity(track):
    """Stable identity = most-voted recognized name, else Visitor-<id>."""
    if track.votes:
        return track.votes.most_common(1)[0][0]
    return f"Visitor-{track.id:03d}"


# --------------------------------------------------------------------------- #
# Camera loop
# --------------------------------------------------------------------------- #

def run_camera(args):
    known_enc, known_names = load_known_faces(args.known_faces)
    banned = load_banlist(args.banlist)
    store = Store(args.db)
    os.makedirs(args.alerts_dir, exist_ok=True)

    src = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"[error] could not open camera source: {args.camera}")

    tracks = []
    frame_i = 0
    scale = 0.5  # recognition runs on a downscaled frame for speed
    print("[info] camera running - press 'q' in the preview window to quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[warn] frame grab failed; retrying...")
                time.sleep(0.5)
                continue
            frame_i += 1
            now = time.time()

            if frame_i % args.frame_skip == 0:
                small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                locs = face_recognition.face_locations(rgb, model="hog")
                encs = face_recognition.face_encodings(rgb, locs)
                detections = []
                for (top, right, bottom, left), enc in zip(locs, encs):
                    name = match_name(enc, known_enc, known_names, args.tolerance)
                    k = 1.0 / scale
                    box = (int(left * k), int(top * k), int(right * k), int(bottom * k))
                    centroid = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
                    detections.append((centroid, name, box))
                tracks = update_tracks(tracks, detections, args.match_distance)

                for tr in tracks:
                    identity = resolve_identity(tr)
                    is_banned = identity.lower() in banned
                    if tr.visit_id is None:
                        tr.visit_id = store.open_visit(identity, is_banned)
                        tr.identity = identity
                        print(f"[entry] {identity} entered")
                    elif identity != tr.identity:
                        tr.identity = identity
                        store.update_visit_identity(tr.visit_id, identity, is_banned)
                    if is_banned and not tr.ban_alerted:
                        tr.ban_alerted = True
                        snap = os.path.join(
                            args.alerts_dir,
                            f"{datetime.now():%Y%m%d_%H%M%S}_{identity}.jpg",
                        )
                        cv2.imwrite(snap, frame)
                        store.log_event("ban_alert", identity,
                                        f"banned person detected; snapshot {snap}")
                        print(f"[ALERT] banned person detected: {identity} "
                              f"(snapshot saved to {snap})")

            # close visits for tracks that disappeared
            for tr in list(tracks):
                if now - tr.last_seen > args.track_timeout:
                    if tr.visit_id is not None:
                        store.close_visit(tr.visit_id, tr.dwell)
                        store.log_event("exit", tr.identity,
                                        f"visit lasted {tr.dwell:.0f}s")
                        print(f"[exit] {tr.identity} left after {tr.dwell:.0f}s")
                    tracks.remove(tr)

            if not args.no_display:
                for tr in tracks:
                    x1, y1, x2, y2 = tr.box
                    label = f"{tr.identity or '...'} {tr.dwell:.0f}s"
                    color = (0, 0, 255) if (tr.identity or "").lower() in banned else (0, 200, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.imshow("Smart Store Camera (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\n[info] stopping...")
    finally:
        for tr in tracks:  # close any open visits on shutdown
            if tr.visit_id is not None:
                store.close_visit(tr.visit_id, tr.dwell)
        cap.release()
        cv2.destroyAllWindows()
        print("[info] done.")


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #

PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Store Camera - dashboard</title>
<style>
body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:24px}
h1{font-size:22px;margin:0 0 16px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:20px}
.card{background:#1d1d1d;border:1px solid #333;border-radius:10px;padding:14px}
.card .v{font-size:28px;font-weight:700}
.card .l{font-size:12px;color:#999;margin-top:4px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:8px;border-bottom:1px solid #2a2a2a}
th{color:#999;font-weight:600}
.alert{color:#ff6b6b;font-weight:700}
h2{font-size:16px;margin:24px 0 8px}
</style></head><body>
<h1>&#128065; Smart Store Camera - today</h1>
<div class="cards" id="cards"></div>
<h2>Entries per person</h2>
<table><thead><tr><th>Person</th><th>Entries</th><th>Avg dwell</th></tr></thead>
<tbody id="people"></tbody></table>
<h2>Recent events</h2>
<table><thead><tr><th>Time</th><th>Event</th><th>Person</th><th>Detail</th></tr></thead>
<tbody id="events"></tbody></table>
<script>
async function tick(){
  const s = await (await fetch('/api/stats')).json();
  const cards = [
    [s.visits_today, 'visits today'],
    [s.unique_customers_today, 'unique customers'],
    [s.avg_dwell_sec + 's', 'avg dwell time'],
    [s.customers_inside_now, 'inside now'],
    [s.ban_alerts_today, 'ban alerts today'],
  ];
  document.getElementById('cards').innerHTML = cards.map(c =>
    `<div class="card"><div class="v">${c[0]}</div><div class="l">${c[1]}</div></div>`).join('');
  document.getElementById('people').innerHTML = s.per_person.map(p =>
    `<tr><td>${p.identity}</td><td>${p.entries}</td><td>${p.avg_dwell_sec ?? '-'}s</td></tr>`).join('');
  document.getElementById('events').innerHTML = s.recent_events.map(e =>
    `<tr><td>${e.ts}</td><td class="${e.type === 'ban_alert' ? 'alert' : ''}">${e.type}</td>` +
    `<td>${e.identity ?? ''}</td><td>${e.detail ?? ''}</td></tr>`).join('');
}
tick(); setInterval(tick, 5000);
</script></body></html>
"""


def run_dashboard(args):
    try:
        from flask import Flask, jsonify, render_template_string
    except ImportError:  # pragma: no cover
        raise SystemExit("Flask is required for the dashboard: pip install Flask")
    store = Store(args.db)
    app = Flask(__name__)

    @app.route("/api/stats")
    def stats():
        return jsonify(store.today_stats())

    @app.route("/")
    def index():
        return render_template_string(PAGE)

    print(f"[info] dashboard at http://localhost:{args.port}")
    app.run(host="0.0.0.0", port=args.port)


# --------------------------------------------------------------------------- #

def main():
    args = parse_args()
    if args.dashboard:
        run_dashboard(args)
    else:
        run_camera(args)


if __name__ == "__main__":
    main()
