# Smart Store Camera (Cm)

Local-first AI camera system for shops and stores. It watches a camera feed and,
**entirely on-device** (no cloud, no video ever leaves the machine):

- **Face recognition** — identifies known people from photos you provide
- **Entry counting** — how many times each person entered the store
- **Dwell time** — how long each customer stays per visit
- **Ban-list alerts** — instant alert + photo snapshot when a flagged person appears
- **Web dashboard** — daily stats: visits, unique customers, avg dwell, alerts

## How it works

1. Each frame, faces are detected and encoded (dlib / `face_recognition`).
2. Encodings are matched against photos in `known_faces/` (file name = person name).
3. A centroid tracker follows each face across frames and assigns a stable identity
   (majority vote over recent recognitions; strangers become `Visitor-001`, …).
4. Every new track opens a **visit** in `visits.db`; when the face disappears for
   `--track-timeout` seconds the visit closes with its dwell time.
5. Names listed in `banlist.txt` trigger an immediate `ban_alert` event and save
   a snapshot into `alerts/`.

## Install

```bash
pip install -r requirements.txt
```

> **Note:** `face-recognition` needs `dlib`, which requires CMake and a C++
> compiler. On Debian/Ubuntu: `sudo apt install cmake build-essential`.
> On macOS: `brew install cmake`. Then `pip install -r requirements.txt`.

## Usage

```bash
mkdir -p known_faces
# add one clear photo per person: known_faces/ahmed.jpg, known_faces/sara.png ...

# (optional) ban list - one name per line, must match a known-face name
echo "john_doe" >> banlist.txt

# run with webcam
python app.py --camera 0

# run with an IP / RTSP camera, headless
python app.py --camera rtsp://user:pass@192.168.1.10/stream --no-display

# stats dashboard (in another terminal)
python app.py --dashboard
# open http://localhost:5000
```

Useful flags: `--tolerance` (stricter matching when lower),
`--frame-skip` (higher = faster), `--track-timeout`, `--db`, `--alerts-dir`.
Run `python app.py --help` for all options.

## Project layout

```
app.py              # camera loop + tracking + dashboard (single-file app)
requirements.txt    # Python dependencies
banlist.txt         # banned names, one per line
known_faces/        # one photo per known person (add your own, not committed)
alerts/             # ban-alert snapshots (created at runtime, git-ignored)
visits.db           # SQLite log of visits & events (created at runtime, git-ignored)
```

## Privacy & legal

Face recognition is regulated in many places. Before deploying:

- Check local laws on biometric data, employee/customer notification, and consent.
- Put up a visible notice that face analytics is in use.
- This project processes everything **locally** by design — but you are
  responsible for how and where you deploy it.

## Roadmap

- [ ] GPU / Coral TPU acceleration option
- [ ] Multi-camera support
- [ ] Heatmap of in-store movement
- [ ] Telegram / SMS alert hook for ban events
- [ ] Face re-identification without pre-registration (clustering)
