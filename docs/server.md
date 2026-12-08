# The server

`tamserve serve` tracks cameras by what you name on them, with no program to write. You give it each camera's address and what to find there. It shows every camera on a web page with what it found drawn in, and sends what each camera sees to any program that asks, in any language.

It is a [`Router`](several-gpus.md) with a web page and a web API in front, so everything a router does holds here: one model per GPU shared by every camera, cameras spread over the GPUs, and tracking that carries on when a camera drops or a worker stops.

## Start it

```bash
pip install "tamserve[sam3]" opencv-python-headless
hf auth login      # once: SAM 3's weights are gated, see the README
tamserve serve --compile
```

Then open `http://127.0.0.1:8000`. The first compiled start takes about 20 minutes and later ones about 80 seconds. Leave `--compile` out to try it: it is ready in about 15 seconds and runs at about three quarters of the speed.

One RTX 4090 tracks about 25 to 30 frames a second in all this way: 18 on one camera asked for two things, 4 on each of six, 2.5 on each of twelve. A look by SAM 3 is the cost, and each camera looks for itself, so more cameras share the same total. [Results](results.md#the-server) has the measurements, and what the server does when a camera drops or its worker dies.

## Add a camera

Type its name, its address and what to find into the page, or send the same from a program:

```bash
curl -X PUT http://127.0.0.1:8000/api/cameras/dock \
     -H 'Content-Type: application/json' \
     -d '{"source": "rtsp://user:password@10.0.0.20/stream1", "track": ["person", "forklift"]}'
```

Sending `{"track": ["pallet"]}` to a camera that is already there changes what it looks for while it runs, and the camera takes that up at its next look. `DELETE` on the same address removes it. An address is anything OpenCV can open on the machine that tracks it. A file works too, and is tracked frame by frame to its end.

## Read what it sees

`/api/events` is one long answer that never ends: a line for every frame of every camera, as [server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events), which browsers and most languages can read as they come.

```bash
curl -N http://127.0.0.1:8000/api/events
```

```
event: frame
data: {"camera": "dock", "frame": 1840, "time": 1796718183.8, "objects": [{"id": 3, "name": "forklift", "box": [412, 118, 561, 483], "area": 31250}]}
```

Each object has a number that stays with it while it is followed, the name it was found for, the box around it as left, top, right and bottom in pixels, and its area in pixels. A frame with nothing named in view still comes, with an empty list. `time` is when the frame was decoded, in seconds as `time.time()` counts them. Events of the kind `status` say when a camera's stream drops, comes back, moves to another GPU or ends.

Add `?camera=dock` for one camera, and `?masks=1` to get each object's exact outline as well, in the form COCO uses, which `pycocotools` decodes:

```python
import json, requests
from pycocotools import mask

for line in requests.get("http://127.0.0.1:8000/api/events?masks=1", stream=True).iter_lines():
    if line.startswith(b"data: "):
        event = json.loads(line[6:])
        for found in event.get("objects", []):
            pixels = mask.decode(found["mask"])  # height x width, 1 on the object
```

A listener that reads too slowly loses the oldest events, never the newest, and never slows the tracking.

## Watch it

`/api/cameras/dock/live.mjpg` is the camera with everything found drawn on it. It plays in a browser's `<img>` tag, in VLC, and in anything else that reads Motion JPEG, so it can go straight into a dashboard. `/api/cameras/dock/picture.jpg` is one such picture. The pictures are drawn only while someone is watching, up to ten a second and no wider than 960 pixels, by the worker that tracks the camera: video never leaves that worker otherwise.

## Every address

| | |
|---|---|
| `GET /` | the page |
| `GET /api/cameras` | every camera and every worker, and how each is doing |
| `GET /api/cameras/<name>` | one camera |
| `PUT /api/cameras/<name>` | add a camera, or change one: `source`, `track`, and `look_every`, the frames between its looks (3 if left out) |
| `DELETE /api/cameras/<name>` | remove it |
| `GET /api/events` | what every camera sees, frame by frame; `?camera=<name>`, `?masks=1` |
| `GET /api/cameras/<name>/live.mjpg` | the camera, with what is tracked drawn on it |
| `GET /api/cameras/<name>/picture.jpg` | one picture of it |

For each camera, `GET /api/cameras` gives what was asked of it, its state (`starting`, `tracking`, `reconnecting`, `waiting` or `ended`), frames tracked per second and how far behind the camera the answers are over the last 5 seconds, and how many of each name are in view. A camera's address never comes back with the user name and password it was given with.

## Answering more than this machine

As started above, the server answers only programs and browsers on its own machine. To reach it from elsewhere, give it a secret and tell it to listen on the network:

```bash
python -c "import secrets; print(secrets.token_hex(32))" > token
tamserve serve --compile --listen 0.0.0.0:8000 --token-file token
```

Programs then send the token with every request, as `Authorization: Bearer <token>`. For the page, open `http://<machine>:8000/?token=<token>` once, and the browser keeps it from then on.

Anyone who knows the token can watch the cameras and point the server at addresses, so treat it as a password. The server does not encrypt anything itself: on a network you do not control, put it behind a VPN, or behind a web server that adds HTTPS.

## Options

| if you want | do this |
|---|---|
| the cameras to still be there after a restart | `--cameras cameras.json`. The file holds their addresses, passwords included, and is readable only by you. |
| cameras that do not move to cost less | `--still`. A camera whose picture has not changed is looked at rarely and not followed, as with `Tracker(still=True)`. |
| more cameras on a GPU, each finding new things later | `"look_every": 15` when you add a camera: it is then looked at every 15th frame, not every 3rd |
| more accurate following, at a higher cost | `--model sam2.1-large` |
| GPUs on other machines as well | `--workers cuda:0 10.0.0.12:7300 --worker-token-file token`, with `tamserve worker --names` running on the other machines ([Several GPUs](several-gpus.md#gpus-on-other-machines)) |
| SAM 3's weights from a file | `--sam3 sam3.pt` |
