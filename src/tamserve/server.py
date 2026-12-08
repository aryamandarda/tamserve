"""`tamserve serve`: cameras tracked by what you name, behind a web page and a web API.

A Router with a door. Give it a camera's address and what to find there; watch the
camera on the page with everything found drawn in; read what it sees as a stream of
events from any language. Nothing here tracks: the workers do, and video never
leaves them except as the small pictures a viewer asks for.

  GET    /                                 the page
  GET    /api/cameras                      every camera and worker, and how each is doing
  PUT    /api/cameras/<name>               add a camera or change it: {"source": "rtsp://...", "track": ["person"]}
  DELETE /api/cameras/<name>               remove it
  GET    /api/events                       what every camera sees, frame by frame, as server-sent events;
                                           ?camera=<name> for one, ?masks=1 to get each object's mask too
  GET    /api/cameras/<name>/live.mjpg     the camera with what is tracked drawn on it, as any browser plays it
  GET    /api/cameras/<name>/picture.jpg   one such picture
  GET    /api/live.mjpg                    every camera's pictures in one answer, each marked with its camera
"""
from __future__ import annotations

import collections
import contextlib
import hmac
import importlib.util
import json
import logging
import os
import queue
import re
import signal
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlunsplit

from tamserve import wire
from tamserve.models import MODELS
from tamserve.router import Router
from tamserve.worker import _NETWORK

log = logging.getLogger("tamserve")

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")  # a camera's name: it is part of its address here
_EVERY, _WIDTH = 0.1, 960   # a viewer's pictures: seconds between them, and their width in pixels
_BODY_MAX = 1 << 16         # bytes in a request's body
_STREAMS = 64               # events and live pictures being sent at once
_BEHIND = 256               # events a listener may fall behind by before the oldest are dropped
_QUIET = 15.0               # seconds a stream stays silent before a sign of life is sent
_LOCAL = ("127.0.0.1", "localhost", "::1")


def _masked(source: str) -> str:
    """A camera's address without the name and password it may hold, before the host or after a question mark."""
    try:
        parts = urlsplit(source)
        hidden = "***@" if parts.username or parts.password else ""
        return urlunsplit(parts._replace(netloc=hidden + parts.netloc.rpartition("@")[2],
                                         query="***" if parts.query else "", fragment=""))
    except ValueError:  # not an address urlsplit can read: nothing of it is shown
        return "***"


class Cameras:
    """The cameras being served: what was asked for, what the router says of them, and
    everyone listening."""

    def __init__(self, router, saved: Path | None = None):
        self.router, self.saved = router, None
        self.lock = threading.RLock()
        self.asked: dict = {}     # name -> {"source", "track", "look_every"}
        self.counts: dict = {}    # name -> {what was named: how many are in view}
        self.pictures: dict = {}  # name -> (a number that grows with each picture, the JPEG)
        self.drawn = threading.Condition()
        self.watching: collections.Counter = collections.Counter()  # name -> viewers of its pictures
        self.everything = 0        # viewers of every camera's pictures
        self.drawing: set = set()  # the cameras whose worker has been asked for pictures
        self.listeners: dict = {}  # a listener's queue -> (whether it wants masks, the cameras it wants or None)
        self.streams = threading.BoundedSemaphore(_STREAMS)
        self.closing = threading.Event()
        self.count = 0             # pictures so far
        if saved is not None and saved.exists():
            for name, camera in json.loads(saved.read_text()).items():
                try:
                    self.put(name, camera)
                except Exception as e:  # one bad entry must not keep the others out
                    log.warning("camera %s from %s was not added: %s", name, saved, e)
        self.saved = saved  # only now: the file is not written over while it is being read
        threading.Thread(target=self._pump, daemon=True).start()

    def put(self, name: str, wanted: dict) -> dict:
        """Add a camera, or change what one is asked for. A new source starts it afresh."""
        if not _NAME.fullmatch(name):
            raise ValueError("a camera's name is 1 to 64 letters, digits, dots, dashes or underscores")
        if not isinstance(wanted, dict):
            raise ValueError('send what the camera should be, such as {"source": "rtsp://...", "track": ["person"]}')
        with self.lock:
            old = self.asked.get(name)
            source = wanted.get("source", old and old["source"])
            track = wanted.get("track", old["track"] if old else [])
            look_every = wanted.get("look_every", old["look_every"] if old else 3)
            track = [track] if isinstance(track, str) else track
            if not isinstance(source, str) or not source.strip():
                raise ValueError('a camera needs "source": its address, such as rtsp://...')
            if not isinstance(track, list) or len(track) > 16 or not all(
                    isinstance(t, str) and 0 < len(t.strip()) <= 100 for t in track):
                raise ValueError('"track" is up to 16 things to find, each a few words')
            if type(look_every) is not int or look_every < 1:
                raise ValueError('"look_every" is a whole number of frames, at least 1')
            track = list(dict.fromkeys(t.strip() for t in track))
            if old is not None and old["source"] != source:
                self.remove(name)
                old = None
            if old is None:
                live = source.lower().startswith(_NETWORK)  # a file is tracked frame by frame, to its end
                self.router.add_camera(name, source, skip=live, track=track, look_every=look_every)
                self.counts.pop(name, None)
            else:
                self.router.track(name, track, look_every=look_every)
            self.asked[name] = {"source": source, "track": track, "look_every": look_every}
            self._drawn_for([name])
            self._save()
            return self.about(name)

    def remove(self, name: str) -> None:
        with self.lock:
            del self.asked[name]  # KeyError if there is none
            self.counts.pop(name, None)
            self.drawing.discard(name)
            self._save()
            with contextlib.suppress(KeyError):
                self.router.remove_camera(name)
        with self.drawn:
            self.pictures.pop(name, None)
            self.drawn.notify_all()

    def about(self, name=None) -> dict:
        """One camera, or with no name every camera and worker: what was asked, and how it is doing."""
        status = self.router.status()
        with self.lock:
            cameras = {n: {**asked, "source": _masked(asked["source"]), "in_view": self.counts.get(n, {}),
                           **{k: v for k, v in status["cameras"].get(n, {}).items() if k not in ("objects", "names")}}
                       for n, asked in self.asked.items()}
        return cameras[name] if name is not None else {"cameras": cameras, "workers": status["workers"]}

    @contextlib.contextmanager
    def watched(self, name: str | None = None):
        """While someone watches a camera, its worker draws pictures of it. No name: every camera."""
        with self.lock:
            if name is not None and name not in self.asked:
                raise KeyError(name)
            self.watching[name] += 1
            self.everything = self.watching[None]
            self._drawn_for([name] if name is not None else self.asked)
        try:
            yield
        finally:
            with self.lock:
                self.watching[name] -= 1
                self.everything = self.watching[None]
                self._drawn_for([name] if name is not None else self.asked)

    def _drawn_for(self, names):
        """Asks for pictures of those of `names` that someone is watching, and stops the rest. Under the lock."""
        for name in list(names):
            wanted = name in self.asked and bool(self.everything or self.watching[name])
            if wanted and name not in self.drawing:
                with self.drawn:
                    self.pictures.pop(name, None)  # one drawn for an earlier viewer is not shown as now
                self.router.pictures(name, _EVERY, _WIDTH)
                self.drawing.add(name)
            elif not wanted and name in self.drawing:
                self.drawing.discard(name)
                self.router.pictures(name, None)

    def pictures_after(self, name, seen: int, timeout: float):
        """The pictures drawn since the one numbered `seen`, oldest first, as (number, camera, JPEG):
        of one camera, or with no name of every camera. Empty if none came in time; None if the
        camera has gone."""
        def gone():
            return self.closing.is_set() or (name is not None and name not in self.asked)

        def new():
            return sorted((k, n, drawn) for n, (k, drawn) in self.pictures.items() if k > seen and name in (None, n))

        with self.drawn:
            self.drawn.wait_for(lambda: gone() or new(), timeout)
            return None if gone() else new()

    @contextlib.contextmanager
    def listening(self, masks: bool, cameras=None):
        """A queue of (kind, event) as they happen, of `cameras` or of all; the oldest are dropped if it is not read."""
        events: queue.Queue = queue.Queue(maxsize=_BEHIND)
        with self.lock:
            self.listeners[events] = (masks, cameras)
        try:
            yield events
        finally:
            with self.lock:
                del self.listeners[events]

    def close(self):
        self.closing.set()
        with self.drawn:
            self.drawn.notify_all()

    def _save(self):
        if self.saved is None:
            return
        # Addresses can hold passwords: the file is the owner's alone, and never half written.
        part = self.saved.with_name(self.saved.name + ".part")
        with open(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as fh:
            json.dump(self.asked, fh, indent=1)
        os.replace(part, self.saved)

    def _pump(self):
        """The router's updates, turned into pictures for viewers and events for listeners."""
        for u in self.router.results():
            try:
                self._take(u)
            except Exception:  # one update that cannot be told must not end the telling
                log.exception("an update from camera %s was dropped", u.camera)
        self.close()

    def _take(self, u):
        if u.camera not in self.asked:
            return  # the last words of a camera that has been removed
        if u.picture is not None:
            with self.drawn:
                self.count += 1
                self.pictures[u.camera] = (self.count, u.picture)
                self.drawn.notify_all()
            return
        if u.names is not None:
            objects = [{"id": obj, "name": u.names[obj], "box": list(mask.box), "area": mask.area}
                       for obj, mask in u.masks.items() if mask.box]
            kind, event = "frame", {"camera": u.camera, "frame": u.frame, "time": u.time, "objects": objects}
        elif u.status or u.error:
            kind, event = "status", {"camera": u.camera, "status": u.status or "error", "detail": u.error}
        else:
            return
        with self.lock:
            if kind == "frame":
                self.counts[u.camera] = dict(collections.Counter(o["name"] for o in objects))
            listeners = [(events, masks) for events, (masks, cameras) in self.listeners.items()
                         if cameras is None or u.camera in cameras]
        full = None
        for events, masks in listeners:
            if masks and kind == "frame":
                if full is None:  # worked out once, and only when someone wants this camera's
                    full = {**event, "objects": [{**o, "mask": u.masks[o["id"]].coco()} for o in objects]}
                item = (kind, full)
            else:
                item = (kind, event)
            while True:
                try:
                    events.put_nowait(item)
                    break
                except queue.Full:
                    with contextlib.suppress(queue.Empty):
                        events.get_nowait()


class _Handler(BaseHTTPRequestHandler):
    server_version = "tamserve"
    timeout = 30  # seconds a caller may say nothing, or take nothing of what is sent, before it is let go

    def log_request(self, code="-", size="-"):  # not every picture and every poll of the page, and never a token
        if self.command != "GET" or not str(getattr(code, "value", code)).startswith("2"):
            log.info("%s %s %s %s", self.address_string(), self.command, urlsplit(getattr(self, "path", "")).path, code)

    def log_message(self, format, *args):
        log.info("%s %s", self.address_string(), re.sub(r"token=[^&\s\"']+", "token=***", format % args))

    def do_GET(self):
        self._serve()

    def do_PUT(self):
        self._serve()

    def do_DELETE(self):
        self._serve()

    def _serve(self):
        app, url = self.server.app, urlsplit(self.path)
        query = parse_qs(url.query)
        try:
            if not self._allowed(query):
                return
            path = [p for p in url.path.split("/") if p]
            if self.command == "GET" and not path:
                return self._send(HTTPStatus.OK, self.server.page, "text/html; charset=utf-8")
            if path == ["api", "events"] and self.command == "GET":
                return self._events(query)
            if path == ["api", "live.mjpg"] and self.command == "GET":
                return self._pictures(None, once=False)
            if path[:2] != ["api", "cameras"] or len(path) > 4:
                raise LookupError
            if len(path) == 2 and self.command == "GET":
                return self._json(app.about())
            if len(path) == 3 and self.command == "GET":
                return self._json(app.about(path[2]))
            if len(path) == 3 and self.command == "PUT":
                return self._json(app.put(path[2], self._body()))
            if len(path) == 3 and self.command == "DELETE":
                app.remove(path[2])
                return self._json({})
            if len(path) == 4 and self.command == "GET" and path[3] in ("live.mjpg", "picture.jpg"):
                return self._pictures(path[2], once=path[3] == "picture.jpg")
            raise LookupError
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass  # whoever asked has gone, or stopped taking what was sent
        except (KeyError, LookupError):
            self._json({"error": "there is nothing at this address"}, HTTPStatus.NOT_FOUND)
        except ValueError as e:
            self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        except Exception as e:
            log.exception("a request failed")
            self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _allowed(self, query) -> bool:
        """Whether this request may be served; if not, it has been answered."""
        token, host = self.server.token, (self.headers.get("Host") or "")
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != host:  # another site's page, in a browser that can reach us
            self._json({"error": "requests from other sites are not served"}, HTTPStatus.FORBIDDEN)
            return False
        if token is None:
            # Open on this machine only. A page elsewhere can make a browser here call a name
            # that it then points at 127.0.0.1; such a request still carries that name as its Host.
            if host.rpartition(":")[0].strip("[]") not in _LOCAL and host.strip("[]") not in _LOCAL:
                self._json({"error": "this server answers on this machine only"}, HTTPStatus.FORBIDDEN)
                return False
            return True
        given = query.get("token", [""])[0]
        if given and hmac.compare_digest(given.encode(), token):
            # Kept by the browser from here on, so the address bar and the page's own requests need not carry it.
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", urlsplit(self.path).path)
            self.send_header("Set-Cookie", f"{self._cookie()}={given}; Path=/; HttpOnly; SameSite=Strict")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        sent = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        for part in self.headers.get("Cookie", "").split(";"):
            if part.strip().startswith(self._cookie() + "="):
                sent = sent or part.strip().partition("=")[2]
        if sent and hmac.compare_digest(sent.encode(), token):
            return True
        self._json({"error": "this server needs its token: send it as 'Authorization: Bearer <token>', "
                             "or open the page once with ?token=<token>"}, HTTPStatus.UNAUTHORIZED)
        return False

    def _cookie(self):
        return f"tamserve_{self.server.server_address[1]}"  # a browser shares cookies between a machine's ports

    def _body(self):
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            raise ValueError("send JSON, with 'Content-Type: application/json'")
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= _BODY_MAX:
            raise ValueError("the request's body is missing or too large")
        try:
            return json.loads(self.rfile.read(size))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("the request's body is not JSON") from None

    def _json(self, body, status=HTTPStatus.OK):
        self._send(status, json.dumps(body).encode(), "application/json")

    def _send(self, status, body, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    @contextlib.contextmanager
    def _stream(self, kind):
        """A response that goes on until either side stops. Too many at once: this one is turned away."""
        if not self.server.app.streams.acquire(blocking=False):
            self._json({"error": "too many streams are open"}, HTTPStatus.SERVICE_UNAVAILABLE)
            yield False
            return
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")  # a proxy in front must pass each piece on as it comes
            self.end_headers()
            yield True
        finally:
            self.server.app.streams.release()

    def _events(self, query):
        app = self.server.app
        masks = query.get("masks", ["0"])[0] not in ("", "0", "false")
        with app.listening(masks, query.get("camera")) as events, self._stream("text/event-stream") as open_:
            while open_ and not app.closing.is_set():
                try:
                    kind, event = events.get(timeout=_QUIET)
                except queue.Empty:
                    self.wfile.write(b": still here\n\n")  # also how a listener that has gone is noticed
                    continue
                self.wfile.write(f"event: {kind}\ndata: {json.dumps(event)}\n\n".encode())

    def _pictures(self, name, once):
        app = self.server.app
        with app.watched(name):
            if once:
                found = app.pictures_after(name, 0, timeout=10)
                if not found:
                    return self._json({"error": "no picture of it came in time"}, HTTPStatus.SERVICE_UNAVAILABLE)
                return self._send(HTTPStatus.OK, found[-1][2], "image/jpeg")
            with self._stream("multipart/x-mixed-replace; boundary=frame") as open_:
                seen, last = 0, []
                while open_:
                    found = app.pictures_after(name, seen, timeout=_QUIET)
                    if found is None:
                        return
                    # After a quiet spell the last one goes again: that is how a viewer that has gone is noticed.
                    for seen, camera, drawn in found or last:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nX-Camera: %b\r\n"
                                         b"Content-Length: %d\r\n\r\n%b\r\n" % (camera.encode(), len(drawn), drawn))
                    last = found[-1:] or last


def server(router, host: str, port: int, token: bytes | None = None, saved: Path | None = None):
    """The web server over `router`, ready for serve_forever(). token: the secret a caller
    must know, or None to answer callers on this machine only. saved: where cameras are kept."""
    if token is None and host not in _LOCAL:
        raise ValueError("answering beyond this machine needs a token: anyone who can reach it "
                         "can watch its cameras and point it at addresses")
    httpd = ThreadingHTTPServer((host, port), _Handler)
    httpd.daemon_threads = True
    httpd.app, httpd.token = Cameras(router, saved), token
    httpd.page = files("tamserve").joinpath("page.html").read_bytes()
    return httpd


def arguments(sub):
    s = sub.add_parser("serve", help="track cameras by what you name, behind a web page and a web API",
                       description=__doc__.partition("\n\n")[2].partition("\n\n")[0])
    s.set_defaults(run=run)
    s.add_argument("--listen", default="127.0.0.1:8000",
                   help="address and port to answer on; 0.0.0.0:8000 answers every network this machine is on, "
                        "and then needs --token-file")
    s.add_argument("--token-file", help="a file holding the secret a caller must know, at least 32 characters")
    s.add_argument("--cameras", metavar="FILE",
                   help="where the cameras are kept between runs; addresses can hold passwords, so keep it private")
    s.add_argument("--model", default="edgetam", choices=sorted(MODELS), help="what follows objects between looks")
    s.add_argument("--compile", nargs="?", const="best", default=None,
                   help="compile for speed: on its own for the fastest setup, or a torch.compile mode")
    s.add_argument("--still", action="store_true",
                   help="the cameras do not move: one whose picture has not changed is looked at rarely")
    s.add_argument("--sam3", metavar="FILE", help="SAM 3's weights, if not from Hugging Face")
    s.add_argument("--workers", nargs="+", default="local", metavar="WORKER",
                   help="where to track: devices of this machine (cuda:0, mps, cpu) and addresses of `tamserve worker "
                        "--names` on others (10.0.0.12:7300); every GPU of this machine if left out")
    s.add_argument("--worker-token-file", help="the secret the workers on other machines were started with")


def run(args):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s tamserve: %(message)s")
    host, _, port = args.listen.rpartition(":")
    try:
        token = wire.check_token(Path(args.token_file).read_bytes()) if args.token_file else None
        workers = wire.check_token(Path(args.worker_token_file).read_bytes()) if args.worker_token_file else None
    except (OSError, ValueError) as e:
        sys.exit(f"tamserve serve: {e}")
    if token is None and host.strip("[]") not in _LOCAL:
        sys.exit("tamserve serve: answering beyond this machine needs --token-file: anyone who can reach it "
                 "can watch its cameras and point it at addresses")
    if args.workers == ["local"]:
        args.workers = "local"
    if importlib.util.find_spec("cv2") is None:
        sys.exit("tamserve serve: reading cameras by their address needs OpenCV: pip install opencv-python-headless")
    names = {k: v for k, v in (("still", args.still), ("checkpoint", args.sam3)) if v} or True
    options = {"compile": {"best": True}.get(args.compile, args.compile)} if args.compile else {}
    log.info("starting the workers; with --compile this takes minutes the first time")
    try:
        router = Router(args.model, args.workers, token=workers, names=names, **options)
    except (RuntimeError, ValueError, OSError) as e:  # the worker's own output says more
        sys.exit(f"tamserve serve: {e}")
    httpd = server(router, host.strip("[]"), int(port), token, Path(args.cameras) if args.cameras else None)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=httpd.shutdown, daemon=True).start())
    log.info("serving on http://%s:%s", host, port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.app.close()
        httpd.server_close()
        router.close()
