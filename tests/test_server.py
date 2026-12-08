import http.client
import io
import json
import os
import queue
import stat
import threading
import time

import numpy as np
import pytest
import torch
from PIL import Image

from tamserve import Router, server
from tamserve.wire import Update
from tamserve.worker import encode
from test_engine import RED, YELLOW
from test_tracker import ColourFinder

TOKEN = "a test token that is long enough"
DOCK = {"source": "rtsp://ann:secret@10.0.0.20/stream1", "track": ["person", "forklift"]}


class Told:
    """Stands in for a Router: notes what it is told, and sends the updates a test gives it."""

    def __init__(self):
        self.told, self.cameras, self.updates = [], {}, queue.Queue()

    def add_camera(self, camera, source, **how):
        self.told.append(("add_camera", camera, source, how))
        self.cameras[camera] = "starting"

    def remove_camera(self, camera):
        self.told.append(("remove_camera", camera))
        del self.cameras[camera]

    def track(self, camera, names, look_every=3):
        self.told.append(("track", camera, names, look_every))

    def pictures(self, camera, every=0.2, width=640):
        self.told.append(("pictures", camera, every))

    def status(self):
        about = {"worker": "cpu", "since": 0.0, "frames_per_s": 30.0, "delay_ms": 40.0, "last_frame": None}
        return {"cameras": {c: {**about, "state": s, "objects": [], "names": []} for c, s in self.cameras.items()},
                "workers": [{"worker": "cpu", "running": True, "busy": 0.5, "cameras": len(self.cameras)}]}

    def results(self):
        while (update := self.updates.get()) is not None:
            yield update


@pytest.fixture
def serving(tmp_path):
    """serving(router, token=None, saved=None) -> a function that calls that server."""
    started = []

    def serve(router, token=None, saved=None):
        httpd = server.server(router, "127.0.0.1", 0, token, saved)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        started.append(httpd)

        def call(method, path, body=None, headers=None, stream=False):
            """(status, what was sent back). stream: the open response, to read piece by piece."""
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=60)
            headers = dict(headers or {})
            if body is not None and not isinstance(body, bytes):
                body, headers = json.dumps(body).encode(), {"Content-Type": "application/json", **headers}
            conn.request(method, path, body, headers)
            answer = conn.getresponse()
            if stream:
                return answer
            data = answer.read()
            conn.close()
            return answer.status, json.loads(data) if answer.getheader("Content-Type") == "application/json" else data

        call.app = httpd.app
        return call

    yield serve
    for httpd in started:
        httpd.app.close()
        httpd.shutdown()
        httpd.server_close()


def _until(done, what="it"):
    deadline = time.time() + 30
    while not done():
        assert time.time() < deadline, f"{what} did not happen"
        time.sleep(0.01)


def _event(stream):
    """The next event of an open /api/events: (kind, what it says)."""
    kind = None
    while True:
        line = stream.fp.readline().decode().rstrip("\n")
        if line.startswith("event: "):
            kind = line[7:]
        elif line.startswith("data: "):
            return kind, json.loads(line[6:])


def _coco_area(mask):
    """The pixels on a mask in COCO's form, counted as pycocotools decodes it."""
    runs, x, shift, piece = [], 0, 0, 0
    for ch in mask["counts"].encode():
        piece = ch - 48
        x |= (piece & 0x1f) << shift
        shift += 5
        if not piece & 0x20:
            if piece & 0x10:
                x |= -1 << shift
            runs.append(x + (runs[-2] if len(runs) > 2 else 0))
            x = shift = 0
    assert sum(runs) == mask["size"][0] * mask["size"][1]
    return sum(runs[1::2])


def test_cameras_are_added_changed_and_removed(serving):
    router = Told()
    call = serving(router)
    status, dock = call("PUT", "/api/cameras/dock", DOCK)
    assert status == 200 and dock["track"] == ["person", "forklift"] and dock["state"] == "starting"
    assert dock["source"] == "rtsp://***@10.0.0.20/stream1"  # never the name and password it was given with
    assert server._masked("http://10.0.0.9/video.cgi?user=ann&pwd=secret") == "http://10.0.0.9/video.cgi?***"
    assert server._masked("rtsp://host[/x") == "***" and server._masked("/videos/dock.mp4") == "/videos/dock.mp4"
    assert router.told == [("add_camera", "dock", DOCK["source"],
                            {"skip": True, "track": ["person", "forklift"], "look_every": 3})]
    assert call("PUT", "/api/cameras/dock", {"track": "pallet", "look_every": 5})[1]["track"] == ["pallet"]
    assert router.told[-1] == ("track", "dock", ["pallet"], 5)  # what it finds changes while it runs
    call("PUT", "/api/cameras/dock", {"source": "/videos/dock.mp4"})
    assert router.told[-2:] == [("remove_camera", "dock"), ("add_camera", "dock", "/videos/dock.mp4", {
        "skip": False, "track": ["pallet"], "look_every": 5})]  # a new source starts it afresh; a file is not skipped
    status, everything = call("GET", "/api/cameras")
    assert list(everything["cameras"]) == ["dock"] and everything["workers"][0]["busy"] == 0.5
    assert call("GET", "/api/cameras/dock")[1] == everything["cameras"]["dock"]
    router.add_camera = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no running worker can take this camera"))
    assert call("PUT", "/api/cameras/dock", {"source": "rtsp://10.0.0.30/1"})[0] == 500
    assert call("GET", "/api/cameras")[1]["cameras"] == {}  # its old source is gone and the new one never started
    del router.add_camera
    call("PUT", "/api/cameras/dock", DOCK)
    assert call("DELETE", "/api/cameras/dock") == (200, {})
    assert call("GET", "/api/cameras")[1]["cameras"] == {} and call("DELETE", "/api/cameras/dock")[0] == 404
    assert b"<title>tamserve</title>" in call("GET", "/")[1]


@pytest.mark.parametrize("path, body, headers", [
    ("/api/cameras/a%20b", DOCK, {}),                                         # a name that cannot be an address
    ("/api/cameras/dock", {"track": ["person"]}, {}),                         # no source
    ("/api/cameras/dock", {**DOCK, "track": [""]}, {}),
    ("/api/cameras/dock", {**DOCK, "track": ["x"] * 17}, {}),
    ("/api/cameras/dock", {**DOCK, "look_every": 0}, {}),
    ("/api/cameras/dock", [DOCK], {}),
    ("/api/cameras/dock", b"{not JSON", {"Content-Type": "application/json"}),
    ("/api/cameras/dock", json.dumps(DOCK).encode(), {"Content-Type": "text/plain"}),  # as another site's form sends
])
def test_what_is_wrong_with_a_request_is_said(serving, path, body, headers):
    router = Told()
    status, said = serving(router)("PUT", path, body, headers)
    assert status == 400 and said["error"] and not router.told


def test_nothing_is_served_at_other_addresses(serving):
    call = serving(Told())
    for method, path in (("GET", "/api"), ("GET", "/api/cameras/none"), ("GET", "/api/cameras/none/live.mjpg"),
                         ("GET", "/api/cameras/a/b/c/d"), ("DELETE", "/api/cameras"), ("GET", "/../etc/passwd")):
        assert call(method, path)[0] == 404, path


def test_events_say_what_each_camera_sees(serving):
    router = Told()
    call = serving(router)
    call("PUT", "/api/cameras/dock", DOCK)
    call("PUT", "/api/cameras/yard", {"source": "rtsp://10.0.0.21/1", "track": ["dog"]})
    plain, full, yard = (call("GET", "/api/events" + q, stream=True) for q in ("", "?masks=1", "?camera=yard"))
    blob = torch.zeros(6, 9, dtype=torch.bool)
    blob[2:5, 3:7] = True
    masks = encode({1: blob, 4: ~blob})
    router.updates.put(Update("dock", 7, 12.5, masks, names={1: "person", 4: "forklift"}))
    kind, seen = _event(plain)
    assert kind == "frame" and seen == {"camera": "dock", "frame": 7, "time": 12.5, "objects": [
        {"id": 1, "name": "person", "box": [3, 2, 7, 5], "area": 12},
        {"id": 4, "name": "forklift", "box": [0, 0, 9, 6], "area": 42}]}
    with_masks = _event(full)[1]["objects"]
    assert [_coco_area(o["mask"]) for o in with_masks] == [12, 42] and with_masks[0]["mask"]["size"] == [6, 9]
    assert with_masks[0]["mask"]["counts"] == "d03300000:"  # as pycocotools writes this mask
    assert call("GET", "/api/cameras/dock")[1]["in_view"] == {"person": 1, "forklift": 1}
    router.updates.put(Update("dock", None, None, {}, error="the stream stopped sending frames", status="disconnected"))
    router.updates.put(Update("yard", 0, 3.0, {}, names={}))
    assert _event(plain) == ("status", {"camera": "dock", "status": "disconnected",
                                        "detail": "the stream stopped sending frames"})
    assert _event(yard) == ("frame", {"camera": "yard", "frame": 0, "time": 3.0, "objects": []})  # only its own camera
    for stream in (plain, full, yard):
        stream.close()


def test_a_listener_that_does_not_read_loses_the_oldest_events_only(serving):
    router = Told()
    call = serving(router)
    call("PUT", "/api/cameras/dock", DOCK)
    with call.app.listening(masks=False) as events:
        for k in range(server._BEHIND + 10):
            router.updates.put(Update("dock", k, 0.0, {}, names={}))
        router.updates.put(Update("dock", None, None, {}, status="ended"))
        _until(lambda: events.queue and events.queue[-1][0] == "status", "the last event")
        assert events.qsize() == server._BEHIND and events.queue[0][1]["frame"] == 11


def _part(live):
    """The next picture of an open stream of them: (the camera it is of, the JPEG)."""
    assert live.fp.readline() == b"--frame\r\n" and live.fp.readline() == b"Content-Type: image/jpeg\r\n"
    camera, size = live.fp.readline().split(b":")[1].strip().decode(), int(live.fp.readline().split(b":")[1])
    assert live.fp.readline() == b"\r\n"
    drawn = live.fp.read(size)
    assert live.fp.readline() == b"\r\n"
    return camera, drawn


def _jpeg(shade):
    drawn = io.BytesIO()
    Image.new("RGB", (32, 18), (shade, 0, 0)).save(drawn, "JPEG")
    return drawn.getvalue()


def test_a_camera_is_drawn_only_while_someone_watches(serving):
    router = Told()
    call = serving(router)
    call("PUT", "/api/cameras/dock", DOCK)
    assert not [t for t in router.told if t[0] == "pictures"]
    live = call("GET", "/api/cameras/dock/live.mjpg", stream=True)
    assert live.getheader("Content-Type").startswith("multipart/x-mixed-replace")
    _until(lambda: router.told[-1] == ("pictures", "dock", server._EVERY), "asking the worker for pictures")
    for k in range(2):
        router.updates.put(Update("dock", k, 1.0, {}, picture=_jpeg(100 * k)))
        assert _part(live) == ("dock", _jpeg(100 * k))
    assert call("GET", "/api/cameras/dock/picture.jpg") == (200, _jpeg(100))  # the newest one, to a second viewer
    live.close()
    router.updates.put(Update("dock", 2, 1.0, {}, picture=_jpeg(200)))  # sending it finds the viewer gone
    _until(lambda: router.told[-1] == ("pictures", "dock", None), "telling the worker to stop drawing")
    # An hour later: what was drawn for the last viewer is not shown to the next one as the camera now.
    later = call("GET", "/api/cameras/dock/live.mjpg", stream=True)
    _until(lambda: router.told[-1] == ("pictures", "dock", server._EVERY), "asking for pictures again")
    router.updates.put(Update("dock", 9, 2.0, {}, picture=_jpeg(50)))
    assert _part(later) == ("dock", _jpeg(50))
    later.close()


def test_one_answer_carries_every_cameras_pictures(serving):
    # What the page reads: a browser keeps six connections to a server, and a stream a camera would use them up.
    router = Told()
    call = serving(router)
    call("PUT", "/api/cameras/dock", DOCK)
    live = call("GET", "/api/live.mjpg", stream=True)
    _until(lambda: ("pictures", "dock", server._EVERY) in router.told, "asking for pictures of the camera there")
    call("PUT", "/api/cameras/yard", {"source": "rtsp://10.0.0.21/1"})  # added while it is watched: drawn too
    _until(lambda: router.told[-1] == ("pictures", "yard", server._EVERY), "asking for pictures of the new camera")
    for camera, shade in (("yard", 10), ("dock", 20), ("yard", 30)):
        router.updates.put(Update(camera, 0, 1.0, {}, picture=_jpeg(shade)))
        assert _part(live) == (camera, _jpeg(shade))
    router.updates.put(Update("gone", 0, 1.0, {}, picture=_jpeg(40)))  # a camera removed meanwhile: not sent
    router.updates.put(Update("dock", 1, 1.0, {}, picture=_jpeg(60)))
    assert _part(live) == ("dock", _jpeg(60))
    live.close()
    router.updates.put(Update("dock", 2, 1.0, {}, picture=_jpeg(70)))
    _until(lambda: sorted(router.told[-2:]) == [("pictures", "dock", None), ("pictures", "yard", None)], "stopping")


def test_streams_beyond_the_limit_are_turned_away(serving, monkeypatch):
    monkeypatch.setattr(server, "_STREAMS", 2)
    call = serving(Told())
    held = [call("GET", "/api/events", stream=True) for _ in range(2)]
    assert [h.status for h in held] == [200, 200]
    assert call("GET", "/api/events")[0] == 503 and call("GET", "/api/cameras")[0] == 200  # plain requests still go
    held[0].close()


def test_only_those_who_know_the_token_are_served(serving, caplog):
    caplog.set_level("INFO", logger="tamserve")
    call = serving(Told(), token=TOKEN.encode())
    assert call("GET", "/api/cameras")[0] == 401 and call("GET", "/")[0] == 401
    assert call("GET", "/api/cameras", headers={"Authorization": "Bearer wrong " + TOKEN})[0] == 401
    assert call("GET", "/api/cameras", headers={"Authorization": "Bearer " + TOKEN})[0] == 200
    opened = call("GET", "/?token=" + TOKEN.replace(" ", "%20"), stream=True)  # the page, opened once with the token
    cookie = opened.getheader("Set-Cookie")
    assert opened.status == 303 and opened.getheader("Location") == "/" and "HttpOnly" in cookie and "Strict" in cookie
    mine = {"Cookie": cookie.split(";")[0]}
    assert call("GET", "/api/cameras", headers=mine)[0] == 200
    assert call("PUT", "/api/cameras/dock", DOCK, {**mine, "Origin": "http://evil.example"})[0] == 403
    assert "tamserve_" in cookie  # named for this server's port: a browser shares cookies between a machine's ports
    assert "303" in caplog.text and "long enough" not in caplog.text  # the token is in no line of the log
    with pytest.raises(ValueError, match="needs a token"):
        server.server(Told(), "0.0.0.0", 0)


def test_without_a_token_only_this_machine_is_answered(serving):
    router = Told()
    call = serving(router)
    # A page on another site, in a browser on this machine: by its own name for us, or by ours.
    assert call("PUT", "/api/cameras/dock", DOCK, {"Host": "rebound.example:8000"})[0] == 403
    assert call("PUT", "/api/cameras/dock", DOCK, {"Origin": "http://evil.example"})[0] == 403
    assert not router.told
    assert call("GET", "/api/cameras", headers={"Host": "localhost:8000"})[0] == 200
    assert call("GET", "/api/cameras", headers={"Host": "[::1]:8000"})[0] == 200


def test_cameras_are_kept_between_runs(serving, tmp_path):
    saved = tmp_path / "cameras.json"
    call = serving(Told(), saved=saved)
    call("PUT", "/api/cameras/dock", DOCK)
    call("PUT", "/api/cameras/yard", {"source": "rtsp://10.0.0.21/1"})
    call("DELETE", "/api/cameras/yard")
    assert stat.S_IMODE(os.stat(saved).st_mode) == 0o600  # addresses can hold passwords
    kept = json.loads(saved.read_text())
    saved.write_text(json.dumps({"bad name": DOCK, **kept, "yard": {"source": "rtsp://10.0.0.21/1"}}))
    again = Told()
    assert sorted(serving(again, saved=saved)("GET", "/api/cameras")[1]["cameras"]) == ["dock", "yard"]
    assert [t[:3] for t in again.told] == [("add_camera", "dock", DOCK["source"]),
                                           ("add_camera", "yard", "rtsp://10.0.0.21/1")]
    assert "bad name" in json.loads(saved.read_text())  # reading the file does not write it: nothing is lost by a start


def test_a_video_is_tracked_by_name_from_the_web_api(serving, tmp_path):
    # The whole way: a file read by a worker's OpenCV, found by a stand-in for SAM 3, followed, and read back over HTTP.
    pytest.importorskip("cv2")
    from test_remote import _mp4
    path, _, frames = _mp4(tmp_path, "discs", 96, 128, 30, [RED, YELLOW], seed=0)
    with Router(workers=["cpu"], names={"finder": ColourFinder}) as router:
        call = serving(router)
        events = call("GET", "/api/events?masks=1", stream=True)
        assert call("PUT", "/api/cameras/discs", {"source": path, "track": ["red", "yellow"]})[0] == 200
        status, drawn = call("GET", "/api/cameras/discs/picture.jpg")
        assert status == 200 and Image.open(io.BytesIO(drawn)).size == (128, 96)
        seen = []
        while len(seen) < len(frames):
            kind, event = _event(events)
            seen += [event] if kind == "frame" else []
        events.close()
        assert call("GET", "/api/events?camera=other", stream=True).status == 200  # a listener of another camera
        assert [e["frame"] for e in seen] == list(range(len(frames)))
        for e in seen:
            assert sorted(o["name"] for o in e["objects"]) == ["red", "yellow"]
            assert all(_coco_area(o["mask"]) == o["area"] > 0 for o in e["objects"])
        about = call("GET", "/api/cameras/discs")[1]
        assert about["in_view"] == {"red": 1, "yellow": 1} and about["source"] == path


def test_the_command_has_its_three_parts(capsys):
    from tamserve import cli
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    said = capsys.readouterr().out
    assert all(part in said for part in ("serve", "track", "worker"))
    with pytest.raises(SystemExit, match="needs --token-file"):  # it does not answer a network without a token
        cli.main(["serve", "--listen", "0.0.0.0:8000"])
