"""`tamserve serve` under load, and when things go wrong.

Starts the server, adds the cameras given with --camera a step at a time, and for each
step prints the frames tracked a second, counted from /api/events, and how far behind
the cameras the answers are, as /api/cameras reports it. Then it watches every camera's
pictures, kills the worker process, and stops and starts the server, timing how long
each takes to be tracking again; --soak keeps it running after that and prints its
memory every two minutes.

The cameras are streams this machine can open. To play video files as RTSP cameras,
run an RTSP server such as MediaMTX and one of these for each file:
    ffmpeg -re -stream_loop -1 -i office.mp4 -an -c:v libx264 -tune zerolatency -f rtsp rtsp://127.0.0.1:8554/office

    python bench/server.py --camera office=rtsp://127.0.0.1:8554/office=person,laptop \\
        --camera yard=rtsp://127.0.0.1:8554/yard=chicken --steps 1,2 -- --compile

What follows `--` goes to `tamserve serve`.
"""
import argparse
import http.client
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time


def api(port, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request(method, path, json.dumps(body) if body is not None else None,
                 {"Content-Type": "application/json"} if body is not None else {})
    answer = conn.getresponse()
    data = answer.read()
    conn.close()
    return answer.status, json.loads(data) if answer.getheader("Content-Type") == "application/json" else data


class Listener(threading.Thread):
    """Reads /api/events for as long as the server lasts, and again after it restarts."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.port, self.frames, self.last, self.backwards, self.statuses = port, {}, {}, 0, []
        self.start()

    def run(self):
        while True:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
                conn.request("GET", "/api/events")
                stream, kind = conn.getresponse(), None
                while line := stream.fp.readline().decode():
                    if line.startswith("event: "):
                        kind = line[7:].strip()
                    elif line.startswith("data: "):
                        self.take(kind, json.loads(line[6:]))
            except (OSError, ValueError):
                pass
            time.sleep(0.5)

    def take(self, kind, event):
        camera = event["camera"]
        if kind == "frame":
            self.frames[camera] = self.frames.get(camera, 0) + 1
            self.backwards += event["frame"] <= self.last.get(camera, -1)
            self.last[camera] = event["frame"]
        else:
            self.statuses.append((time.time(), camera, event["status"]))
            if event["status"] in ("moved", "reconnected", "ended"):
                self.last.pop(camera, None)  # its frames are counted from 0 again

    def heard(self, status, since, timeout):
        """Seconds from `since` until a camera said `status`, or None if none did in time."""
        while time.time() < since + timeout:
            for at, _, said in list(self.statuses):
                if said == status and at >= since - 0.05:
                    return round(max(0.0, at - since), 1)
            time.sleep(0.1)
        return None


class Viewer(threading.Thread):
    """Reads every camera's pictures in one answer, as the page does, and counts them by camera."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.port, self.pictures = port, {}
        self.start()

    def run(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        conn.request("GET", "/api/live.mjpg")
        stream = conn.getresponse()
        while stream.fp.readline():  # --frame
            stream.fp.readline()
            camera = stream.fp.readline().split(b":")[1].strip().decode()
            size = int(stream.fp.readline().split(b":")[1])
            stream.fp.read(2 + size + 2)
            self.pictures[camera] = self.pictures.get(camera, 0) + 1


def gpu():
    out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.split("\n")[0].split(",")
    return int(out[0]), int(out[1])


def memory_mb(pid):
    """Memory held by a process and its children."""
    pids = [str(pid)] + subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return round(sum(int(open(f"/proc/{p}/statm").read().split()[1]) for p in pids if os.path.exists(f"/proc/{p}"))
                 * os.sysconf("SC_PAGE_SIZE") / 2**20)


def say(stage, **what):
    print(json.dumps({"stage": stage, **what}), flush=True)


def measure(port, listener, seconds, viewer=None):
    before, pictures, t0 = dict(listener.frames), dict(viewer.pictures) if viewer else {}, time.time()
    delays, busy, memory = {}, [], 0
    while time.time() - t0 < seconds:
        time.sleep(1)
        for name, camera in api(port, "GET", "/api/cameras")[1]["cameras"].items():
            if camera.get("delay_ms") is not None:
                delays.setdefault(name, []).append(camera["delay_ms"])
        busy.append(gpu()[0])
        memory = max(memory, gpu()[1])
    took = time.time() - t0
    each = {c: round((n - before.get(c, 0)) / took, 1) for c, n in listener.frames.items() if c in delays}
    out = {"frames_per_s": round(sum(each.values()), 1), "frames_per_s_each": each,
           "delay_ms": {c: round(statistics.median(d)) for c, d in delays.items()},
           "gpu_busy_percent": round(statistics.median(busy)), "gpu_memory_mb": memory}
    if viewer:
        out["pictures_per_s"] = {c: round((n - pictures.get(c, 0)) / took, 1) for c, n in viewer.pictures.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", action="append", required=True, metavar="NAME=ADDRESS=WHAT,TO,FIND")
    ap.add_argument("--steps", type=lambda v: [int(x) for x in v.split(",")],
                    help="cameras at each step; all at once if left out")
    ap.add_argument("--seconds", type=float, default=40, help="how long each step is measured for")
    ap.add_argument("--soak", type=float, default=0, help="minutes to keep running at the end")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("serve", nargs="*", help="options for `tamserve serve`, after --")
    args = ap.parse_args()
    cameras = [c.split("=", 2) for c in args.camera]
    kept = os.path.join(tempfile.mkdtemp(), "cameras.json")

    def start():
        server = subprocess.Popen([sys.executable, "-m", "tamserve", "serve", "--listen", f"127.0.0.1:{args.port}",
                                   "--cameras", kept, *args.serve])
        t0 = time.time()
        while True:
            try:
                api(args.port, "GET", "/api/cameras")
                return server, round(time.time() - t0)
            except OSError:
                if server.poll() is not None:
                    sys.exit("the server stopped while starting")
                time.sleep(2)

    server, took = start()
    say("started", options=args.serve, seconds_to_ready=took, gpu_memory_mb=gpu()[1])
    listener, added = Listener(args.port), 0
    for step in args.steps or [len(cameras)]:
        for name, address, what in cameras[added:step]:
            asked = {"source": address, "track": what.split(",")}
            assert api(args.port, "PUT", f"/api/cameras/{name}", asked)[0] == 200
        added = max(added, step)
        time.sleep(20)
        say("cameras", cameras=added, **measure(args.port, listener, args.seconds))

    viewer = Viewer(args.port)
    time.sleep(5)
    say("watched", **measure(args.port, listener, args.seconds, viewer))

    t0 = time.time()  # the worker dies, as if it had crashed
    for pid in subprocess.run(["pgrep", "-P", str(server.pid)], capture_output=True, text=True).stdout.split():
        os.kill(int(pid), signal.SIGKILL)
    say("worker_killed", waiting_after_s=listener.heard("waiting", t0, 60),
        tracking_again_after_s=listener.heard("moved", t0, 2400))

    count, t0 = sum(listener.frames.values()), time.time()  # the server is stopped and started again
    server.send_signal(signal.SIGTERM)
    server.wait(120)
    stopped = round(time.time() - t0, 1)
    left = subprocess.run(["pgrep", "-f", "multiprocessing.spawn"], capture_output=True, text=True).stdout.split()
    server, took = start()
    t0 = time.time()
    while sum(listener.frames.values()) == count and time.time() - t0 < 600:
        time.sleep(0.2)
    first = round(time.time() - t0, 1)
    time.sleep(20)
    say("restarted", stopped_in_s=stopped, workers_left_behind=len(left), seconds_to_ready=took,
        first_frame_after_s=first, **measure(args.port, listener, args.seconds))

    for minute in range(2, int(args.soak) + 1, 2):
        m = measure(args.port, listener, 120)
        say("soak", minute=minute, frames_per_s=m["frames_per_s"], delay_ms=m["delay_ms"],
            gpu_memory_mb=m["gpu_memory_mb"], server_memory_mb=memory_mb(server.pid))
    say("done", frames_that_went_backwards=listener.backwards)
    server.send_signal(signal.SIGTERM)
    server.wait(120)


if __name__ == "__main__":
    main()
