import functools
import io
import queue
import threading
import time
from multiprocessing import Pipe
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tamserve import Engine, Router, build_video_predictor
from tamserve import worker as worker_module
from tamserve.worker import encode
from test_engine import RED, YELLOW, _alone, _assert_tracked_like, _disc_at, _run, _video
from test_tracker import TWO, ColourFinder, _colour_of, _frames

# Two GPUs when the machine has them; otherwise both workers run on the CPU.
DEVICES = ["cuda:0", "cuda:1"] if torch.cuda.device_count() > 1 else ["cpu", "cpu"]


class Frames:
    """A folder of numbered JPEGs played once, as a camera would send them."""

    def __init__(self, folder):
        self.paths = iter(sorted(Path(folder).glob("*.jpg"), key=lambda p: int(p.stem)))

    def read(self):
        path = next(self.paths, None)
        return None if path is None else np.asarray(Image.open(path).convert("RGB"))


def _collect(router, until, got=None):
    """Updates merged as {camera: {frame: {object: bool tensor}}}, until `until(got)`."""
    got = {} if got is None else got
    for u in router.results(timeout=300):
        assert u.error is None, u.error
        for obj, mask in u.masks.items():
            got.setdefault(u.camera, {}).setdefault(u.frame, {})[obj] = torch.from_numpy(mask.array())
        if until(got):
            return got
    raise AssertionError(f"updates stopped coming: {({c: sorted(f) for c, f in got.items()})}")


def _count(got):
    return sum(len(objects) for frames in got.values() for objects in frames.values())


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_masks_travel_as_runs(device):
    rng = np.random.default_rng(0)
    blob = torch.zeros(6, 9, dtype=torch.bool)
    blob[2:5, 3:7] = True
    masks = {"empty": torch.zeros(6, 9, dtype=torch.bool), "full": torch.ones(6, 9, dtype=torch.bool),
             "noise": torch.from_numpy(rng.random((6, 9)) > 0.5), "blob": blob}
    out = encode({k: m.to(device) for k, m in masks.items()})
    for k, m in masks.items():
        assert np.array_equal(out[k].array(), m.numpy()) and out[k].area == int(m.sum())
    assert out["empty"].box is None and out["full"].box == (0, 0, 9, 6) and out["blob"].box == (3, 2, 7, 5)
    if device == "cpu":  # as pycocotools writes these four masks
        assert [out[k].coco()["counts"] for k in masks] == [
            "f1", "0f1", "021O00000131MN0010O0041MO10O0O032", "d03300000:"]
        assert out["blob"].coco()["size"] == [6, 9]


def test_router_tracks_like_one_engine(tmp_path):
    # Three cameras over two workers: each must be tracked as one engine tracks it,
    # wherever it was placed, from the frame each prompt was made on.
    videos = {"a": _video(tmp_path / "a", 96, 128, 6, [RED, YELLOW], seed=0),
              "b": _video(tmp_path / "b", 80, 112, 5, [RED], seed=1),
              "c": _video(tmp_path / "c", 96, 128, 4, [YELLOW], seed=2)}
    want = dict(zip(videos, _run(Engine(build_video_predictor(DEVICES[0])), list(videos.values()), [0, 0, 0])))
    with Router(workers=DEVICES) as router:
        for name, (folder, seeds, _) in videos.items():
            router.add_camera(name, functools.partial(Frames, folder), skip=False)
            for obj, seed in seeds.items():
                router.start(name, obj, seed.numpy(), frame=0)
        assert set(router.home.values()) == {0, 1}  # spread over both workers
        with pytest.raises(KeyError):
            router.add_camera("a", functools.partial(Frames, videos["a"][0]))
        with pytest.raises(KeyError):
            router.start("nowhere", 1, videos["a"][1][1].numpy())
        got = _collect(router, lambda g: _count(g) == 6 * 2 + 5 + 4)
    for name, (_, seeds, frames) in videos.items():
        _assert_tracked_like(want[name], got[name], objects=len(seeds), frames=len(frames))


def test_a_prompt_on_a_frame_already_passed(tmp_path):
    # Yellow is pointed at on frame 2 after the worker has tracked frame 3 and beyond:
    # it must be followed from frame 2 on, as if it had started there.
    folder, seeds, frames = _video(tmp_path / "a", 96, 128, 6, [RED, YELLOW], seed=0)
    pred = build_video_predictor(DEVICES[0])
    with Router(workers=DEVICES[:1]) as router:
        router.add_camera("a", functools.partial(Frames, folder), skip=False)
        router.start("a", "red", seeds[1].numpy(), frame=0)
        got = _collect(router, lambda g: 3 in g.get("a", {}))
        router.start("a", "yellow", _disc_at(YELLOW, 2).numpy(), frame=2)
        got = _collect(router, lambda g: sum("yellow" in o for o in g["a"].values()) == 4, got)
        got = _collect(router, lambda g: all("red" in g["a"].get(f, {}) for f in range(6)), got)
    yellow = {f - 2: {1: got["a"][f]["yellow"]} for f in range(2, 6)}
    red = {f: {1: got["a"][f]["red"]} for f in range(6)}
    _assert_tracked_like(_alone(pred, frames[2:], _disc_at(YELLOW, 2)), yellow, objects=1, frames=4)
    _assert_tracked_like(_alone(pred, frames, seeds[1]), red, objects=1, frames=6)


class Flaky:
    """A camera whose stream drops after `drop_after` frames and comes back where it
    was, as a live stream does; or one that never opens."""

    def __init__(self, folder, drop_after=None, never=False, bad=False):
        self.paths = sorted(Path(folder).glob("*.jpg"), key=lambda p: int(p.stem))
        self.drop_after, self.never, self.bad, self.at, self.opened = drop_after, never, bad, 0, 0

    def __call__(self):
        self.opened += 1
        if self.never:
            raise ConnectionError("no route to the camera")
        return self

    def read(self):
        if self.bad:
            return np.zeros((8, 8, 3), np.float32)
        if self.at == self.drop_after and self.opened == 1:
            raise ConnectionError("the stream stopped sending frames")
        if self.at == len(self.paths):
            return None
        self.at += 1
        return np.asarray(Image.open(self.paths[self.at - 1]).convert("RGB"))


def _statuses(router, camera, until, timeout=120):
    seen, deadline = [], time.time() + timeout
    for u in router.results(timeout=timeout):
        if u.camera == camera and u.status:
            seen.append(u.status)
            if until in seen:
                return seen
        assert time.time() < deadline
    raise AssertionError(f"no {until!r} for {camera}: {seen}")


def test_a_dropped_camera_comes_back_and_keeps_its_objects(tmp_path):
    folder, seeds, frames = _video(tmp_path / "a", 96, 128, 6, [RED], seed=0)
    want = _alone(build_video_predictor("cpu"), frames, seeds[1])
    got = {}
    with Router(workers=["cpu"]) as router:
        router.add_camera("a", Flaky(folder, drop_after=3), skip=False)
        router.start("a", 1, seeds[1].numpy(), frame=0)
        seen = []
        for u in router.results(timeout=120):
            seen += [u.status] if u.status else []
            for obj, mask in u.masks.items():
                got.setdefault(u.frame, {})[obj] = torch.from_numpy(mask.array())
            if len(got) == 6:
                break
        assert seen[:2] == ["disconnected", "reconnected"]
        assert router.status()["cameras"]["a"]["state"] in ("tracking", "ended")  # its six frames may be over
    _assert_tracked_like(want, got, objects=1, frames=6)  # the object carried on through the gap


def test_a_camera_that_never_returns_ends_once_retry_for_runs_out(tmp_path):
    folder, _, _ = _video(tmp_path / "a", 48, 64, 2, [RED], seed=0)
    with Router(workers=["cpu"]) as router:
        t = time.time()
        router.add_camera("gone", Flaky(folder, never=True), retry_for=2.5)
        seen = _statuses(router, "gone", "ended")
        assert seen[0] == "disconnected" and "reconnecting" in seen and time.time() - t < 15
        assert router.status()["cameras"]["gone"]["state"] == "ended"


def test_bad_frames_and_bad_prompts_stay_with_their_camera(tmp_path):
    folder, seeds, frames = _video(tmp_path / "a", 96, 128, 5, [RED], seed=0)
    errors, got = [], {}
    with Router(workers=["cpu"]) as router:
        router.add_camera("broken", Flaky(folder, bad=True), retry_for=0)
        router.add_camera("good", functools.partial(Frames, folder), skip=False)
        router.start("good", "red", seeds[1].numpy(), frame=0)
        router.start("good", "wrong", np.zeros((3, 3), bool), frame=0)  # not the frame's size
        for u in router.results(timeout=120):
            if u.error:
                errors.append((u.camera, u.error))
            got.update({u.frame: {1: torch.from_numpy(m.array())} for o, m in u.masks.items() if o == "red"})
            if len(got) == 5 and any(c == "broken" for c, _ in errors):
                break
    assert any(c == "good" and "could not start 'wrong'" in e for c, e in errors)
    assert any(c == "broken" and "uint8" in e for c, e in errors)
    _assert_tracked_like(_alone(build_video_predictor("cpu"), frames, seeds[1]), got, objects=1, frames=5)


def test_a_lost_worker_hands_its_cameras_over_and_comes_back(tmp_path):
    folder, seeds, _ = _video(tmp_path / "a", 96, 128, 40, [RED], seed=0)
    with Router(workers=["cpu", "cpu"]) as router:
        router.add_camera("a", functools.partial(Frames, folder), skip=False)
        router.start("a", 1, seeds[1].numpy(), frame=0)
        lost = router.home["a"]
        for u in router.results(timeout=120):
            if u.masks:
                break
        router._workers[lost].process.kill()  # as if it crashed
        seen = _statuses(router, "a", "moved")
        assert router.home["a"] != lost
        for u in router.results(timeout=120):
            if u.camera == "a" and u.masks:
                break  # tracking carries on, on the other worker, from the last mask
        deadline = time.time() + 120
        while not router.status()["workers"][lost]["running"]:
            assert time.time() < deadline, "the lost worker was never brought back"
            time.sleep(1)
        s = router.status()
        assert s["cameras"]["a"]["worker"] == "cpu" and s["cameras"]["a"]["objects"] == [1]


def test_moving_a_full_size_mask_does_not_lock_the_router(tmp_path):
    # Moving an object sends its last mask, 900 KB at 720p: more than a pipe holds. The
    # router's own thread must not wait on that send while the worker waits on it.
    folder, seeds, _ = _video(tmp_path / "a", 720, 1280, 30, [(300, 400, 120, 2, 6, (220, 40, 40))], seed=0)
    with Router(workers=["cpu", "cpu"]) as router:
        router.add_camera("big", functools.partial(Frames, folder), skip=False)
        router.start("big", 1, seeds[1].numpy(), frame=0)
        lost = router.home["big"]
        for u in router.results(timeout=120):
            if u.masks:
                break
        router._workers[lost].process.kill()
        _statuses(router, "big", "moved")
        for u in router.results(timeout=120):
            if u.camera == "big" and u.masks:
                assert u.masks[1].shape == (720, 1280)
                break


def test_a_burst_of_cameras_is_spread_even_when_one_worker_was_busy():
    # One worker last reported a camera's worth of work, the other nothing yet: eight
    # cameras added before the next report must still be split between them.
    router = Router.__new__(Router)
    router._workers = [SimpleNamespace(alive=True, remote=False, busy=0.0, counted=0, cameras=set()),
                       SimpleNamespace(alive=True, remote=False, busy=0.15, counted=1, cameras=set())]
    for camera in range(8):
        router._workers[router._place("rtsp://camera")].cameras.add(camera)
    assert [len(w.cameras) for w in router._workers] == [4, 4]


def test_a_step_longer_than_the_silence_limit_does_not_end_the_session(monkeypatch):
    # While a step runs, the router's signs of life wait unread. A worker must not take
    # that for silence, and must still let go of a router that really stops sending them.
    monkeypatch.setattr(worker_module, "_SILENCE", 0.5)
    stepped, over = threading.Event(), threading.Event()
    engine = SimpleNamespace(tracks={}, drop=lambda *a: None, start_encoding=lambda frames: {},
                             step=lambda frames, seeds: time.sleep(1.6) or stepped.set() or {})
    ours, router = Pipe()
    worker = worker_module._Worker(engine, ours, keep=2)
    frames = iter([np.zeros((8, 8, 3), np.uint8), None])
    worker.add_camera("a", lambda: SimpleNamespace(read=lambda: next(frames)), True)
    threading.Thread(target=lambda: (worker.run(ours), over.set()), daemon=True).start()
    until = None
    while until is None or time.monotonic() < until:  # the step, then two of the worker's one-second checks
        router.send(("ping",))
        time.sleep(0.1)
        if until is None and stepped.is_set():
            until = time.monotonic() + 2.2
    assert not over.is_set()
    assert over.wait(10)  # no more signs of life: now it is silence


def test_a_worker_tells_its_engine_of_each_frame_as_it_arrives():
    # On a Mac that is when the frame's encoding starts (Engine.start_encoding), ahead of the step for it.
    seen = []
    engine = SimpleNamespace(tracks={}, drop=lambda *a: None,
                             start_encoding=lambda frames: seen.append(("arrived", int(frames["a"][0, 0, 0]))) or {},
                             step=lambda frames, seeds: seen.append(("step", int(frames["a"][0, 0, 0]))) or {})
    ours, router = Pipe()
    worker = worker_module._Worker(engine, ours, keep=2)
    frames = iter([np.full((8, 8, 3), k, np.uint8) for k in range(3)] + [None])
    worker.add_camera("a", lambda: SimpleNamespace(read=lambda: next(frames)), False)  # False: every frame is tracked
    threading.Thread(target=worker.run, args=(ours,), daemon=True).start()
    ended = False
    while not ended:
        assert router.poll(10), seen
        kind, *rest = router.recv()
        ended = kind == "updates" and any(u.ended for u in rest[0])
    router.send(("close",))
    assert [k for what, k in seen if what == "arrived"] == [0, 1, 2]
    assert all(seen.index(("arrived", k)) < seen.index(("step", k)) for k in range(3))


class Discs:
    """A camera that shows a red and a yellow disc moving, for `frames` frames."""

    def __init__(self, frames):
        self.frames = iter(_frames(96, 128, frames, TWO))

    def read(self):
        return next(self.frames, None)


def test_a_camera_is_tracked_by_what_is_named_on_it(tmp_path):
    # On one worker, a camera tracked by name beside one tracked from a prompt: they share its engine.
    folder, seeds, _ = _video(tmp_path / "b", 96, 128, 12, [RED], seed=1)
    frames, seen, left = _frames(96, 128, 12, TWO), {"named": [], "prompted": []}, {"named", "prompted"}
    with Router(workers=DEVICES[:1], names={"finder": ColourFinder}) as router:
        router.add_camera("named", functools.partial(Discs, 12), skip=False, track=["red", "yellow"], look_every=5)
        router.pictures("named", every=0, width=64)
        router.add_camera("prompted", functools.partial(Frames, folder), skip=False)
        router.start("prompted", "disc", seeds[1].numpy(), frame=0)
        for wrong in (lambda: router.start("named", 3, seeds[1].numpy()), lambda: router.stop("named", 1),
                      lambda: router.track("prompted", "red"), lambda: router.track("named", "red", look_every=0)):
            with pytest.raises(ValueError):
                wrong()  # a camera is tracked by name or from prompts, not both
        for u in router.results(timeout=300):
            assert u.error is None, u.error
            seen[u.camera].append(u)
            left -= {u.camera} if u.ended else set()
            if not left:
                break
        about = router.status()["cameras"]
        assert about["named"]["names"] == ["red", "yellow"] and about["prompted"]["names"] == []
    named = [u for u in seen["named"] if u.names is not None]
    assert [u.frame for u in named] == list(range(12))  # from its first frame on, none passed over
    pictures = [u for u in seen["named"] if u.picture]
    assert pictures and all(Image.open(io.BytesIO(u.picture)).size == (64, 48) and not u.masks for u in pictures)
    for u in named:
        assert u.names == {1: "red", 2: "yellow"}
        red, yellow = (torch.from_numpy(u.masks[k].array()) for k in (1, 2))
        assert _colour_of(frames[u.frame], red)[0] > 150 and _colour_of(frames[u.frame], yellow)[1] > 150
    prompted = [u for u in seen["prompted"] if u.masks]
    assert len(prompted) == 12 and all(u.names is None and list(u.masks) == ["disc"] for u in prompted)


def test_a_router_not_made_for_names_says_so():
    router = Router.__new__(Router)
    router._names, router._workers = False, [SimpleNamespace(remote=False)]
    with pytest.raises(ValueError, match="names=True"):
        router._names_given("red", 3)
    assert router._names_given([], 3) == []


def test_names_can_change_while_a_camera_runs():
    # A worker driven by hand, so each frame arrives after the command before it has been taken in.
    engine = Engine(build_video_predictor("cpu"))
    ours, router = Pipe()
    worker = worker_module._Worker(engine, ours, 2, worker_module.tracker_for(engine, {"finder": ColourFinder}))
    feeds = {"a": queue.Queue(), "empty": queue.Queue()}
    worker.add_camera("a", lambda: SimpleNamespace(read=feeds["a"].get), False, None, ["red"], 1, 5)
    worker.add_camera("empty", lambda: SimpleNamespace(read=feeds["empty"].get), False, None, ["red"], 1, 1)
    threading.Thread(target=worker.run, args=(ours,), daemon=True).start()
    frames = iter(_frames(96, 128, 8, TWO))

    def told(*command, until):
        router.send(command)
        deadline = time.time() + 30
        while not until():
            assert time.time() < deadline, command
            time.sleep(0.01)

    def answer(camera="a", frame=None, error=False):
        feeds[camera].put(next(frames) if frame is None else frame)
        while True:
            assert router.poll(60)
            kind, *rest = router.recv()
            for u in rest[0] if kind == "updates" else []:
                if u.camera == camera and (u.error is not None) == error:
                    return u

    assert answer().names == {5: "red"}  # numbered from where the router said
    told("track", "a", ["red", "yellow"], 1, 6, until=lambda: worker.tracker.prompts["a"] == ["red", "yellow"])
    assert answer().names == {5: "red", 6: "yellow"}
    told("track", "a", ["yellow"], 1, 7, until=lambda: worker.tracker.prompts["a"] == ["yellow"])
    assert answer().names == {6: "yellow"}  # red is forgotten at the next look
    for command, why in ((("start", "a", "x", np.ones((96, 128), bool), None), "tracked by name"),
                         (("stop", "a", 6), "tracked by name"), (("track", "a", ["red"], 0, 7), "look_every")):
        router.send(command)
        assert why in answer(frame=np.zeros((96, 128, 3), np.uint8), error=True).error
    nothing = answer("empty", frame=_frames(96, 128, 1, [])[0])
    assert nothing.masks == {} and nothing.names == {} and nothing.frame == 0  # nothing named is in view
    told("track", "a", [], 1, 7, until=lambda: "a" not in worker.tracker.prompts)
    assert not any(c == "a" for c, _ in engine.tracks)  # no names: nothing is followed there any more
    bare = worker_module._Worker(engine, ours, 2)
    bare.cameras["a"] = None
    with pytest.raises(ValueError, match="--names"):
        bare.track("a", ["red"], 3, 1)
    router.send(("close",))


def test_a_lost_worker_hands_over_a_camera_tracked_by_name():
    with Router(workers=["cpu", "cpu"], names={"finder": ColourFinder}) as router:
        router.add_camera("a", functools.partial(Discs, 40), skip=False, track=["red", "yellow"], pictures=(0, 64))
        lost = router.home["a"]
        for u in router.results(timeout=120):
            if u.masks:
                break
        assert u.names == {1: "red", 2: "yellow"}
        router._workers[lost].process.kill()  # as if it crashed
        _statuses(router, "a", "moved")
        assert router.home["a"] != lost
        drawn = False
        for u in router.results(timeout=120):
            drawn = drawn or bool(u.picture)  # its pictures were asked of the new worker too
            if u.camera == "a" and u.names and min(u.names) > 2 and drawn:
                break  # found again on the other worker, under numbers not used before
        assert sorted(u.names.values()) == ["red", "yellow"]


def test_a_cameras_pictures_show_what_is_tracked_on_it():
    engine = Engine(build_video_predictor("cpu"))
    ours, router = Pipe()
    worker = worker_module._Worker(engine, ours, 2, worker_module.tracker_for(engine, {"finder": ColourFinder}))
    feed = queue.Queue()
    worker.add_camera("a", lambda: SimpleNamespace(read=feed.get), False, None, ["red"], 1, 1)
    worker.pictures("a", 0, 64)  # of every frame, 64 pixels wide: half the frame's size
    with pytest.raises(ValueError):
        worker.pictures("a", 1, 4)
    threading.Thread(target=worker.run, args=(ours,), daemon=True).start()
    frames = _frames(96, 128, 4, TWO)

    def answers(frame, pictures):
        """The updates for one more frame: its masks, and its picture if one is due."""
        feed.put(frame)
        got = []
        while sum(u.names is not None for u in got) < 1 or sum(u.picture is not None for u in got) < pictures:
            assert router.poll(60), got
            kind, *rest = router.recv()
            got += rest[0] if kind == "updates" else []
        return got

    for k, frame in enumerate(frames[:3]):  # read with skip=False: a picture of every frame, none passed over
        drawn = [u for u in answers(frame, 1) if u.picture]
        assert len(drawn) == 1 and drawn[0].frame == k and not drawn[0].masks
        seen = np.asarray(Image.open(io.BytesIO(drawn[0].picture)).convert("RGB")).astype(int)
        assert seen.shape == (48, 64, 3)
        y, x = (30 + k) // 2, (24 + 3 * k) // 2  # the red disc's middle, tinted with the colour of object 1
        assert seen[y, x, 2] > 90 and np.abs(seen[40, 5] - frame[80, 10]).max() < 30  # the rest is the frame
    router.send(("pictures", "a", None, None))
    deadline = time.time() + 30
    while "a" in worker.asked:
        assert time.time() < deadline
        time.sleep(0.01)
    late = answers(frames[3], 0)
    while router.poll(0.5):  # the worker's own signs of life keep coming; pictures must not
        kind, *rest = router.recv()
        late += rest[0] if kind == "updates" else []
        if kind == "load":
            break
    assert not [u for u in late if u.picture]
    router.send(("close",))


def test_no_camera_waits_behind_the_others_for_its_pictures():
    # Six cameras hand a picture over in every round, faster than they are drawn. Each keeps one place in the
    # line, taken by its newest frame, so the last camera of a round is drawn as often as the first.
    ours, router = Pipe()
    worker = worker_module._Worker(SimpleNamespace(tracks={}, drop=lambda *a: None), ours, keep=2)
    worker.cameras = {c: object() for c in "abcdef"}
    frame = np.zeros((8, 8, 3), np.uint8)
    for n in range(3):
        for c in worker.cameras:
            worker._hand_over(c, ((n, 0.0), frame, 1, {}, None), wait=False)
    assert list(worker.to_draw) == list("abcdef")
    worker.cameras["c"] = object()  # removed and added again meanwhile: what was left of the old one is not sent
    threading.Thread(target=worker._draw, daemon=True).start()
    drawn = []
    while len(drawn) < 5:
        assert router.poll(10), drawn
        drawn += [(u.camera, u.frame, Image.open(io.BytesIO(u.picture)).size) for u in router.recv()[1]]
    assert drawn == [(c, 2, (8, 8)) for c in "abdef"]
    # A camera asked for every frame waits for its last picture to be drawn, and its end comes after them.
    for n in range(3):
        worker._hand_over("a", ((n, 0.0), frame, 1, {}, None), wait=True)
    worker._hand_over("a", worker_module.Update("a", None, None, {}, ended=True), wait=True)
    told = []
    while len(told) < 4:
        assert router.poll(10), told
        told += [(u.frame, u.ended) for u in router.recv()[1]]
    assert told == [(0, False), (1, False), (2, False), (None, True)]
    worker.over.set()
