"""`tamserve track`: recorded videos in, a file of tracks out for each.

    tamserve track warehouse/*.mp4 --names person forklift --out tracks

Every video is a camera read to its end, several at once in the engine's one batch.
For each, `<name>.json` holds every object found on every frame in COCO's layout,
which pycocotools and labelling tools read: one image per frame, and one annotation
per object on it with its box, its mask and a `track_id` that stays with the object.
`--video` also writes `<name>.tracked.mp4`, the video with everything drawn in.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from collections import deque
from importlib.metadata import version
from pathlib import Path

import numpy as np

from tamserve.models import MODELS
from tamserve.router import Router

log = logging.getLogger("tamserve")


class _Tracks:
    """One video's file of tracks, written as its frames come: a long video does not pile up in memory."""

    def __init__(self, video: Path, out: Path, names: list, size, frames_per_s, draw: bool, cv2):
        self.video, self.out, self.names, self.cv2 = video, out, names, cv2
        self.width, self.height = size
        self.frames = self.objects = self.count = 0
        self.ids: set = set()
        self.started = time.perf_counter()
        self.part = out.with_name(out.name + ".part")
        self.file = self.part.open("w")
        about = {"description": f"tracked by tamserve {version('tamserve')}", "video": video.name, "names": names}
        self.file.write('{"info": %s,\n "annotations": [' % json.dumps(about))
        self.drawn = draw and cv2.VideoWriter(str(out.with_suffix(".tracked.mp4")), cv2.VideoWriter_fourcc(*"mp4v"),
                                              frames_per_s or 30, size)

    def frame(self, update):
        self.frames = max(self.frames, update.frame + 1)
        for obj, mask in update.masks.items():
            left, top, right, bottom = mask.box
            self.count += 1
            self.ids.add(obj)
            self.file.write(("\n  " if self.count == 1 else ",\n  ") + json.dumps({
                "id": self.count, "image_id": update.frame + 1, "category_id": self.names.index(update.names[obj]) + 1,
                "track_id": obj, "bbox": [left, top, right - left, bottom - top], "area": mask.area,
                "segmentation": mask.coco(), "iscrowd": 0}))

    def picture(self, update):
        if self.drawn:
            self.drawn.write(self.cv2.imdecode(np.frombuffer(update.picture, np.uint8), self.cv2.IMREAD_COLOR))

    def close(self, error) -> str:
        """Finishes the file, or leaves none if the video could not be read. Returns a line about it."""
        if self.drawn:
            self.drawn.release()
        if error or not self.frames:
            self.file.close()
            self.part.unlink()
            return f"{self.video}: not tracked: {error or 'no frame could be read'}"
        images = [{"id": k + 1, "frame_index": k, "file_name": f"{self.video.stem}/{k:06d}.jpg", "video_id": 1,
                   "width": self.width, "height": self.height} for k in range(self.frames)]
        rest = {"images": images, "categories": [{"id": k + 1, "name": n} for k, n in enumerate(self.names)],
                "videos": [{"id": 1, "file_name": self.video.name, "width": self.width, "height": self.height}]}
        self.file.write("\n ],\n " + json.dumps(rest)[1:] + "\n")
        self.file.close()
        self.part.replace(self.out)
        took = time.perf_counter() - self.started
        return (f"{self.video}: {self.frames} frames, {len(self.ids)} objects, {took:.0f} s "
                f"({self.frames / took:.1f} frames/s) -> {self.out}")


def track(router, videos: list, names: list, out: Path, *, look_every: int = 3, draw: bool = False,
          at_once: int = 8, say=print) -> int:
    """Track `names` through every video, `at_once` of them at a time, writing into `out`.
    Returns how many could not be tracked."""
    import cv2  # the workers read the files with it too

    out.mkdir(parents=True, exist_ok=True)
    waiting, open_, taken, failed, frames, started = deque(videos), {}, set(), 0, 0, time.perf_counter()

    def start():
        while waiting and len(open_) < at_once:
            video = Path(waiting.popleft())
            name = video.stem
            while name in taken:  # two videos of one name, from different folders
                name += "_"
            taken.add(name)
            capture = cv2.VideoCapture(str(video))
            size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames_per_s = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            open_[name] = _Tracks(video, out / f"{name}.json", names, size, frames_per_s, draw, cv2)
            router.add_camera(name, str(video.resolve()), skip=False, track=names, look_every=look_every,
                              pictures=(0, None) if draw else None)

    start()
    for u in router.results():
        tracks = open_.get(u.camera)
        if tracks is None:
            continue
        if u.picture is not None:
            tracks.picture(u)
        elif u.names is not None:
            tracks.frame(u)
        elif u.ended:
            failed += bool(u.error) or not tracks.frames
            frames += tracks.frames
            say(tracks.close(u.error))
            del open_[u.camera]
            router.remove_camera(u.camera)
            start()
            if not open_:
                break
        elif u.error:
            log.warning("%s: %s", tracks.video, u.error)
    took = time.perf_counter() - started
    say(f"{len(videos)} videos, {frames} frames in {took:.0f} s: {frames / took:.1f} frames/s")
    return failed


def arguments(sub):
    t = sub.add_parser("track", help="track what you name through recorded videos, into a file of tracks for each",
                       description=__doc__.partition("\n\n")[2], formatter_class=argparse.RawDescriptionHelpFormatter)
    t.set_defaults(run=run)
    t.add_argument("videos", nargs="+", help="video files")
    t.add_argument("--names", nargs="+", required=True, metavar="NAME", help='what to find, such as person "red mug"')
    t.add_argument("--out", default="tracks", help="the folder the files of tracks go in")
    t.add_argument("--video", action="store_true", help="also write each video with everything tracked drawn in")
    t.add_argument("--look-every", type=int, default=3,
                   help="frames between looks; fewer finds things sooner, at a higher cost")
    t.add_argument("--at-once", type=int, default=8, help="videos tracked at the same time on each GPU")
    t.add_argument("--model", default="edgetam", choices=sorted(MODELS), help="what follows objects between looks")
    t.add_argument("--compile", nargs="?", const="best", default=None,
                   help="compile for speed: on its own for the fastest setup, or a torch.compile mode")
    t.add_argument("--sam3", metavar="FILE", help="SAM 3's weights, if not from Hugging Face")


def run(args):
    logging.basicConfig(level=logging.ERROR, format="tamserve: %(message)s")
    if importlib.util.find_spec("cv2") is None:
        sys.exit("tamserve track: reading video files needs OpenCV: pip install opencv-python-headless")
    missing = [v for v in args.videos if not Path(v).is_file()]
    if missing or args.look_every < 1 or args.at_once < 1:
        sys.exit(f"tamserve track: no such file: {missing[0]}" if missing else
                 "tamserve track: --look-every and --at-once are at least 1")
    names = list(dict.fromkeys(args.names))
    options = {"compile": {"best": True}.get(args.compile, args.compile)} if args.compile else {}
    try:
        router = Router(args.model, names={"checkpoint": args.sam3} if args.sam3 else True, **options)
    except (RuntimeError, ValueError) as e:  # the worker's own output says more
        sys.exit(f"tamserve track: {e}")
    with router:
        at_once = args.at_once * len(router.status()["workers"])
        failed = track(router, args.videos, names, Path(args.out), look_every=args.look_every, draw=args.video,
                       at_once=at_once)
    sys.exit(1 if failed else 0)
