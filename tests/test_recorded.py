import json

import pytest

from tamserve import Router, recorded
from test_engine import RED, YELLOW
from test_server import _coco_area
from test_tracker import ColourFinder

cv2 = pytest.importorskip("cv2")


def test_videos_are_tracked_into_a_file_each(tmp_path):
    from test_remote import _mp4
    one, _, frames = _mp4(tmp_path, "discs", 96, 128, 12, [RED, YELLOW], seed=0)
    (tmp_path / "other").mkdir()
    same_name, _, fewer = _mp4(tmp_path / "other", "discs", 80, 112, 7, [RED], seed=1)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    said, out = [], tmp_path / "tracks"
    with Router(workers=["cpu"], names={"finder": ColourFinder}) as router:
        # Two at a time, so the third starts when one ends.
        failed = recorded.track(router, [one, str(broken), same_name], ["red", "yellow"], out, look_every=4,
                                draw=True, at_once=2, say=said.append)
    assert failed == 1 and len(said) == 4 and sum("not tracked" in line for line in said) == 1
    assert said[-1].startswith(f"3 videos, {len(frames) + len(fewer)} frames in ")
    assert sorted(p.name for p in out.iterdir()) == ["discs.json", "discs.tracked.mp4", "discs_.json",
                                                     "discs_.tracked.mp4"]  # nothing half written is left
    for name, (h, w), n, colours in (("discs", (96, 128), len(frames), ["red", "yellow"]),
                                     ("discs_", (80, 112), len(fewer), ["red"])):
        tracks = json.loads((out / f"{name}.json").read_text())
        assert [c["name"] for c in tracks["categories"]] == ["red", "yellow"]
        assert [(i["id"], i["frame_index"], i["width"], i["height"]) for i in tracks["images"]] == [
            (k + 1, k, w, h) for k in range(n)]
        by_frame = {}
        for a in tracks["annotations"]:
            by_frame.setdefault(a["image_id"], []).append(a)
            assert a["segmentation"]["size"] == [h, w] and _coco_area(a["segmentation"]) == a["area"] > 0
            assert a["bbox"][2] * a["bbox"][3] >= a["area"] and a["iscrowd"] == 0
        assert sorted(by_frame) == list(range(1, n + 1))  # something on every frame
        for found in by_frame.values():
            assert sorted(tracks["categories"][a["category_id"] - 1]["name"] for a in found) == colours
            assert sorted(a["track_id"] for a in found) == list(range(1, len(colours) + 1))  # each keeps its number
        assert len({a["id"] for a in tracks["annotations"]}) == len(tracks["annotations"])
        drawn = cv2.VideoCapture(str(out / f"{name}.tracked.mp4"))
        assert int(drawn.get(cv2.CAP_PROP_FRAME_COUNT)) == n  # every frame, in a video of the same size
        assert (int(drawn.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(drawn.get(cv2.CAP_PROP_FRAME_WIDTH))) == (h, w)
