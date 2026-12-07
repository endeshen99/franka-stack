"""cam_stream --overlay: the reference loader, the /align and /diff views and the shift estimate (no cameras)."""
import importlib.util
import os

import cv2
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("cam_stream", os.path.join(os.path.dirname(__file__), "..", "scripts", "cam_stream.py"))
cam_stream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cam_stream)


def scene(w=1280, h=720, shift=(0, 0)):
    """A table edge, a dark base and a small square, drawn `shift` pixels (x, y) from their reference place."""
    img = np.full((h, w, 3), (90, 110, 130), np.uint8)
    dx, dy = shift
    cv2.rectangle(img, (0, 420 + dy), (w, h), (60, 70, 80), -1)
    cv2.rectangle(img, (200 + dx, 300 + dy), (420 + dx, 560 + dy), (30, 30, 30), -1)
    cv2.rectangle(img, (800 + dx, 480 + dy), (860 + dx, 540 + dy), (0, 120, 255), -1)
    cv2.circle(img, (1000 + dx, 200 + dy), 40, (200, 200, 200), -1)
    return img


def test_reference_from_image_and_video(tmp_path):
    png = tmp_path / "ref.png"
    cv2.imwrite(str(png), scene())
    img, name = cam_stream.load_reference(str(png), 0, "zed")
    assert img.shape == (720, 1280, 3) and name == "ref.png"
    ep = tmp_path / "ep_x"
    ep.mkdir()
    vw = cv2.VideoWriter(str(ep / "shoulder.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    assert vw.isOpened()
    for i in range(3):
        vw.write(scene(shift=(10 * i, 0)))
    vw.release()
    img0, name0 = cam_stream.load_reference(str(ep), 0, "zed")
    img2, name2 = cam_stream.load_reference(str(ep), 2, "zed")
    assert img0.shape == (720, 1280, 3) and name0 == "ep_x frame 0" and name2 == "ep_x frame 2"
    assert np.abs(img0.astype(int) - img2.astype(int)).mean() > 0.5     # a different frame was read
    with pytest.raises(SystemExit):
        cam_stream.load_reference(str(tmp_path / "missing.png"), 0, "zed")


def test_align_views_recover_a_shift():
    feed = cam_stream.Feed("zed")
    feed.set_overlay(scene(), "ref", 0.4)
    for shift in [(0, 0), (12, -7), (-25, 15)]:
        feed.push(np.zeros((360, 1280, 3), np.uint8), {"left": scene(shift=shift)})
        assert set(feed.parts) >= {"left", "align", "diff"}
        assert feed.native["align"] == (1280, 720)
        dx, dy, resp = feed.shift
        assert abs(dx - shift[0]) < 1.5 and abs(dy - shift[1]) < 1.5, (shift, feed.shift)
        assert resp > 0.2
    # a live image larger than the reference is matched at the reference's size; the shift is in reference pixels
    small = cam_stream.Feed("zed")
    small.set_overlay(cv2.resize(scene(), (640, 360)), "ref640", 0.4)
    small.push(np.zeros((360, 1280, 3), np.uint8), {"left": scene(shift=(20, 0))})
    assert small.native["align"] == (640, 360)
    assert abs(small.shift[0] - 10) < 1.5
    # the live image can arrive at another size than the reference
    feed.push(np.zeros((360, 1280, 3), np.uint8), {"left": cv2.resize(scene(shift=(20, 0)), (640, 360))})
    assert feed.native["align"] == (640, 360)
    assert abs(feed.shift[0] - 10) < 1.5                                 # 20 px at 1280 wide = 10 px at 640


def test_views_when_aligned_and_when_shifted():
    feed = cam_stream.Feed("zed")
    feed.set_overlay(scene(), "ref", 0.4)
    views = feed.align_views(scene())
    assert set(views) == {"align", "anaglyph", "diff"}
    assert views["diff"][60:, :].mean() < 1.0                            # below the text line: identical images
    ana = views["anaglyph"][60:, :].astype(int)
    assert np.abs(ana[..., 2] - ana[..., 0]).mean() < 1.0                # red == cyan channel: plain grey
    def count(img, bgr):
        return np.all(img[60:, :] == bgr, axis=-1).sum()
    al = views["align"]
    assert count(al, (255, 255, 255)) > 1000                              # the edges coincide: white
    assert count(al, (0, 255, 0)) + count(al, (255, 0, 255)) < 0.2 * count(al, (255, 255, 255))
    al2 = feed.align_views(scene(shift=(15, 9)))["align"]          # both axes, so no edge stays put
    assert count(al2, (0, 255, 0)) > 1000 and count(al2, (255, 0, 255)) > 1000     # split into green and magenta
    assert count(al2, (255, 255, 255)) < count(al, (255, 255, 255)) * 0.5
