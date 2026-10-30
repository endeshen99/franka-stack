import cv2, numpy as np, threading, time
import pyzed.sl as sl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

latest = {"jpg": None}

def grabber():
    cam = sl.Camera()
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD720
    init.camera_fps = 30
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    if cam.open(init) != sl.ERROR_CODE.SUCCESS:
        print("camera open failed"); return
    left, depth = sl.Mat(), sl.Mat()
    rt = sl.RuntimeParameters()
    while True:
        if cam.grab(rt) == sl.ERROR_CODE.SUCCESS:
            cam.retrieve_image(left, sl.VIEW.LEFT)
            cam.retrieve_image(depth, sl.VIEW.DEPTH)
            l = cv2.cvtColor(left.get_data(), cv2.COLOR_BGRA2BGR)
            d = cv2.cvtColor(depth.get_data(), cv2.COLOR_BGRA2BGR)
            combo = cv2.resize(np.hstack([l, d]), (1280, 360))
            ok, jpg = cv2.imencode(".jpg", combo, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok: latest["jpg"] = jpg.tobytes()
        else:
            time.sleep(0.01)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/":
            self.send_response(200); self.send_header("Content-Type","text/html"); self.end_headers()
            self.wfile.write(b"<html><body style='margin:0;background:#111'><h3 style='color:#eee;font-family:sans-serif'>ZED 2i &mdash; left | depth</h3><img src='/stream' style='width:100%'></body></html>")
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type","multipart/x-mixed-replace; boundary=frame"); self.end_headers()
            while True:
                j = latest["jpg"]
                if j:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+j+b"\r\n")
                time.sleep(0.03)
        else:
            self.send_response(404); self.end_headers()

threading.Thread(target=grabber, daemon=True).start()
time.sleep(3)
print("serving on :8080")
ThreadingHTTPServer(("0.0.0.0", 8080), H).serve_forever()
