import cv2, numpy as np, threading, time
import pyrealsense2 as rs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
latest = {"jpg": None}
def grabber():
    p = rs.pipeline(); cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    prof = p.start(cfg); align = rs.align(rs.stream.color)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    while True:
        f = align.process(p.wait_for_frames())
        c = np.asanyarray(f.get_color_frame().get_data())
        d = np.asanyarray(f.get_depth_frame().get_data())
        dv = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(d * scale, 0, 1.0), alpha=255.0), cv2.COLORMAP_JET)
        cz = float(f.get_depth_frame().get_distance(320, 240))
        cv2.drawMarker(c, (320,240), (0,255,0), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(c, f"{cz:.3f} m", (330, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        ok, jpg = cv2.imencode(".jpg", np.hstack([c, dv]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok: latest["jpg"] = jpg.tobytes()
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/":
            self.send_response(200); self.send_header("Content-Type","text/html"); self.end_headers()
            self.wfile.write(b"<html><body style='margin:0;background:#111'><h3 style='color:#eee;font-family:sans-serif'>D405 wrist &mdash; color | depth (0-100 cm)</h3><img src='/stream' style='width:100%'></body></html>")
        elif self.path == "/stream":
            self.send_response(200); self.send_header("Content-Type","multipart/x-mixed-replace; boundary=frame"); self.end_headers()
            while True:
                j = latest["jpg"]
                if j: self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+j+b"\r\n")
                time.sleep(0.03)
        else: self.send_response(404); self.end_headers()
threading.Thread(target=grabber, daemon=True).start(); time.sleep(2)
print("serving on :8081"); ThreadingHTTPServer(("0.0.0.0", 8081), H).serve_forever()
