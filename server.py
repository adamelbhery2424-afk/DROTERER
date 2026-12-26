# server.py  —  python3 server.py   (لازم (drone-env) يكون شغال)   ثم افتح http://localhost:8000
import subprocess, threading, os, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "drone")
proc = None
lock = threading.Lock()

# إعدادات قرار الـ CNN (اتحددت من flight_test.py)
CONF_THR = 0.95   # أقل ثقة مقبولة لعطل خطير (اتحددت من decision_test.py)
STREAK_K = 3      # عدد القرارات المتتالية المطلوبة لعطل خطير (كل قرار = نص ثانية)
MINOR_THR = 0.90  # ثقة تنبيه المشكلة البسيطة
MINOR_K = 6       # عدد القرارات المتتالية لتنبيه المشكلة البسيطة

# ---------- تحميل الموديل (لو موجود) ----------
MODEL = None
try:
    import torch
    from train import FaultCNN, prep
    ck = torch.load(os.path.join(HERE, "model.pt"), weights_only=True)
    MODEL = FaultCNN(); MODEL.load_state_dict(ck["state"]); MODEL.eval()
    MEAN, STD = ck["mean"], ck["std"]
    print("تم تحميل موديل الـ CNN: كشف الأعطال بالذكاء الاصطناعي")
except Exception as e:
    print("مفيش موديل، هنستخدم القاعدة الثابتة:", e)

def predict(win):
    """win: 20 صف × 8 قيم (4 RPM/6000 ثم 4 حرارة/100). بترجع (الفئة، الثقة)."""
    x = torch.tensor(win, dtype=torch.float32).T.unsqueeze(0)   # (1, 8, 20)
    x = (prep(x) - MEAN) / STD
    with torch.no_grad():
        p = torch.softmax(MODEL(x), dim=1)[0]
    return int(p.argmax()), float(p.max())

def start_drone():
    global proc
    with lock:
        if proc and proc.poll() is None:
            proc.kill()
        args = [EXE, "--external"] if MODEL else [EXE]
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, bufsize=1)
        return proc

def send_cmd(cmd):
    if proc and proc.poll() is None:
        try:
            proc.stdin.write(cmd + "\n"); proc.stdin.flush()
        except OSError:
            pass

class Handler(BaseHTTPRequestHandler):
    def sse(self, text):
        self.wfile.write(f"data: {text}\n\n".encode()); self.wfile.flush()

    def do_GET(self):
        if self.path == "/stream":
            p = start_drone()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            win, streak, fired = [], 0, False
            minor_streak, reported = 0, set()
            try:
                for line in p.stdout:
                    line = line.strip()
                    try: d = json.loads(line)
                    except ValueError: d = None
                    extras = []
                    if MODEL and d and "rpm" in d:
                        win.append([r / 6000 for r in d["rpm"]] + [t / 100 for t in d["temp"]])
                        win = win[-20:]
                        if len(win) == 20:
                            label, conf = predict(win)
                            sev, minor = label >= 5, 1 <= label <= 4
                            kind = "severe" if sev else ("minor" if minor else "ok")
                            motor = label - 4 if sev else (label if minor else 0)
                            d["ai"] = {"label": label, "conf": round(conf, 2), "kind": kind, "motor": motor}
                            if d["mode"] == "FLY" and not fired:
                                streak = streak + 1 if (sev and conf > CONF_THR) else 0
                                if streak >= STREAK_K:
                                    fired = True
                                    send_cmd("rth")
                                    extras.append({"event": f"الـ CNN: عطل خطير في الموتور M{motor} (ثقة {conf*100:.0f}%): رجوع تلقائي", "level": "e"})
                            minor_streak = minor_streak + 1 if (minor and conf > MINOR_THR) else 0
                            if minor_streak >= MINOR_K and motor not in reported and not fired:
                                reported.add(motor)
                                extras.append({"event": f"الـ CNN: مشكلة بسيطة في الموتور M{motor} (ثقة {conf*100:.0f}%): مراقبة فقط، مش محتاجة رجوع", "level": "w"})
                        if "ai" in d:
                            d["ai"].update(streak=streak, k=STREAK_K, thr=CONF_THR, fired=fired,
                                            decision="rth" if fired else ("monitor" if d["ai"]["kind"] == "minor" else "continue"))
                        line = json.dumps(d, ensure_ascii=False)
                    self.sse(line)
                    for ex in extras:
                        self.sse(json.dumps(ex, ensure_ascii=False))
            except (BrokenPipeError, ConnectionResetError):
                p.kill()
        else:
            body = open(os.path.join(HERE, "index.html"), "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

    def do_POST(self):
        cmd = self.path.removeprefix("/cmd/")
        if cmd in ("motor", "batt", "rth", "gust", "pid", "random", "obs"):
            send_cmd(cmd)
        self.send_response(204); self.end_headers()

    def log_message(self, *a): pass

if __name__ == "__main__":
    print("شغال على http://localhost:8000")
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
