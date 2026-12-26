# flight_test.py  —  python3 flight_test.py
# بيحاكي رحلات كاملة (30 ثانية) ويقيس: الإنذارات الكاذبة لكل رحلة + زمن اكتشاف العطل
import numpy as np

rng = np.random.default_rng(11)
TICKS, W, DT = 60, 20, 0.5          # 60 قراءة = 30 ثانية، نافذة 20 قراءة
N_EACH = 300                        # رحلات سليمة + رحلات معطلة لكل سيناريو
THRS = [0.90, 0.97, 0.99]           # عتبات الثقة
KS = [1, 2, 4, 8]                   # عدد القرارات المتتالية المطلوبة
CURRENT = (0.90, 2)                 # الإعداد الحالي في server.py

SCENARIOS = [
    dict(name="نظيف (زي محاكي الـ C)",              noise=1, tnoise=0.0, glitch_p=0.00),
    dict(name="ضوضاء ×3 + قراءات شاذة نادرة",      noise=3, tnoise=1.0, glitch_p=0.02),
    dict(name="ضوضاء ×6 + قراءات شاذة متكررة",     noise=6, tnoise=2.0, glitch_p=0.04),
]

def flight(fault, sc):
    rpm, temp = np.full(4, 5200.0), np.full(4, 40.0)
    f = int(rng.integers(25, 40)) if fault else -1       # لحظة العطل
    m = int(rng.integers(0, 4))                           # الموتور العاطل
    tr, tt = 5200 * rng.uniform(.30, .70), 45 + rng.uniform(15, 40)
    R = np.zeros((TICKS, 8), dtype=np.float32)
    for k in range(TICKS):
        for i in range(4):
            bad = fault and k >= f and i == m
            tgt_r, tgt_t = (tr, tt) if bad else (5200.0, 45.0)
            rpm[i] += (tgt_r - rpm[i]) * .3 + rng.uniform(-30, 30) * sc["noise"]
            temp[i] += (tgt_t - temp[i]) * .04
        obs_r = rpm.copy()
        obs_t = temp + rng.normal(0, sc["tnoise"], 4) if sc["tnoise"] else temp.copy()
        if rng.random() < sc["glitch_p"]:                 # قراءة RPM شاذة
            obs_r[rng.integers(0, 4)] += rng.choice([-1, 1]) * rng.uniform(600, 2000)
        R[k] = np.concatenate([obs_r / 6000.0, obs_t / 100.0])
    return R, f, m

def windows_of(flights):
    return np.stack([R[k - W + 1:k + 1].T for R, _, _ in flights for k in range(W - 1, TICKS)])

def trigger(lab, conf, thr, K):
    streak = 0
    for j in range(len(lab)):
        if lab[j] >= 5 and conf[j] > thr:
            streak += 1
            if streak >= K:
                return j + W - 1, int(lab[j])
        else:
            streak = 0
    return None, None

def evaluate(flights, lab, conf, thr, K):
    nw = TICKS - W + 1
    fa = n_h = early = n_f = det = right = 0
    delays = []
    for i, (R, f, m) in enumerate(flights):
        k, l = trigger(lab[i * nw:(i + 1) * nw], conf[i * nw:(i + 1) * nw], thr, K)
        if f < 0:
            n_h += 1; fa += k is not None
        else:
            n_f += 1
            if k is None: continue
            if k < f: early += 1
            else:
                det += 1; right += (l == m + 5); delays.append((k - f) * DT)
    med = float(np.median(delays)) if delays else float("nan")
    p95 = float(np.percentile(delays, 95)) if delays else float("nan")
    return dict(far=100 * fa / n_h, early=100 * early / n_f, det=100 * det / n_f,
                right=100 * right / n_f, med=med, p95=p95)

def report(predict_fn):
    allres = {}
    for sc in SCENARIOS:
        flights = [flight(False, sc) for _ in range(N_EACH)] + [flight(True, sc) for _ in range(N_EACH)]
        lab, conf = predict_fn(windows_of(flights))
        print(f"\n=== {sc['name']} ===")
        print(f"{'thr':>5} {'K':>2} | {'FA%':>5} {'early%':>6} {'det%':>5} {'motor%':>6} {'med_s':>5} {'p95_s':>5}")
        for thr in THRS:
            for K in KS:
                r = evaluate(flights, lab, conf, thr, K)
                allres.setdefault((thr, K), {})[sc["name"]] = r
                mark = "  <- الحالي" if (thr, K) == CURRENT else ""
                print(f"{thr:5.2f} {K:2d} | {r['far']:5.1f} {r['early']:6.1f} {r['det']:5.1f} "
                      f"{r['right']:6.1f} {r['med']:5.1f} {r['p95']:5.1f}{mark}")
    print("\nFA% = رحلات سليمة حصل فيها إنذار كاذب | early% = إنذار قبل العطل في رحلة معطلة")
    print("det% = عطل اتكشف بعد حدوثه | motor% = واتكشف على الموتور الصح | med_s/p95_s = زمن الاكتشاف بالثواني")
    best = None
    for combo, per in allres.items():
        if all(v["far"] <= 1.0 and v["early"] <= 1.0 and v["det"] >= 90 for v in per.values()):
            score = max(v["p95"] for v in per.values())
            if best is None or score < best[0]:
                best = (score, combo)
    if best:
        print(f"\nالإعداد المقترح: عتبة ثقة {best[1][0]} و K={best[1][1]} (أسوأ زمن اكتشاف p95 = {best[0]:.1f} ثانية)")
    else:
        print("\nمفيش إعداد حقق: إنذارات كاذبة أقل من 1% واكتشاف أكتر من 90% في كل السيناريوهات.")

if __name__ == "__main__":
    import torch
    from train import FaultCNN, prep
    ck = torch.load("model.pt", weights_only=True)
    model = FaultCNN(); model.load_state_dict(ck["state"]); model.eval()

    def predict(Xw):
        x = (prep(torch.tensor(Xw)) - ck["mean"]) / ck["std"]
        with torch.no_grad():
            p = torch.softmax(model(x), dim=1)
        return p.argmax(1).numpy(), p.max(1).values.numpy()

    report(predict)
