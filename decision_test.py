# decision_test.py  —  python3 decision_test.py
# بيختبر قرار الـ AI على رحلات فيها مشاكل عشوائية (زي زرار «مشكلة عشوائية»):
# لازم يرجّع الدرون في العطل الخطير بس، ويكمّل في السليم والمشاكل البسيطة.
import numpy as np

rng = np.random.default_rng(21)
TICKS, W, DT = 120, 20, 0.5          # 120 قراءة = 60 ثانية
N_EACH = 200                          # رحلات لكل نوع
COMBOS = [(t, k) for t in (0.90, 0.95, 0.99) for k in (2, 3, 4, 6)]
CURRENT = (0.99, 4)                   # الإعداد الحالي في server.py
SCEN = [dict(name="نظيف (زي محاكي الـ C)", noise=1, tnoise=0.0, glitch_p=0.0),
        dict(name="ضوضاء ×3 + قراءات شاذة", noise=3, tnoise=1.0, glitch_p=0.02),
        dict(name="ضوضاء ×6 + قراءات شاذة متكررة", noise=6, tnoise=2.0, glitch_p=0.04)]
TYPES = ["healthy", "minor", "minor_esc", "severe"]
KIND_NAMES = ["هبوط RPM", "سخونة", "اهتزاز"]

def fault_params(kind, severe):       # نفس معاملات set_fault في كود الـ C
    fr, ft, fv = 1.0, 45.0, 0.0
    if kind == 0:
        fr = rng.uniform(.30, .70) if severe else rng.uniform(.86, .96)
    elif kind == 1:
        ft = 45 + (rng.uniform(25, 50) if severe else rng.uniform(8, 20))
        if severe: fr = rng.uniform(.85, 1.0)
    else:
        fv = rng.uniform(250, 600) if severe else rng.uniform(50, 130)
    return fr, ft, fv

def flight(typ, sc):
    rpm, temp = np.full(4, 5200.0), np.full(4, 40.0)
    P = np.tile([1.0, 45.0, 0.0], (4, 1))
    f, m, kind = int(rng.integers(25, 40)), int(rng.integers(0, 4)), int(rng.integers(0, 3))
    e = f + int(rng.integers(16, 29)) if typ == "minor_esc" else None
    R = np.zeros((TICKS, 8), np.float32)
    for k in range(TICKS):
        if typ != "healthy" and k == f: P[m] = fault_params(kind, typ == "severe")
        if e is not None and k == e: P[m] = fault_params(kind, True)
        for i in range(4):
            noise = rng.uniform(-30, 30) * sc["noise"]
            if P[i, 2] > 0: noise += P[i, 2] * 1.7 * rng.uniform(-1, 1)
            rpm[i] += (5200 * P[i, 0] - rpm[i]) * .3 + noise
            temp[i] += (P[i, 1] - temp[i]) * .04
        obs_r = rpm.copy()
        obs_t = temp + rng.normal(0, sc["tnoise"], 4) if sc["tnoise"] else temp.copy()
        if rng.random() < sc["glitch_p"]:
            obs_r[rng.integers(0, 4)] += rng.choice([-1, 1]) * rng.uniform(600, 2000)
        R[k] = np.concatenate([obs_r / 6000.0, obs_t / 100.0])
    return R, (f if typ == "severe" else e), m, kind

def windows_of(flights):
    return np.stack([x[0][k - W + 1:k + 1].T for x in flights for k in range(W - 1, TICKS)])

def trigger(lab, conf, thr, K):
    streak = 0
    for j in range(len(lab)):
        if lab[j] >= 5 and conf[j] > thr:
            streak += 1
            if streak >= K: return j + W - 1, int(lab[j]) - 4
        else:
            streak = 0
    return None, None

def evaluate(data, preds, thr, K):
    nw = TICKS - W + 1
    r, correct, total, kinds = {}, 0, 0, {0: [], 1: [], 2: []}
    for t in TYPES:
        lab, conf = preds[t]; hit = early = right = 0; delays = []
        for i, (R, onset, m, kind) in enumerate(data[t]):
            k, mo = trigger(lab[i * nw:(i + 1) * nw], conf[i * nw:(i + 1) * nw], thr, K)
            total += 1
            if t in ("healthy", "minor"):
                hit += k is not None; correct += k is None
            elif k is not None and k < onset:
                early += 1
            elif k is not None:
                hit += 1; correct += 1; right += (mo == m + 1); delays.append((k - onset) * DT)
            if t == "severe": kinds[kind].append(None if (k is None or k < onset) else (k - onset) * DT)
        n = len(data[t])
        r[t] = dict(hit=100 * hit / n, early=100 * early / n, right=100 * right / n,
                    med=float(np.median(delays)) if delays else float("nan"),
                    p95=float(np.percentile(delays, 95)) if delays else float("nan"))
    r["decision"] = 100 * correct / total
    r["kinds"] = kinds
    return r

def report(predict_fn):
    allres = {}
    for sc in SCEN:
        data = {t: [flight(t, sc) for _ in range(N_EACH)] for t in TYPES}
        preds = {t: predict_fn(windows_of(data[t])) for t in TYPES}
        print(f"\n=== {sc['name']} ===")
        print(f"{'thr':>5} {'K':>2} | {'ok%':>5} {'min%':>5} | {'esc_ok':>6} {'esc_ear':>7} | {'sev_ok':>6} {'med_s':>5} {'p95_s':>5} {'motor':>5} | {'decision':>8}")
        for thr, K in COMBOS:
            r = evaluate(data, preds, thr, K)
            allres.setdefault((thr, K), {})[sc["name"]] = r
            s, e, h, mn = r["severe"], r["minor_esc"], r["healthy"], r["minor"]
            mark = "  <- الحالي" if (thr, K) == CURRENT else ""
            print(f"{thr:5.2f} {K:2d} | {h['hit']:5.1f} {mn['hit']:5.1f} | {e['hit']:6.1f} {e['early']:7.1f} | "
                  f"{s['hit']:6.1f} {s['med']:5.1f} {s['p95']:5.1f} {s['right']:5.1f} | {r['decision']:8.1f}{mark}")
    print("\nok% = سليمة رجعت بدون داعي | min% = بسيطة ثابتة رجّعت بدون داعي | esc_ok = اتفاقمت ورجع بعد التفاقم | esc_ear = رجع قبل التفاقم")
    print("sev_ok = عطل خطير والدرون رجع | med_s / p95_s = زمن القرار بالثواني (وسيط / أسوأ 5%) | motor = الموتور الصح | decision = القرار صح")
    best = None
    for combo, per in allres.items():
        if all(v["healthy"]["hit"] <= 1.0 and v["minor"]["hit"] <= 3.0 for v in per.values()):
            score = min(v["decision"] for v in per.values())
            if best is None or score > best[0]: best = (score, combo)
    if best:
        c = best[1]
        print(f"\nالإعداد المقترح: عتبة {c[0]} و K={c[1]} (أسوأ نسبة قرار صح بين السيناريوهات = {best[0]:.1f}%)")
        print("زمن القرار لكل نوع عطل خطير (سيناريو نظيف): نسبة الاكتشاف | الوسيط بالثواني")
        for kd in range(3):
            ds = allres[c][SCEN[0]["name"]]["kinds"][kd]
            got = [d for d in ds if d is not None]
            print(f"  {KIND_NAMES[kd]:10s}: {100 * len(got) / len(ds):5.1f}% | {np.median(got) if got else float('nan'):5.1f} ث")
    else:
        print("\nمفيش إعداد حقق: سليم أقل من 1% رجوع بدون داعي ومشكلة بسيطة أقل من 3%.")

if __name__ == "__main__":
    import torch
    from train import FaultCNN, prep
    ck = torch.load("model.pt", weights_only=True)
    model = FaultCNN(); model.load_state_dict(ck["state"]); model.eval()
    def predict(Xw):
        x = (prep(torch.tensor(Xw)) - ck["mean"]) / ck["std"]
        with torch.no_grad(): p = torch.softmax(model(x), dim=1)
        return p.argmax(1).numpy(), p.max(1).values.numpy()
    report(predict)
