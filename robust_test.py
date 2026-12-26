# robust_test.py  —  python3 robust_test.py
# بيختبر موديل الـ CNN (model.pt) على سيناريوهات أصعب من اللي اتدرّب عليه
import numpy as np

rng = np.random.default_rng(7)
W = 20
t = np.arange(W)
N = 1000   # نوافذ لكل سيناريو

def window(label, rpm_noise=30, temp_noise=.3, thr_range=(4800, 5600), temp_range=(38, 52),
           kind=None, sev=(.30, .80), step=False, glitch=False, bias=False):
    base = rng.uniform(*thr_range)
    thr = base + rng.uniform(-150, 150) * np.sin(t * rng.uniform(.1, .4) + rng.uniform(0, 6))
    if step:   # قفزة مفاجئة في قوة الدفع (طبيعية، مش عطل)
        k = rng.integers(5, 15)
        thr = thr + np.where(t >= k, rng.choice([-1, 1]) * rng.uniform(300, 900), 0)
    rpm = np.tile(thr, (4, 1)) + rng.normal(0, rpm_noise, (4, W))
    temp = (rng.uniform(*temp_range) + rng.uniform(-2, 2, (4, 1))
            + t * rng.uniform(0, .05) + rng.normal(0, temp_noise, (4, W)))
    if glitch:  # قراءة RPM واحدة شاذة (خطأ حساس، مش عطل)
        rpm[rng.integers(0, 4), rng.integers(0, W)] += rng.choice([-1, 1]) * rng.uniform(800, 1500)
    if bias:    # حساس حرارة عليه إزاحة ثابتة (مش عطل)
        temp[rng.integers(0, 4)] += rng.uniform(6, 10)
    if label > 0:
        m = label - 1
        s = rng.integers(0, W - 5)
        ramp = np.clip((t - s) / rng.integers(1, 8), 0, 1)
        k_ = kind or rng.choice(["drop", "heat", "vibe"])
        if k_ == "drop":
            rpm[m] *= 1 - rng.uniform(*sev) * ramp
        elif k_ == "heat":
            temp[m] += ramp * rng.uniform(25, 50)
            rpm[m] *= 1 - rng.uniform(0, .15) * ramp
        elif k_ == "vibe":
            rpm[m] += rng.normal(0, 1, W) * rng.uniform(250, 600) * (t >= s)
        elif k_ == "dropout":   # نوع جديد: الـ RPM بيقع تقريباً لصفر 3 قراءات ويرجع
            k = rng.integers(3, W - 4)
            rpm[m, k:k + 3] *= rng.uniform(0, .2)
    return np.vstack([rpm / 6000.0, temp / 100.0]).astype(np.float32)

# (الاسم، سليم؟، إعدادات)
SCENARIOS = [
    ("سليم: عادي (مرجع)",              True,  {}),
    ("سليم: ضوضاء ×3",                 True,  dict(rpm_noise=90, temp_noise=1.0)),
    ("سليم: ضوضاء ×6",                 True,  dict(rpm_noise=180, temp_noise=2.0)),
    ("سليم: جو حار + دفع عالي",        True,  dict(thr_range=(3800, 6000), temp_range=(55, 70))),
    ("سليم: قفزة مفاجئة في الدفع",     True,  dict(step=True)),
    ("سليم: قراءة RPM شاذة",           True,  dict(glitch=True)),
    ("سليم: انحراف حساس حرارة",        True,  dict(bias=True)),
    ("عطل: عادي (مرجع)",               False, {}),
    ("عطل: ضوضاء ×3",                  False, dict(rpm_noise=90, temp_noise=1.0)),
    ("عطل: ضوضاء ×6",                  False, dict(rpm_noise=180, temp_noise=2.0)),
    ("عطل: بداية خطير (نقص 30-40%)", False, dict(kind="drop", sev=(.3, .4))),
    ("عطل: نوع جديد (انقطاع متقطع)",   False, dict(kind="dropout")),
]

def build(healthy, cfg):
    labels = np.zeros(N, dtype=np.int64) if healthy else rng.integers(1, 5, N)
    X = np.stack([window(int(l), **cfg) for l in labels])
    return X, labels

if __name__ == "__main__":
    import torch
    from train import FaultCNN, prep
    ck = torch.load("model.pt", weights_only=True)
    model = FaultCNN(); model.load_state_dict(ck["state"]); model.eval()

    def run(X):
        x = (prep(torch.tensor(X)) - ck["mean"]) / ck["std"]
        with torch.no_grad():
            p = torch.softmax(model(x), dim=1)
        return p.argmax(1).numpy(), p.max(1).values.numpy()

    print("القرار هنا بنفس شرط السيرفر: فئة عطل + ثقة أعلى من 90%\n")
    print(f"{'السيناريو':34s}{'النتيجة':>12s}")
    worst_far, worst_miss = 0.0, 0.0
    for name, healthy, cfg in SCENARIOS:
        X, y = build(healthy, cfg)
        pred, conf = run(X)
        alarm = (pred >= 5) & (conf > 0.9)
        if healthy:
            far = alarm.mean() * 100
            worst_far = max(worst_far, far)
            print(f"{name:34s}{'إنذار كاذب ' + format(far, '.1f') + '%':>12s}")
        else:
            det = alarm.mean() * 100
            right = (alarm & (pred == y + 4)).mean() * 100
            worst_miss = max(worst_miss, 100 - det)
            print(f"{name:34s}{'اكتشاف ' + format(det, '.1f') + '%':>12s}   (الموتور الصح {right:.1f}%)")
    print(f"\nأسوأ إنذار كاذب: {worst_far:.1f}%   |   أسوأ نسبة أعطال فاتت: {worst_miss:.1f}%")
