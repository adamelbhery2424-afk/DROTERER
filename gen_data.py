# gen_data.py (النسخة 3: 9 فئات)  —  python3 gen_data.py
# الفئات: 0 سليم | 1..4 مشكلة بسيطة في M1..M4 (مراقبة فقط) | 5..8 عطل خطير في M1..M4 (رجوع)
import numpy as np

rng = np.random.default_rng(42)
W = 20            # عدد القراءات في النافذة (20 × نص ثانية = 10 ثواني)
N = 15000         # عدد النوافذ
t = np.arange(W)
P = [.28] + [.09] * 8

def make_window(label):
    s = np.exp(rng.uniform(0, np.log(7)))                 # مستوى الضوضاء: من 1× إلى 7×
    base = rng.uniform(3800, 6000)
    thr = base + rng.uniform(-150, 150) * np.sin(t * rng.uniform(.1, .4) + rng.uniform(0, 6))
    if rng.random() < .15:                                # قفزة مفاجئة في الدفع
        k = rng.integers(5, 15)
        thr = thr + np.where(t >= k, rng.choice([-1, 1]) * rng.uniform(300, 900), 0)
    rpm = np.tile(thr, (4, 1)) + rng.normal(0, 30 * s, (4, W))
    temp = (rng.uniform(38, 70) + rng.uniform(-2, 2, (4, 1))
            + t * rng.uniform(0, .05) + rng.normal(0, .3 * s, (4, W)))

    # اضطرابات مش أعطال (الفئة 0): الموديل لازم يتجاهلها
    if rng.random() < .25:
        for _ in range(rng.integers(1, 3)):
            rpm[rng.integers(0, 4), rng.integers(0, W)] += rng.choice([-1, 1]) * rng.uniform(600, 2000)
    if rng.random() < .10:
        temp[rng.integers(0, 4)] += rng.uniform(5, 12)
    if rng.random() < .05:
        temp[rng.integers(0, 4), rng.integers(0, W)] += rng.choice([-1, 1]) * rng.uniform(10, 25)

    if label > 0:
        severe = label >= 5
        m = (label - 5) if severe else (label - 1)        # رقم الموتور (0..3)
        st = rng.integers(0, W - 5)
        ramp = np.clip((t - st) / rng.integers(1, 8), 0, 1)
        if severe:
            kind = rng.choice(["drop", "heat", "vibe", "dropout"])
            if kind == "drop":
                rpm[m] *= 1 - rng.uniform(.30, .80) * ramp
            elif kind == "heat":
                temp[m] += ramp * rng.uniform(25, 50)
                rpm[m] *= 1 - rng.uniform(0, .15) * ramp
            elif kind == "vibe":
                rpm[m] += rng.normal(0, 1, W) * rng.uniform(250, 600) * (t >= st)
            else:
                k = rng.integers(3, W - 4)
                rpm[m, k:k + 3] *= rng.uniform(0, .2)
        else:                                              # مشكلة بسيطة: نفس الأنواع بشدة أقل
            kind = rng.choice(["drop", "heat", "vibe"])
            if kind == "drop":
                rpm[m] *= 1 - rng.uniform(.04, .14) * ramp
            elif kind == "heat":
                temp[m] += ramp * rng.uniform(8, 20)
            else:
                rpm[m] += rng.normal(0, 1, W) * rng.uniform(50, 130) * (t >= st)

    return np.vstack([rpm / 6000.0, temp / 100.0]).astype(np.float32)

labels = rng.choice(9, size=N, p=P)
X = np.stack([make_window(l) for l in labels])
np.savez("data.npz", X=X, y=labels.astype(np.int64))

print("شكل البيانات:", X.shape)
for c in range(9):
    name = "سليم" if c == 0 else (f"مشكلة بسيطة M{c}" if c <= 4 else f"عطل خطير M{c-4}")
    print(f"  فئة {c} ({name}) : {int((labels == c).sum())}")
print("تم الحفظ في data.npz")
