# train.py  —  python3 train.py
# CNN صغير يقرا نافذة القراءات ويحدد: سليم / عطل في M1..M4
import numpy as np, torch, torch.nn as nn

def prep(X):
    """بيحوّل 8 قنوات خام إلى 10 قنوات: انحراف كل موتور عن متوسط المواتير + المتوسط نفسه."""
    rpm, temp = X[:, :4], X[:, 4:]
    return torch.cat([rpm - rpm.mean(1, keepdim=True),
                      temp - temp.mean(1, keepdim=True),
                      rpm.mean(1, keepdim=True),
                      temp.mean(1, keepdim=True)], dim=1)

class FaultCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(10, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 9))
    def forward(self, x):
        h = self.conv(x)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(h)

if __name__ == "__main__":
    torch.manual_seed(0)
    d = np.load("data.npz")
    X, y = prep(torch.tensor(d["X"])), torch.tensor(d["y"])

    idx = torch.randperm(len(X))
    cut = int(len(X) * 0.8)
    tr, te = idx[:cut], idx[cut:]

    # توحيد المقياس لكل قناة (من بيانات التدريب فقط)
    mean = X[tr].mean(dim=(0, 2), keepdim=True)
    std = X[tr].std(dim=(0, 2), keepdim=True) + 1e-6
    X = (X - mean) / std

    model = FaultCNN()
    EPOCHS = 40
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        total = 0.0
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(X[b]), y[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            acc = (model(X[te]).argmax(1) == y[te]).float().mean().item()
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:2d}  loss {total/len(tr):.3f}  دقة الاختبار {acc*100:.1f}%")

    with torch.no_grad():
        pred = model(X[te]).argmax(1)
    names = ["سليم"] + [f"بسيطة M{i}" for i in range(1, 5)] + [f"خطير M{i}" for i in range(1, 5)]
    print("\nالدقة لكل فئة:")
    for c in range(9):
        m = y[te] == c
        print(f"  {names[c]:8s}: {(pred[m] == c).float().mean().item()*100:.1f}%  ({int(m.sum())} نافذة)")

    sev_t, sev_p = y[te] >= 5, pred >= 5       # قرار الرجوع: عطل خطير أو لا
    print(f"\nقرار الرجوع (خطير أو لا): دقة {(sev_t == sev_p).float().mean().item()*100:.1f}% | "
          f"عطل خطير فات {(~sev_p[sev_t]).float().mean().item()*100:.1f}% | "
          f"رجوع بدون داعي {(sev_p[~sev_t]).float().mean().item()*100:.1f}%")
    torch.save({"state": model.state_dict(), "mean": mean, "std": std}, "model.pt")
    print("\nتم حفظ الموديل في model.pt")
