import os
import json
import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_record(rel_path: str):
    path = os.path.join(BASE_DIR, rel_path)
    with open(path, "r", encoding="utf-8") as f:
        rec = json.load(f)

    # key 对齐：你的 json 就是这三个
    tr = rec.get("epoch_train_loss", [])
    te = rec.get("epoch_test_loss", [])
    acc = rec.get("epoch_test_score", [])

    return np.array(tr, dtype=float), np.array(te, dtype=float), np.array(acc, dtype=float)


def smooth(x, window=11):
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return x
    if n < 3:
        return x

    # window 必须是奇数，且不能超过 n
    window = min(window, n if n % 2 == 1 else n - 1)
    window = max(window, 3)
    if window % 2 == 0:
        window -= 1

    pad = window // 2
    xpad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(xpad, kernel, mode="valid")


# -------- main --------
no_tr, no_te, no_acc = load_record("runs/no_attack.json")
at_tr, at_te, at_acc = load_record("runs/attack.json")

# 用最长的那条决定 epoch 轴（一般都一样长）
T = max(len(no_tr), len(no_te), len(no_acc), len(at_tr), len(at_te), len(at_acc))
epochs = np.arange(1, T + 1)

plt.figure()
if len(no_tr): plt.plot(epochs[:len(no_tr)], smooth(no_tr), label="no-attack train_loss")
if len(at_tr): plt.plot(epochs[:len(at_tr)], smooth(at_tr), label="attack train_loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "compare_train_loss.png"), dpi=200)

plt.figure()
if len(no_te): plt.plot(epochs[:len(no_te)], smooth(no_te), label="no-attack test_loss")
if len(at_te): plt.plot(epochs[:len(at_te)], smooth(at_te), label="attack test_loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "compare_test_loss.png"), dpi=200)

plt.figure()
if len(no_acc): plt.plot(epochs[:len(no_acc)], smooth(no_acc), label="no-attack test_acc")
if len(at_acc): plt.plot(epochs[:len(at_acc)], smooth(at_acc), label="attack test_acc")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "compare_test_acc.png"), dpi=200)

print("saved: compare_train_loss.png / compare_test_loss.png / compare_test_acc.png")
plt.show()
