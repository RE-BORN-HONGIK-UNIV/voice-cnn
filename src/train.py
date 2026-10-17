"""라벨 하나의 이진 모델을 시드 3개로 학습하고, 실제 검증 점수가 가장 좋은 모델을 outputs/<label>/에 저장한다.
채점·멈추기·기준선은 9번 티켓을 따른다. 시험지는 여기서 열지 않는다(test_model.py).
사용: python src/train.py prolongation
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch import nn

from model import SmallCNN

ROOT = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, BATCH, LR = 30, 32, 1e-3
SEEDS = [0, 1, 2]


def load(label):
    """설정 JSON, 조각 배열(float16), 조각 정답, 조각 목록을 읽는다."""
    cfg = json.loads((ROOT / "configs" / f"{label}.json").read_text(encoding="utf-8"))
    d = np.load(ROOT / "data" / f"{label}_v1.npz")
    win = pd.read_csv(ROOT / "data" / f"{label}_v1_windows.csv", encoding="utf-8-sig")
    return cfg, d["X"], d["y"].astype(np.float32), win


def predict(model, X, mean, std):
    """조각마다 '있음' 확률을 계산한다."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            x = (torch.from_numpy(X[i:i + 256]).float() - mean) / std
            out.append(torch.sigmoid(model(x.unsqueeze(1).to(DEVICE))).cpu().numpy())
    return np.concatenate(out)


def clip_scores(win, p):
    """조각 확률을 클립마다 최댓값으로 합친다. 클립 정보(y, label, origin, group 등)도 함께 남긴다."""
    g = win.assign(p=p).groupby("clip")
    return g.first().assign(p=g["p"].max())


def best_threshold(y, p):
    """F1이 가장 높아지는 기준선을 고른다."""
    prec, rec, th = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(th[np.argmax(f1[:-1])])


def train_one(seed, X, y, win, mean, std):
    """시드 하나로 학습하고, 최근 3에폭 실제 검증 PR-AUC 평균이 가장 높았던 에폭의 가중치를 돌려준다."""
    torch.manual_seed(seed)
    tr = (win["slot"] == "train").to_numpy()
    rv = ((win["slot"] == "val") & (win["source"] == "real")).to_numpy()
    Xtr, ytr = torch.from_numpy(X[tr]), torch.from_numpy(y[tr])
    model = SmallCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    pos_weight = ((ytr == 0).sum() / (ytr == 1).sum()).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    gen = torch.Generator().manual_seed(seed)

    hist, best = [], (-1.0, -1, None)
    for ep in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(Xtr), generator=gen).split(BATCH):
            if len(idx) < 2:  # 배치정규화는 조각 1개로는 학습할 수 없다
                continue
            x = ((Xtr[idx].float() - mean) / std).unsqueeze(1).to(DEVICE)
            loss = loss_fn(model(x), ytr[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
        c = clip_scores(win[rv], predict(model, X[rv], mean, std))
        hist.append(average_precision_score(c["y"], c["p"]))
        avg3 = float(np.mean(hist[-3:]))
        print(f"  seed {seed} epoch {ep + 1:2d}  loss {loss.item():.3f}  실제 검증 PR-AUC {hist[-1]:.3f}  최근3 평균 {avg3:.3f}")
        if ep >= 2 and avg3 > best[0]:
            best = (avg3, ep + 1, copy.deepcopy(model.state_dict()))
    return best


def main(label):
    """시드별 학습 → 가장 좋은 모델 고르기 → 기준선 정하기 → 모델·설정 JSON·학습 기록 저장."""
    cfg, X, y, win = load(label)
    tr = (win["slot"] == "train").to_numpy()
    xs = X[tr].astype(np.float32)
    mean, std = float(xs.mean()), float(xs.std())
    del xs
    print(f"장치 {DEVICE}, 공부용 조각 {tr.sum()}개, 평균 {mean:.2f}, 표준편차 {std:.2f}")

    runs = {s: train_one(s, X, y, win, mean, std) for s in SEEDS}
    scores = [r[0] for r in runs.values()]
    seed = max(runs, key=lambda s: runs[s][0])
    _, epoch, state = runs[seed]
    print(f"실제 검증 PR-AUC(최근3 평균): {np.mean(scores):.3f} ± {np.std(scores):.3f}, 고른 모델: seed {seed} epoch {epoch}")

    model = SmallCNN().to(DEVICE)
    model.load_state_dict(state)
    val = (win["slot"] == "val").to_numpy()
    c = clip_scores(win[val], predict(model, X[val], mean, std))
    real, syn = c[c["source"] == "real"], c[c["source"] == "synthetic"]
    threshold = best_threshold(real["y"], real["p"])
    result = {
        "seeds": {s: {"val_pr_auc_avg3": r[0], "epoch": r[1]} for s, r in runs.items()},
        "chosen": {"seed": seed, "epoch": epoch},
        "real_val_pr_auc": average_precision_score(real["y"], real["p"]),
        "real_val_roc_auc": roc_auc_score(real["y"], real["p"]),
        "syn_val_pr_auc": average_precision_score(syn["y"], syn["p"]),
        # 출처 지름길 점검: 유튜브 '아님' 클립 확률이 높으면 "유튜브 = 있음"을 배운 것(19번 티켓)
        "real_val_youtube_neg_median": float(real.loc[(real["origin"] == "youtube") & (real["y"] == 0), "p"].median()),
        "threshold": threshold,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    out = ROOT / "outputs" / label
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in state.items()}}, out / "model.pth")
    config = {**cfg, "size": "small", "mean": mean, "std": std, "threshold": threshold}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "train_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
