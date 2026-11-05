"""라벨 하나의 이진 모델을 시드 3개로 학습하고, 실제 검증 점수가 가장 좋은 모델을 outputs/<label>/에 저장한다.
시험지는 여기서 열지 않는다(test_model.py).
사용: python src/train.py prolongation [v1|v2] [all|real|s<배수>|s<배수>v1][_aug]
  real = 실제만, all = 실제+합성 v1, s4 = 실제+합성 v2를 실제 클립 수의 4배(s5.6처럼 소수도 됨), s4v1 = s4에 합성 v1까지, _aug = SpecAugment 켜기, _nofriend = 지인 녹음 빼기, _long = 이어 붙인 긴 답변 더하기
"""
import copy
import json
import random
import re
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
MAX_F, MAX_T = 8, 20  # SpecAugment: 멜 8줄, 20프레임(0.2초). 연장 구간(중앙값 0.6초)이 지워지지 않게 시간은 짧게


def load(label, ver="v1"):
    """설정 JSON, 조각 배열(float16), 조각 정답, 조각 목록을 읽는다."""
    cfg = json.loads((ROOT / "configs" / f"{label}.json").read_text(encoding="utf-8"))
    d = np.load(ROOT / "data" / f"{label}_{ver}.npz")
    win = pd.read_csv(ROOT / "data" / f"{label}_{ver}_windows.csv", encoding="utf-8-sig")
    return cfg, d["X"], d["y"].astype(np.float32), win


def run_dir(label, ver, mix):
    """결과 폴더. v1은 backend가 복사해 간 outputs/<label>을 그대로 둔다."""
    return ROOT / "outputs" / (label if ver == "v1" else f"{label}_{ver}_{mix}")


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


def spec_augment(x, gen):
    """조각마다 멜 줄 한 묶음과 시간 한 구간을 무작위로 가린다(0 = 정규화 후 평균값). 연장·아님에 똑같이 적용한다."""
    B, _, F, T = x.shape
    f = torch.randint(0, MAX_F + 1, (B, 1, 1, 1), generator=gen)
    t = torch.randint(0, MAX_T + 1, (B, 1, 1, 1), generator=gen)
    f0 = (torch.rand(B, 1, 1, 1, generator=gen) * (F - f + 1)).long()
    t0 = (torch.rand(B, 1, 1, 1, generator=gen) * (T - t + 1)).long()
    fi, ti = torch.arange(F).view(1, 1, F, 1), torch.arange(T).view(1, 1, 1, T)
    return x.masked_fill(((fi >= f0) & (fi < f0 + f)) | ((ti >= t0) & (ti < t0 + t)), 0.0)


def train_one(seed, X, y, win, mean, std, tr, aug=False):
    """시드 하나로 공부용(tr) 조각을 학습하고, 최근 3에폭 실제 검증 PR-AUC 평균이 가장 높았던 에폭의 가중치를 돌려준다."""
    torch.manual_seed(seed)
    rv = ((win["slot"] == "val") & (win["source"] == "real")).to_numpy()
    # 공부용을 처음에 한 번만 장치(GPU)로 올린다. 배치마다 CPU에서 옮기면 GPU가 대부분 논다
    Xtr, ytr = torch.from_numpy(X[tr]).to(DEVICE), torch.from_numpy(y[tr]).to(DEVICE)
    model = SmallCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    pos_weight = ((ytr == 0).sum() / (ytr == 1).sum()).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    gen = torch.Generator().manual_seed(seed)
    aug_gen = torch.Generator().manual_seed(seed + 100)  # 따로 두어 증강을 켜도 배치 순서는 같게

    hist, best = [], (-1.0, -1, None)
    for ep in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(Xtr), generator=gen).split(BATCH):
            if len(idx) < 2:  # 배치정규화는 조각 1개로는 학습할 수 없다
                continue
            x = ((Xtr[idx.to(DEVICE)].float() - mean) / std).unsqueeze(1)
            if aug:
                x = spec_augment(x.cpu(), aug_gen).to(DEVICE)
            loss = loss_fn(model(x), ytr[idx.to(DEVICE)])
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


def train_mask(win, mix):
    """mix에 맞는 공부용 조각. 합성 v2는 세트(목소리·문장) 단위로 고정 순서 앞에서부터 뽑아 1배 ⊂ 2배 ⊂ 4배가 되게 한다.
    끝이 _nofriend면 지인 녹음만 공부용에서 뺀다(합성 양은 지인을 넣었을 때와 같게 둬서 지인 효과만 비교)."""
    if mix.endswith("_nofriend"):
        return train_mask(win, mix.removesuffix("_nofriend")) & (win["origin"] != "friend").to_numpy()
    if mix.endswith("_long"):  # 합성 v2 문장 3개를 이어 붙인 긴 답변을 모두 더한다(실제 답변처럼 문장 경계가 조각 안에 들어가게)
        return train_mask(win, mix.removesuffix("_long")) | ((win["slot"] == "train") & (win["origin"] == "syn2long")).to_numpy()
    base = mix.removesuffix("_aug")
    tr, real = win["slot"] == "train", win["source"] == "real"
    syn2 = win["origin"] == "syn2"
    syn1 = (win["source"] == "synthetic") & ~win["origin"].isin(["syn2", "syn2long"])
    if base == "real":
        return (tr & real).to_numpy()
    if base == "all":
        return (tr & (real | syn1)).to_numpy()
    m = re.fullmatch(r"s(\d+(?:\.\d+)?)(v1)?", base)
    assert m, mix
    groups = sorted(win.loc[tr & syn2, "group"].unique())
    random.Random(0).shuffle(groups)
    per_set = win.loc[tr & syn2, "clip"].nunique() / len(groups)  # 연장은 3개(연장·보통·천천히), 에너지는 작아짐까지 4개
    n = round(float(m[1]) * win.loc[tr & real, "clip"].nunique() / per_set)
    if n > len(groups):  # 가진 세트보다 많이 달라면 전부 쓰고 실제 배수를 알린다
        print(f"합성 v2 세트가 모자라 전부 사용: {len(groups)}/{n}세트 (실제 {float(m[1]) * len(groups) / n:.2f}배)")
    return (tr & (real | win["group"].isin(groups[:n]) | (syn1 & bool(m[2])))).to_numpy()


def main(label, ver="v1", mix="all"):
    """시드별 학습 → 가장 좋은 모델 고르기 → 기준선 정하기 → 모델·설정 JSON·학습 기록 저장."""
    cfg, X, y, win = load(label, ver)
    tr = train_mask(win, mix)
    xs = X[tr].astype(np.float32)
    mean, std = float(xs.mean()), float(xs.std())
    del xs
    print(f"장치 {DEVICE}, 공부용 조각 {tr.sum()}개, 평균 {mean:.2f}, 표준편차 {std:.2f}")

    runs = {s: train_one(s, X, y, win, mean, std, tr, mix.endswith("_aug")) for s in SEEDS}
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
        # 출처 지름길 점검: 유튜브 '아님' 클립 확률이 높으면 "유튜브 = 있음"을 배운 것
        "real_val_youtube_neg_median": float(real.loc[(real["origin"] == "youtube") & (real["y"] == 0), "p"].median()),
        "threshold": threshold,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))

    out = run_dir(label, ver, mix)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in state.items()}}, out / "model.pth")
    config = {**cfg, "size": "small", "mean": mean, "std": std, "threshold": threshold}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "train_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
