"""train.py로 저장한 모델을 시험지로 채점한다: 클립 PR-AUC, 묶음 단위 부트스트랩 95% 구간, 통과 여부와 참고 기록(9번 티켓).
시험지는 최종 모델을 정한 뒤 한 번만 연다. 다시 열면 열어 본 횟수가 결과 파일에 남는다.
사용: python src/test_model.py prolongation [모델 버전] [all|real] [시험지 버전]  (예: v1 모델을 새 시험지로: prolongation v1 all v2)
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from model import SmallCNN
from train import DEVICE, clip_scores, load, predict, run_dir

N_BOOT = 2000


def bootstrap(c, seed=0):
    """묶음(영상·화자)을 다시 뽑아 클립 PR-AUC의 95% 구간을 구한다."""
    rng = np.random.default_rng(seed)
    by = dict(list(c.groupby("group")))
    names = list(by)
    vals = []
    for _ in range(N_BOOT):
        s = pd.concat([by[g] for g in rng.choice(names, len(names))])
        if s["y"].nunique() == 2:  # 한쪽 정답만 뽑히면 PR-AUC를 잴 수 없다
            vals.append(average_precision_score(s["y"], s["p"]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def main(label, ver="v1", mix="all", data_ver=None):
    """모델을 열어 시험지를 채점하고 결과를 출력·저장한다."""
    data_ver = data_ver or ver
    out = run_dir(label, ver, mix)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    _, X, _, win = load(label, data_ver)
    model = SmallCNN().to(DEVICE)
    model.load_state_dict(torch.load(out / "model.pth", weights_only=True)["state_dict"])

    te = (win["slot"] == "test").to_numpy()
    p = predict(model, X[te], cfg["mean"], cfg["std"])
    c = clip_scores(win[te], p)
    pred = (c["p"] >= cfg["threshold"]).astype(int)
    pr_auc, chance = average_precision_score(c["y"], c["p"]), float(c["y"].mean())
    lo, hi = bootstrap(c)

    neg = c[c["y"] == 0]
    kind = np.where(neg["label"] != "normal", "다른 이상 라벨", np.where(neg["origin"] == "youtube", "유튜브 정상", "그 밖의 정상"))
    false_alarm = pred[c["y"] == 0].groupby(kind).agg(["mean", "size"])

    path = out / ("test_result.json" if data_ver == ver else f"test_result_{data_ver}.json")
    tp, pos = int(pred[c["y"] == 1].sum()), int(c["y"].sum())
    opened = json.loads(path.read_text(encoding="utf-8"))["opened"] + 1 if path.exists() else 1
    result = {
        "opened": opened,
        "clips": int(len(c)), "positives": int(c["y"].sum()), "groups": int(c["group"].nunique()),
        "pr_auc": pr_auc, "ci95": [lo, hi], "chance": chance, "pass": lo > chance,
        "roc_auc": roc_auc_score(c["y"], c["p"]),
        "threshold": cfg["threshold"],
        "precision": precision_score(c["y"], pred, zero_division=0),
        "recall": recall_score(c["y"], pred),
        "recall_frac": f"{tp}/{pos}", "precision_frac": f"{tp}/{int(pred.sum())}",  # PPT 점수표용 분수
        "f1": f1_score(c["y"], pred),
        "false_alarm_by_kind": {k: {"rate": float(r["mean"]), "clips": int(r["size"])} for k, r in false_alarm.iterrows()},
        "window_pr_auc": average_precision_score(win.loc[te, "y"], p),
    }
    if opened > 1:
        print(f"주의: 시험지를 {opened}번째 열었다. 결과와 함께 기록한다.")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
