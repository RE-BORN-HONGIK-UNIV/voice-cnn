"""떨림 모델의 학습 재료를 골라 3초 조각으로 자르고 로그-멜 배열로 바꿔 data/tremor_v1.npz와 조각 목록 CSV로 저장한다.
재료는 14번, 손질은 15번 티켓을 따른다. 떨림 클립은 구간 표시 없이 모든 조각을 떨림으로 본다.
자르기·저장 방식은 build_prolongation_set.py와 같다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import audio_prep
from build_prolongation_set import TRAIN_HOP, rel
from make_split import group_of

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "tremor.json").read_text(encoding="utf-8"))
OUT = ROOT / "data" / "tremor_v1"
SYN_KINDS = ["tremor_v1", "normal_energy", "slow_normal", "prolongation", "world_resynth_normal"]


def pick_clips():
    """14번 티켓 규칙대로 떨림 모델에 쓸 클립을 골라 자리(slot)와 정답(y)을 붙인다."""
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    split = pd.read_csv(ROOT / "splits" / "split_v1.csv")
    relisten = pd.read_csv(ROOT / "labels" / "relisten.csv", encoding="utf-8-sig")
    marks = pd.read_csv(ROOT / "labels" / "prolongation_marks.csv", encoding="utf-8-sig")
    df["file"] = df["path"].map(rel)
    df["group"] = df.apply(group_of, axis=1)
    df["slot"] = df["group"].map(dict(zip(split["group"], split["slot"])))
    df = df[~df["exclude"]]

    real, syn = df[df["source"] == "real"], df[df["source"] == "synthetic"]
    # 뺄 파일과 배경음·효과음 클립은 양쪽 모두에서 뺀다. '연장도 있음'은 떨림 모델에서는 그대로 쓴다.
    noisy = relisten["note"].isin(["배경음", "효과음"])
    bad = set(relisten.loc[(relisten["exclude"] == "O") | noisy, "file"])
    bad |= set(marks.loc[marks["note"].fillna("").str.contains("떨림"), "file"])  # 떨림도 들리는 연장 클립
    real = real[~real["file"].isin(bad)]
    syn = syn[syn["kind"].isin(SYN_KINDS) & ~syn["qc"].isin(["hold", "exclude"])]

    clips = pd.concat([real, syn])
    clips["y"] = (clips["label"] == "tremor").astype(int)
    assert clips["slot"].notna().all()
    return clips.reset_index(drop=True)


def main():
    """클립을 골라 조각마다 로그-멜을 만들고, 배열과 조각 목록을 저장한 뒤 개수를 출력한다."""
    clips = pick_clips()
    rows, mels = [], []
    for i, row in clips.iterrows():
        y = audio_prep.load(row["path"], CFG)
        hop = TRAIN_HOP if row["slot"] == "train" else CFG["judge_hop_sec"]
        for s in audio_prep.starts(y, CFG, hop):
            mels.append(audio_prep.logmel(y, s, CFG).astype(np.float16))
            rows.append({"clip": i, "start_sec": s})
        if i % 200 == 0:
            print(f"{i}/{len(clips)}", file=sys.stderr)

    keep = ["file", "source", "origin", "kind", "label", "sentence", "group", "slot", "y"]
    windows = pd.DataFrame(rows).join(clips[keep], on="clip")
    np.savez_compressed(OUT.with_suffix(".npz"), X=np.stack(mels), y=windows["y"].to_numpy(np.int8))
    windows.to_csv(OUT.with_name(OUT.name + "_windows.csv"), index=False, encoding="utf-8-sig")
    print("클립 수\n", pd.crosstab([clips["source"], clips["label"], clips["y"]], clips["slot"]))
    print("조각 수\n", pd.crosstab([windows["source"], windows["y"]], windows["slot"]))


if __name__ == "__main__":
    main()
