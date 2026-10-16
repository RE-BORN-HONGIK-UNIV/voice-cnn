"""목록 표(data/manifest.csv)의 파일을 묶음으로 묶고, 묶음마다 공부용/검증용/시험지 자리를 정해 splits/split_v1.csv에 고정한다.
규칙은 .scratch/stage1-cnn-v1/issues/05-split-rules.md를 따른다. 한 번 만든 표는 덮어쓰지 않는다.
"""
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.csv"
OUT = ROOT / "splits" / "split_v1.csv"
ABNORMAL = ["prolongation", "tremor", "energy"]


def group_of(row):
    """파일 한 줄이 속한 묶음 이름을 돌려준다(유튜브는 영상, 그 밖은 화자)."""
    if row["source"] == "synthetic":
        return f"syn:{row['speaker']}"
    if row["origin"] == "youtube":
        return f"video:{row['video']}"
    return f"speaker:{row['speaker']}"


def deal(groups, ratios, rng):
    """묶음 목록을 섞어서 비율대로 train/val/test 자리를 나눠 준다."""
    groups = sorted(groups)
    rng.shuffle(groups)
    n_train, n_val = round(len(groups) * ratios[0]), round(len(groups) * ratios[1])
    return {g: "train" if i < n_train else "val" if i < n_train + n_val else "test"
            for i, g in enumerate(groups)}


def assign(df, seed):
    """시드 하나로 모든 묶음의 자리를 정한다."""
    rng = random.Random(seed)
    real, syn = df[df["source"] == "real"], df[df["source"] == "synthetic"]
    yt = real[real["origin"] == "youtube"]
    normal_videos = set(yt.loc[yt["label"] == "normal", "group"])
    slots = {}
    # 유튜브 정상 영상 5개는 따로 3/1/1, 나머지 영상은 60/20/20
    slots |= deal(normal_videos, (0.6, 0.2), rng)
    slots |= deal(set(yt["group"]) - normal_videos, (0.6, 0.2), rng)
    # 영상 없는 실제 음성: 화자 1명뿐인 출처는 전부 공부용, 여러 명이면 화자 단위 60/20/20
    for _, part in real[real["origin"] != "youtube"].groupby("origin"):
        if part["speaker"].nunique() == 1:
            slots |= {g: "train" for g in part["group"]}
        else:
            slots |= deal(set(part["group"]), (0.6, 0.2), rng)
    slots |= deal(set(syn["group"]), (0.8, 0.2), rng)
    return slots


def balanced(df, slots):
    """검증용·시험지에 이상 라벨이 각각 약 20%(±5%), 영상 3개 이상 들어갔는지 본다."""
    real = df[(df["source"] == "real") & ~df["exclude"]].assign(slot=lambda d: d["group"].map(slots))
    for label in ABNORMAL:
        part = real[real["label"] == label]
        for slot in ["val", "test"]:
            inside = part[part["slot"] == slot]
            if not 0.15 <= len(inside) / len(part) <= 0.25 or inside["group"].nunique() < 3:
                return False
    return True


def main():
    """조건을 처음 만족하는 시드로 나누고, 표를 저장한 뒤 요약을 출력한다."""
    if OUT.exists():
        sys.exit(f"{OUT}가 이미 있습니다. 나눔은 고정이라 덮어쓰지 않습니다.")
    df = pd.read_csv(MANIFEST)
    df["group"] = df.apply(group_of, axis=1)
    seed = next(s for s in range(10_000) if balanced(df, assign(df, s)))
    slots = assign(df, seed)

    df["slot"] = df["group"].map(slots)
    assert df["slot"].notna().all()
    assert not (df.loc[df["source"] == "synthetic", "slot"] == "test").any()

    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(sorted(slots.items()), columns=["group", "slot"]).to_csv(OUT, index=False, encoding="utf-8-sig")
    used = df[~df["exclude"]]
    print(f"시드 {seed}, 묶음 {len(slots)}개 → {OUT}")
    print(pd.crosstab([used["source"], used["label"]], used["slot"], margins=True))


if __name__ == "__main__":
    main()
