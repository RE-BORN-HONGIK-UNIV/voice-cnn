"""연장 모델의 학습 재료를 골라 3초 조각으로 자르고 로그-멜 배열로 바꿔 data/prolongation_<버전>.npz와 조각 목록 CSV로 저장한다.
v2는 확인을 통과한 지인 녹음을 더하고 지인 시험지를 새 시험지로 쓴다. 사용: python src/build_prolongation_set.py [v1|v2]
재료는 4번, 조각 정답은 7번, 손질은 6번 티켓을 따른다. 공부용은 0.5초 간격으로 자르고, 검증용·시험지는 판별처럼 1초 간격으로 모든 조각을 자른다.
정규화(평균·표준편차)는 학습 때 공부용에서 구하므로 여기서는 바닥값까지만 적용한 dB 값을 저장한다.
"""
import json
import random
import sys
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

import audio_prep
from make_split import group_of

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "prolongation.json").read_text(encoding="utf-8"))
TRAIN_HOP = 0.5
TOL = 0.25  # 손으로 적은 연장 구간이 이만큼 조각 밖으로 나가도 봐준다
VER = sys.argv[1] if len(sys.argv) > 1 else "v1"
OUT = ROOT / "data" / f"prolongation_{VER}"


def rel(path):
    """목록 표의 절대 경로를 labels/ 표의 'label/파일명' 형태로 바꾼다."""
    p = PureWindowsPath(path)
    return f"{p.parent.name}/{p.name}"


def pick_clips():
    """4번 티켓 규칙대로 연장 모델에 쓸 클립을 골라 자리(slot)와 정답(y)을 붙인다."""
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    split = pd.read_csv(ROOT / "splits" / "split_v1.csv")
    relisten = pd.read_csv(ROOT / "labels" / "relisten.csv", encoding="utf-8-sig")
    df["file"] = df["path"].map(rel)
    df["group"] = df.apply(group_of, axis=1)
    df["slot"] = df["group"].map(dict(zip(split["group"], split["slot"])))
    df = df[~df["exclude"]]

    real, syn = df[df["source"] == "real"], df[df["source"] == "synthetic"]
    # 다시 듣기에서 빼거나 연장·배경음·효과음이 들린 실제 정상·떨림·에너지 클립은 '아님'에서 뺀다(12번 티켓)
    noisy = relisten["note"].isin(["배경음", "효과음"])
    bad = relisten.loc[(relisten["exclude"] == "O") | (relisten["prolongation_too"] == "O") | noisy, "file"]
    negatives = real[(real["label"] != "prolongation") & ~real["file"].isin(bad)]
    syn = syn[syn["kind"].isin(["normal_energy", "slow_normal", "prolongation"]) & ~syn["qc"].isin(["hold", "exclude"])]

    clips = pd.concat([real[real["label"] == "prolongation"], negatives, syn])
    if VER == "v2":
        clips = with_friend(clips)
    clips["y"] = (clips["label"] == "prolongation").astype(int)
    clips["variant"] = np.where(clips["kind"] == "prolongation", clips["path"].str[-5], "")  # 합성 연장 B/C
    assert clips["slot"].notna().all()
    return clips.reset_index(drop=True)


def with_friend(clips):
    """v2: v1 시험지는 이미 열어 봤으므로 공부용으로 돌리고, 지인 녹음을 더한다(새 시험지는 지인 녹음)."""
    return pd.concat([clips.assign(slot=clips["slot"].replace("test", "train")), friend_clips()])


def friend_clips():
    """확인을 통과한 지인 녹음에 자리를 붙인다. 공부·검증용 사람 중 25%를 검증용으로 뗀다(지도 1의 60/20/20과 같은 비율)."""
    df = pd.read_csv(ROOT / "data" / "friend_manifest.csv", encoding="utf-8-sig")
    review = pd.read_csv(ROOT / "labels" / "friend_review.csv", encoding="utf-8-sig")
    split = pd.read_csv(ROOT / "splits" / "split_friend_v2.csv")
    df = df[~df["path"].isin(review.loc[review["exclude"] == "O", "path"])]
    sids = sorted(split.loc[split["split"] == "trainval", "sid"])
    random.Random(42).shuffle(sids)
    val = set(sids[:round(len(sids) * 0.25)])
    test = df["sid"].map(dict(zip(split["sid"], split["split"]))) == "test"
    return df.assign(
        slot=np.where(test, "test", np.where(df["sid"].isin(val), "val", "train")),
        file=df["path"], path=df["path"].map(lambda p: str(ROOT / p)),
        source="real", origin="friend", variant="", sentence="", group="friend:" + df["sid"])


def positive_starts(row, all_starts, marks):
    """연장 클립의 공부용 조각 중 연장을 담은 조각의 시작초만 고른다(7번 티켓)."""
    win = CFG["win_sec"]
    if row["source"] == "real":
        spans = marks.loc[marks["file"] == row["file"], ["start_sec", "end_sec"]].to_numpy()
        # shortcut: 3초보다 긴 연장 구간 규칙(1초 이상 겹침)은 아직 없는 경우라 넣지 않았다. 생기면 추가한다.
        assert len(spans) and (spans[:, 1] - spans[:, 0] <= win).all(), row["file"]
        return [s for s in all_starts if any(s <= a + TOL and s + win >= b - TOL for a, b in spans)]
    if row["sentence"] == "sent_06":  # 늘린 단어가 문장 맨 앞
        return all_starts[:1]
    if row["sentence"] in ("sent_01", "sent_02", "sent_03"):  # 늘린 단어가 끝 쪽
        return all_starts[-1:]
    return all_starts  # sent_05: 가운데라 모든 조각에 들어간다


def main():
    """클립을 골라 조각마다 로그-멜을 만들고, 배열과 조각 목록을 저장한 뒤 개수를 출력한다."""
    clips = pick_clips()
    marks = pd.read_csv(ROOT / "labels" / "prolongation_marks.csv", encoding="utf-8-sig")
    if VER == "v2":
        marks = pd.concat([marks, pd.read_csv(ROOT / "labels" / "friend_prolong_marks.csv", encoding="utf-8-sig")])
    rows, mels = [], []
    for i, row in clips.iterrows():
        y = audio_prep.load(row["path"], CFG)
        train = row["slot"] == "train"
        st = audio_prep.starts(y, CFG, TRAIN_HOP if train else CFG["judge_hop_sec"])
        if train and row["y"] == 1:
            st = positive_starts(row, st, marks)
            assert st, f"연장 조각이 없음: {row['file']}"
        for s in st:
            mels.append(audio_prep.logmel(y, s, CFG).astype(np.float16))
            rows.append({"clip": i, "start_sec": s})
        if i % 200 == 0:
            print(f"{i}/{len(clips)}", file=sys.stderr)

    keep = ["file", "source", "origin", "kind", "label", "variant", "sentence", "group", "slot", "y"]
    windows = pd.DataFrame(rows).join(clips[keep], on="clip")
    np.savez_compressed(OUT.with_suffix(".npz"), X=np.stack(mels), y=windows["y"].to_numpy(np.int8))
    windows.to_csv(OUT.with_name(OUT.name + "_windows.csv"), index=False, encoding="utf-8-sig")
    print("클립 수\n", pd.crosstab([clips["source"], clips["y"]], clips["slot"]))
    print("조각 수\n", pd.crosstab([windows["source"], windows["y"]], windows["slot"]))


if __name__ == "__main__":
    main()
