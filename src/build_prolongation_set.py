"""연장 모델의 학습 재료를 골라 3초 조각으로 자르고 로그-멜 배열로 바꿔 data/prolongation_<버전>.npz와 조각 목록 CSV로 저장한다.
v2는 확인을 통과한 지인 녹음을 더하고 지인 시험지를 새 시험지로 쓴다. 합성 v2가 Drive에 있으면 공부용에 함께 넣는다(얼마나 쓸지는 train.py가 고른다). 사용: python src/build_prolongation_set.py [v1|v2]
공부용은 0.5초 간격으로 자르고, 검증용·시험지는 판별처럼 1초 간격으로 모든 조각을 자른다.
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
SYN2 = Path(r"G:\내 드라이브\tts_dataset\synthetic_v2\full")
SYN2_EXTRA_MAX = 1.2  # 보통판보다 1.2초 넘게 늘어난 합성 연장은 폭주(무작위 30세트 중 1.88초짜리가 귀로 "기괴하게 길어짐")


def rel(path):
    """목록 표의 절대 경로를 labels/ 표의 'label/파일명' 형태로 바꾼다."""
    p = PureWindowsPath(path)
    return f"{p.parent.name}/{p.name}"


def pick_clips():
    """연장 모델에 쓸 클립을 골라 자리(slot)와 정답(y)을 붙인다."""
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    split = pd.read_csv(ROOT / "splits" / "split_v1.csv")
    relisten = pd.read_csv(ROOT / "labels" / "relisten.csv", encoding="utf-8-sig")
    df["file"] = df["path"].map(rel)
    df["group"] = df.apply(group_of, axis=1)
    df["slot"] = df["group"].map(dict(zip(split["group"], split["slot"])))
    df = df[~df["exclude"]]

    real, syn = df[df["source"] == "real"], df[df["source"] == "synthetic"]
    # 다시 듣기에서 빼거나 연장·배경음·효과음이 들린 실제 정상·떨림·에너지 클립은 '아님'에서 뺀다
    noisy = relisten["note"].isin(["배경음", "효과음"])
    bad = relisten.loc[(relisten["exclude"] == "O") | (relisten["prolongation_too"] == "O") | noisy, "file"]
    negatives = real[(real["label"] != "prolongation") & ~real["file"].isin(bad)]
    syn = syn[syn["kind"].isin(["normal_energy", "slow_normal", "prolongation"]) & ~syn["qc"].isin(["hold", "exclude"])]

    clips = pd.concat([real[real["label"] == "prolongation"], negatives, syn])
    if VER == "v2":
        clips = with_friend(clips)
        if (SYN2 / "manifest.csv").exists():
            s2 = syn2_clips()
            clips = pd.concat([clips, s2, syn2_long(s2)])
    clips["y"] = (clips["label"] == "prolongation").astype(int)
    clips["variant"] = np.where(clips["kind"] == "prolongation", clips["path"].str[-5], "")  # 합성 연장 B/C
    assert clips["slot"].notna().all()
    return clips.reset_index(drop=True)


def with_friend(clips):
    """v2: v1 시험지는 이미 열어 봤으므로 공부용으로 돌리고, 지인 녹음을 더한다(새 시험지는 지인 녹음)."""
    return pd.concat([clips.assign(slot=clips["slot"].replace("test", "train")), friend_clips()])


def friend_clips():
    """확인을 통과한 지인 녹음에 자리를 붙인다. 공부·검증용 사람 중 25%를 검증용으로 뗀다(v1의 공부·검증·시험 60/20/20과 같은 비율)."""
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


def syn2_clips():
    """합성 v2(연장·보통·천천히 세트)를 공부용으로 붙인다. 연장이 제대로 안 늘어난 세트는 셋 다 뺀다.
    귀 확인(full_check·long_check)에서 연장 X면 빼고, 1.2초 넘게 늘어났어도 귀로 O면 남긴다."""
    m = pd.read_csv(SYN2 / "manifest.csv", encoding="utf-8-sig")
    m["group"] = "syn2:" + m["voice_name"] + "__" + m["sentence_id"]
    ear = pd.concat([pd.read_csv(p, encoding="utf-8-sig", dtype=str) for p in SYN2.parent.glob("*_check/listen_review.csv")])
    ear_ok, ear_x = (set("syn2:" + ear.loc[ear["pro"] == v, "key"]) for v in ("O", "X"))
    pro = m["kind"] == "prolong"
    long = (m["extra_sec"] > SYN2_EXTRA_MAX) & ~m["group"].isin(ear_ok)
    bad = m.loc[pro & ((m["status"] != "ok") | long | m["group"].isin(ear_x) | ~(m["span_e"] - m["span_s"] <= CFG["win_sec"])), "group"]
    m = m[~m["group"].isin(bad)]
    return m.assign(file="syn2/" + m["file"], path=m["file"].map(lambda f: str(SYN2 / "audio" / f)), source="synthetic",
                    origin="syn2", kind="syn2_" + m["kind"], label=np.where(m["kind"] == "prolong", "prolongation", "normal"),
                    sentence=m["sentence_id"], variant="", slot="train")


def positive_starts(row, all_starts, marks):
    """연장 클립의 공부용 조각 중 연장을 담은 조각의 시작초만 고른다."""
    win = CFG["win_sec"]
    if row["source"] == "real" or row["origin"] == "syn2":  # 합성 v2는 Typecast 시간 정보가 연장 구간
        spans = marks.loc[marks["file"] == row["file"], ["start_sec", "end_sec"]].to_numpy()
        # shortcut: 3초보다 긴 연장 구간 규칙(1초 이상 겹침)은 아직 없는 경우라 넣지 않았다. 생기면 추가한다.
        assert len(spans) and (spans[:, 1] - spans[:, 0] <= win).all(), row["file"]
        return [s for s in all_starts if any(s <= a + TOL and s + win >= b - TOL for a, b in spans)]
    if row["sentence"] == "sent_06":  # 늘린 단어가 문장 맨 앞
        return all_starts[:1]
    if row["sentence"] in ("sent_01", "sent_02", "sent_03"):  # 늘린 단어가 끝 쪽
        return all_starts[-1:]
    return all_starts  # sent_05: 가운데라 모든 조각에 들어간다


def syn2_long(s2):
    """같은 목소리의 합성 v2 세트 3개를 이어 붙인 긴 답변 목록: 보통·보통·보통(아님)과 보통·연장·보통(가운데만 연장).
    실제 답변처럼 문장 경계와 연장이 3초 조각 어디에나 걸리게 하려는 것이다. 소리는 build에서 경로(|로 구분)를 이어 붙여 만든다."""
    rows = []
    for voice, g in s2.groupby("voice_name"):
        sets = sorted(g["group"].unique())
        for k in range(0, len(sets) - 2, 3):
            part = lambda grp, kind: g[(g["group"] == grp) & (g["kind"] == kind)].iloc[0]
            a, c = part(sets[k], "syn2_normal"), part(sets[k + 2], "syn2_normal")
            for mid, label in [("syn2_normal", "normal"), ("syn2_prolong", "prolongation")]:
                b = part(sets[k + 1], mid)
                rows.append({"file": f"syn2long/{voice}__{k}__{label}", "path": "|".join([a["path"], b["path"], c["path"]]),
                             "source": "synthetic", "origin": "syn2long", "kind": f"syn2_long_{label}", "label": label,
                             "variant": "", "sentence": "", "group": f"syn2long:{voice}__{k}", "slot": "train",
                             "span_s": b["span_s"] if label == "prolongation" else np.nan, "span_e": b["span_e"] if label == "prolongation" else np.nan})
    return pd.DataFrame(rows)


def load_long(row):
    """긴 답변 소리(문장 사이 0.4초 쉼)와, 가운데 문장 연장 구간의 이어 붙인 뒤 시각(없으면 None)."""
    ys = [audio_prep.load(p, CFG) for p in row["path"].split("|")]
    gap = np.zeros(int(0.4 * CFG["sr"]), np.float32)
    off = (len(ys[0]) + len(gap)) / CFG["sr"]
    span = (off + row["span_s"], off + row["span_e"]) if pd.notna(row["span_s"]) else None
    return np.concatenate([ys[0], gap, ys[1], gap, ys[2]]), span


def long_window_y(span, s):
    """긴 답변 조각 정답: 연장 구간을 통째로 담으면 1, 연장 구간과 전혀 안 겹치면 0, 반쯤 걸치면 None(애매해서 뺌)."""
    win = CFG["win_sec"]
    if span is None or s + win <= span[0] or s >= span[1]:
        return 0
    return 1 if s <= span[0] + TOL and s + win >= span[1] - TOL else None


def flush(mels, parts, out):
    """모인 조각을 디스크에 내려 메모리를 비운다(조각을 한꺼번에 들고 있으면 8GB 컴퓨터에서 멈춘다)."""
    if mels:
        parts.append(out.with_name(f"{out.name}_part{len(parts)}.npy"))
        np.save(parts[-1], np.stack(mels))
        mels.clear()


def save_parts(parts, n, out, y):
    """나눠 저장한 조각을 디스크 위 배열(memmap)로 이어 붙여 npz로 저장한다. 메모리에는 한 덩어리씩만 올라가고,
    새 파일을 다 쓴 뒤에 바꿔 넣어서 저장 중에 멈춰도 원래 파일은 남는다."""
    tmp, new = out.with_name(out.name + "_all.npy"), out.with_name(out.name + "_new.npz")
    X = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, *np.load(parts[0], mmap_mode="r").shape[1:]))
    k = 0
    for p in parts:
        part = np.load(p)
        X[k:k + len(part)] = part
        k += len(part)
    assert k == n
    np.savez_compressed(new, X=X, y=y)
    del X, part
    new.replace(out.with_suffix(".npz"))
    for p in [*parts, tmp]:
        p.unlink()


def main():
    """클립을 골라 조각마다 로그-멜을 만들고, 배열과 조각 목록을 저장한 뒤 개수를 출력한다."""
    clips = pick_clips()
    marks = pd.read_csv(ROOT / "labels" / "prolongation_marks.csv", encoding="utf-8-sig")
    if VER == "v2":
        marks = pd.concat([marks, pd.read_csv(ROOT / "labels" / "friend_prolong_marks.csv", encoding="utf-8-sig")])
        if "span_s" in clips:
            s2 = clips[(clips["origin"] == "syn2") & (clips["y"] == 1)]
            marks = pd.concat([marks, pd.DataFrame({"file": s2["file"], "start_sec": s2["span_s"], "end_sec": s2["span_e"]})])
    rows, mels, parts = [], [], []
    for i, row in clips.iterrows():
        if len(mels) >= 2000:
            flush(mels, parts, OUT)
        if row["origin"] == "syn2long":  # 긴 답변: 조각마다 가운데 문장의 연장 구간을 담았는지로 정답을 매긴다
            y, span = load_long(row)
            for s in audio_prep.starts(y, CFG, TRAIN_HOP):
                yw = long_window_y(span, s)
                if yw is not None:
                    mels.append(audio_prep.logmel(y, s, CFG).astype(np.float16))
                    rows.append({"clip": i, "start_sec": s, "yw": yw})
            continue
        y = audio_prep.load(row["path"], CFG)
        train = row["slot"] == "train"
        st = audio_prep.starts(y, CFG, TRAIN_HOP if train else CFG["judge_hop_sec"])
        if train and row["y"] == 1:
            st = positive_starts(row, st, marks)
            assert st, f"연장 조각이 없음: {row['file']}"
        for s in st:
            mels.append(audio_prep.logmel(y, s, CFG).astype(np.float16))
            rows.append({"clip": i, "start_sec": s, "yw": row["y"]})
        if i % 200 == 0:
            print(f"{i}/{len(clips)}", file=sys.stderr)

    keep = ["file", "source", "origin", "kind", "label", "variant", "sentence", "group", "slot", "y"]
    windows = pd.DataFrame(rows).join(clips[keep], on="clip")
    windows["y"] = windows.pop("yw").astype(int)  # 조각 정답(긴 답변만 클립 정답과 다를 수 있다)
    flush(mels, parts, OUT)
    save_parts(parts, len(rows), OUT, windows["y"].to_numpy(np.int8))
    windows.to_csv(OUT.with_name(OUT.name + "_windows.csv"), index=False, encoding="utf-8-sig")
    print("클립 수\n", pd.crosstab([clips["source"], clips["y"]], clips["slot"]))
    print("조각 수\n", pd.crosstab([windows["source"], windows["y"]], windows["slot"]))


if __name__ == "__main__":
    main()
