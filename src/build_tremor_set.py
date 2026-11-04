"""떨림 모델의 학습 재료를 골라 3초 조각으로 자르고 로그-멜 배열로 바꿔 data/tremor_v1.npz와 조각 목록 CSV로 저장한다.
재료는 14번, 손질은 15번 티켓을 따른다. 떨림 클립은 구간 표시 없이 모든 조각을 떨림으로 본다.
--codec을 붙이면 유튜브가 아닌 공부용 클립의 압축 흉내 판을 더한다(19번 티켓). 자르기·저장(build)은 에너지 재료도 같이 쓴다.
v2는 다시 듣기(labels/tremor_relisten.csv) 결과로 떨림을 고르고 구간을 쓰며, 지인 녹음을 모두 '아님'으로 더한다. 사용: python src/build_tremor_set.py v2 --codec
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import audio_prep
from build_prolongation_set import TOL, TRAIN_HOP, friend_clips, rel
from make_split import group_of

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "tremor.json").read_text(encoding="utf-8"))
VER = "v2" if "v2" in sys.argv else "v1"
OUT = ROOT / "data" / f"tremor_{VER}"
CODEC = "--codec" in sys.argv
SYN_KINDS = ["tremor_v1", "normal_energy", "slow_normal", "prolongation", "world_resynth_normal"]


def table():
    """목록 표에 파일 이름·묶음·자리를 붙이고 뺄 파일을 거른 표와 다시 듣기 표를 돌려준다."""
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    split = pd.read_csv(ROOT / "splits" / "split_v1.csv")
    relisten = pd.read_csv(ROOT / "labels" / "relisten.csv", encoding="utf-8-sig")
    df["file"] = df["path"].map(rel)
    df["group"] = df.apply(group_of, axis=1)
    df["slot"] = df["group"].map(dict(zip(split["group"], split["slot"])))
    return df[~df["exclude"]], relisten


def pick_clips():
    """14번 티켓 규칙대로 떨림 모델에 쓸 클립을 골라 자리(slot)와 정답(y)을 붙인다."""
    df, relisten = table()
    marks = pd.read_csv(ROOT / "labels" / "prolongation_marks.csv", encoding="utf-8-sig")
    real, syn = df[df["source"] == "real"], df[df["source"] == "synthetic"]
    # 뺄 파일과 배경음·효과음 클립은 양쪽 모두에서 뺀다. '연장도 있음'은 떨림 모델에서는 그대로 쓴다.
    noisy = relisten["note"].isin(["배경음", "효과음"])
    bad = set(relisten.loc[(relisten["exclude"] == "O") | noisy, "file"])
    # 떨림도 들리거나 애매한 연장·에너지 클립(19번 티켓)
    bad |= set(marks.loc[marks["note"].fillna("").str.contains("떨림"), "file"])
    bad |= set(relisten.loc[relisten["note"].fillna("").str.contains("떨림"), "file"])
    real = real[~real["file"].isin(bad)]
    syn = syn[syn["kind"].isin(SYN_KINDS) & ~syn["qc"].isin(["hold", "exclude"])]

    clips = pd.concat([real, syn])
    if VER == "v2":
        clips = with_relisten(clips)
    clips["y"] = (clips["label"] == "tremor").astype(int)
    assert clips["slot"].notna().all()
    return clips.reset_index(drop=True)


def with_relisten(clips):
    """v2: 다시 듣기에서 떨림이 아니라고 한 실제 떨림 클립(긴장만·애매·제외)을 빼고 떨리는 구간을 붙인 뒤, 지인 녹음을 모두 '아님'으로 더한다.
    떨림 새 시험지가 없으므로 v1 자리는 그대로 두고, 지인 시험지 녹음은 '아님'으로 시험지에 들어간다."""
    r = pd.read_csv(ROOT / "labels" / "tremor_relisten.csv", encoding="utf-8-sig", dtype=str).fillna("").set_index("file")
    clips = clips[~clips["file"].isin(r.index[r["verdict"].isin(["긴장만", "애매", "제외"])])]
    clips = clips.assign(span_s=clips["file"].map(r["start_sec"]), span_e=clips["file"].map(r["end_sec"]))
    return pd.concat([clips, friend_clips()])


def in_span(starts, a, b, win):
    """떨리는 구간을 통째로 담거나(구간이 짧을 때) 구간 안에 통째로 들어가는(구간이 길 때) 조각 시작초만 남긴다."""
    return [s for s in starts if (s <= a + TOL and s + win >= b - TOL) or (s >= a - TOL and s + win <= b + TOL)]


def load_compressed(path, cfg):
    """유튜브처럼 22.05kHz·AAC 64kbps로 압축했다 푼 소리를 손질해 읽는다."""
    with tempfile.TemporaryDirectory() as d:
        m4a, wav = Path(d) / "c.m4a", Path(d) / "c.wav"
        run = lambda *a: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)
        run("-i", path, "-ar", "22050", "-c:a", "aac", "-b:a", "64k", str(m4a))
        run("-i", str(m4a), str(wav))
        return audio_prep.load(str(wav), cfg)


def build(clips, cfg, out, codec):
    """클립마다 조각 로그-멜을 만들고, 배열과 조각 목록을 저장한 뒤 개수를 출력한다. 음량을 잴 수 없는 조각은 건너뛴다."""
    rows, mels = [], []
    for i, row in clips.iterrows():
        train = row["slot"] == "train"
        versions = [(0, audio_prep.load(row["path"], cfg))]
        if codec and train and row["origin"] != "youtube":
            versions.append((1, load_compressed(row["path"], cfg)))
        for c, y in versions:
            st = audio_prep.starts(y, cfg, TRAIN_HOP if train else cfg["judge_hop_sec"])
            if train and row["y"] == 1 and row["origin"] == "friend":  # 지인 작아짐은 문장 끝에서 작아지므로 끝 조각만 '있음'
                st = st[-1:]
            span = row.get("span_s")
            if train and row["y"] == 1 and isinstance(span, str) and span:  # 표시한 떨림 구간을 담은 조각만 '있음'
                st = in_span(st, float(span), float(row["span_e"]), cfg["win_sec"])
            for s in st:
                mel = audio_prep.logmel(y, s, cfg)
                if mel is not None:
                    mels.append(mel.astype(np.float16))
                    rows.append({"clip": i, "start_sec": s, "codec": c})
        if i % 200 == 0:
            print(f"{i}/{len(clips)}", file=sys.stderr)

    keep = ["file", "source", "origin", "kind", "label", "sentence", "group", "slot", "y"]
    windows = pd.DataFrame(rows).join(clips[keep], on="clip")
    np.savez_compressed(out.with_suffix(".npz"), X=np.stack(mels), y=windows["y"].to_numpy(np.int8))
    windows.to_csv(out.with_name(out.name + "_windows.csv"), index=False, encoding="utf-8-sig")
    print("클립 수\n", pd.crosstab([clips["source"], clips["label"], clips["y"]], clips["slot"]))
    print("조각 수\n", pd.crosstab([windows["source"], windows["y"], windows["codec"]], windows["slot"]))
    print("조각이 하나도 없는 클립:", len(clips) - windows["clip"].nunique())


if __name__ == "__main__":
    build(pick_clips(), CFG, OUT, CODEC)
