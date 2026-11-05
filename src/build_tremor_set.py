"""떨림 모델의 학습 재료를 골라 3초 조각으로 자르고 로그-멜 배열로 바꿔 data/tremor_v1.npz와 조각 목록 CSV로 저장한다.
떨림 클립은 구간 표시 없이 모든 조각을 떨림으로 본다.
--codec을 붙이면 유튜브가 아닌 공부용 클립의 압축 흉내 판을 더한다. 자르기·저장(build)은 에너지 재료도 같이 쓴다.
v2는 다시 듣기(labels/tremor_relisten.csv) 결과로 떨림을 고르고 구간을 쓰며, 지인 녹음을 모두 '아님'으로 더한다.
합성 v2 떨림판이 Drive에 있으면 같은 목소리·문장의 재합성·보통·천천히·연장판과 한 세트로 공부용에 넣는다. 사용: python src/build_tremor_set.py v2 --codec
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import audio_prep
from build_prolongation_set import SYN2, TOL, TRAIN_HOP, flush, friend_clips, rel, save_parts, syn2_clips
from make_split import group_of

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "configs" / "tremor.json").read_text(encoding="utf-8"))
VER = "v2" if "v2" in sys.argv else "v1"
OUT = ROOT / "data" / f"tremor_{VER}"
CODEC = "--codec" in sys.argv
SYN_KINDS = ["tremor_v1", "normal_energy", "slow_normal", "prolongation", "world_resynth_normal"]
TREMOR2 = SYN2.parent / "tremor"
PART = 2000  # 조각을 이만큼 모을 때마다 디스크에 내린다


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
    """떨림 모델에 쓸 클립을 골라 자리(slot)와 정답(y)을 붙인다."""
    df, relisten = table()
    marks = pd.read_csv(ROOT / "labels" / "prolongation_marks.csv", encoding="utf-8-sig")
    real, syn = df[df["source"] == "real"], df[df["source"] == "synthetic"]
    # 뺄 파일과 배경음·효과음 클립은 양쪽 모두에서 뺀다. '연장도 있음'은 떨림 모델에서는 그대로 쓴다.
    # v2는 배경음 클립을 공부용에서만 빼고 검증·시험지에는 남긴다(검증 떨림이 너무 적고, 음악에 속는지도 본다).
    noisy = set(relisten.loc[relisten["note"].isin(["배경음", "효과음"]), "file"])
    bad = set(relisten.loc[relisten["exclude"] == "O", "file"])
    # 떨림도 들리거나 애매한 연장·에너지 클립
    bad |= set(marks.loc[marks["note"].fillna("").str.contains("떨림"), "file"])
    bad |= set(relisten.loc[relisten["note"].fillna("").str.contains("떨림"), "file"])
    real = real[~real["file"].isin(bad) & ~(real["file"].isin(noisy) & ((real["slot"] == "train") | (VER == "v1")))]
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
    # 배경음악이 깔린 떨림은 공부용에서만 뺀다('아님'에는 음악이 없어 "음악 = 떨림"을 배울 수 있음). 검증·시험지에는 남겨 음악에 속는지 본다
    music = r.index[r["note"].str.contains("배경음악")]
    clips = clips[~(clips["file"].isin(music) & (clips["slot"] == "train"))]
    clips = clips.assign(span_s=clips["file"].map(r["start_sec"]), span_e=clips["file"].map(r["end_sec"]))
    clips = pd.concat([clips, friend_clips(), youtube_tremor(), youtube_negatives()])
    return pd.concat([clips, syn2_tremor()]) if (TREMOR2 / "manifest.csv").exists() else clips


def youtube_tremor():
    """손으로 고른 유튜브 떨림(수상 소감·은퇴 회견)을 사람 단위로 시험지(약 16개)·검증(약 10개)·공부용에 나눠 붙인다.
    떨림 시험지가 6개뿐이라 새 사람으로 시험지부터 채운다. 같은 방송 소리의 '아님'(youtube_negatives)이 함께 들어가므로 배경 소음 클립도 쓴다."""
    d = pd.read_csv(ROOT / "labels" / "tremor_youtube.csv", encoding="utf-8-sig", dtype=str).fillna("")
    d = d[(d["verdict"] == "떨림") & ~d["note"].str.contains("기존데이터")]  # 기존 데이터와 같은 사람이면 자리를 맞출 수 없어 뺀다
    person = d["file"].str[5:16].replace({"K-YUIn3Ms3k": "GFQKD-5yhmU"})  # 이광수 영상 둘은 한 사람
    order = sorted(person.unique())
    random.Random(42).shuffle(order)
    slot, n = {}, {"test": 0, "val": 0, "train": 0}
    for p in order:
        s = "test" if n["test"] < 16 else "val" if n["val"] < 10 else "train"
        slot[p] = s
        n[s] += int((person == p).sum())
    d = d.assign(slot=person.map(slot), group="ytperson:" + person, path=d["file"].map(lambda f: str(ROOT / "data" / "yt_tremor" / f)),
                 source="real", origin="youtube", kind="yt_tremor", label="tremor", sentence="", variant="",
                 span_s=d["start_sec"], span_e=d["end_sec"])
    return d


def youtube_negatives():
    """유튜브 후보 중 다시 들어 '확실히 아님'으로 고른 조각(시상식·인터뷰의 떨리지 않는 말소리, 진행자 포함)을 '아님'으로 붙인다.
    방송 소리 안에서도 떨림과 아님을 가르게 해서 "방송 녹음 = 떨림" 지름길을 막는다. 영상 단위로 공부용 1/2·검증 1/4·시험지 1/4."""
    d = pd.read_csv(ROOT / "labels" / "tremor_youtube_neg.csv", encoding="utf-8-sig", dtype=str).fillna("")
    d = d[d["verdict"] == "확실히 아님"]
    vid = d["file"].str[5:16]
    order = sorted(vid.unique())
    random.Random(7).shuffle(order)
    slot = {v: ("train", "train", "val", "test")[i % 4] for i, v in enumerate(order)}
    return d.assign(slot=vid.map(slot), group="ytneg:" + vid, path=d["file"].map(lambda f: str(ROOT / "data" / "yt_tremor" / f)),
                    source="real", origin="youtube", kind="yt_normal", label="normal", sentence="", variant="")


def syn2_tremor():
    """합성 v2 세트(보통·천천히·연장 = 아님)에 같은 목소리·문장의 떨림판(있음)과 재합성판(아님)을 더한다."""
    s = syn2_clips()
    t = pd.read_csv(TREMOR2 / "manifest.csv", encoding="utf-8-sig")
    t["group"] = "syn2:" + t["voice_name"] + "__" + t["sentence_id"]
    t = t[t["group"].isin(s["group"])]
    extra = [t.assign(file="syn2t/" + t[col], path=t[col].map(lambda x: str(TREMOR2 / "audio" / x)), kind="syn2_" + kind, label=label)
             for col, kind, label in [("tremor_file", "tremor", "tremor"), ("resynth_file", "resynth", "normal")]]
    return pd.concat([s, *(e.assign(source="synthetic", origin="syn2", sentence=e["sentence_id"], variant="", slot="train") for e in extra)])


def in_span(starts, a, b, win):
    """떨리는 구간을 통째로 담거나(구간이 짧을 때) 구간 안에 통째로 들어가는(구간이 길 때) 조각 시작초만 남긴다."""
    return [s for s in starts if (s <= a + TOL and s + win >= b - TOL) or (s >= a - TOL and s + win <= b + TOL)]


def fade_window_y(row, s, win):
    """긴 답변 작아짐판의 조각 정답: 알고 있는 작아짐 곡선으로 조각 안에서 줄어든 크기를 재서 6 dB 이상이면 1, 2 dB 미만이면 0, 그 사이는 None(애매해서 뺌)."""
    g = lambda t: -row["depth_db"] * (1 - np.cos(np.pi * np.clip((t - row["fade_s"]) / (row["fade_e"] - row["fade_s"]), 0, 1))) / 2
    drop = g(s) - g(s + win)
    return 1 if drop >= 6 else 0 if drop < 2 else None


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
    rows, mels, parts = [], [], []
    for i, row in clips.iterrows():
        train = row["slot"] == "train"
        versions = [(0, audio_prep.load(row["path"], cfg))]
        if codec and train and row["origin"] != "youtube":
            versions.append((1, load_compressed(row["path"], cfg)))
        for c, y in versions:
            st = audio_prep.starts(y, cfg, TRAIN_HOP if train else cfg["judge_hop_sec"])
            # 지인·합성 v2 작아짐은 문장 끝에서 작아지므로 끝 조각만 '있음'(처음부터 작아지는 강한 판은 v1처럼 모든 조각, 긴 답변은 조각마다 계산)
            if (train and row["y"] == 1 and row["label"] == "energy" and row["origin"] in ("friend", "syn2")
                    and row["kind"] not in ("syn2_fade_strong", "syn2_long_fade")):
                st = st[-1:]
            span = row.get("span_s")
            if train and row["y"] == 1 and isinstance(span, str) and span:  # 표시한 떨림 구간(여러 개면 ;로 구분)을 담은 조각만 '있음'
                pairs = zip(span.split(";"), row["span_e"].split(";"))
                st = sorted({x for a, b in pairs for x in in_span(st, float(a), float(b), cfg["win_sec"])})
            for s in st:
                yw = fade_window_y(row, s, cfg["win_sec"]) if row["kind"] == "syn2_long_fade" else row["y"]
                if yw is None:
                    continue
                mel = audio_prep.logmel(y, s, cfg)
                if mel is not None:
                    mels.append(mel.astype(np.float16))
                    rows.append({"clip": i, "start_sec": s, "codec": c, "yw": yw})
        if len(mels) >= PART:
            flush(mels, parts, out)
        if i % 200 == 0:
            print(f"{i}/{len(clips)}", file=sys.stderr)
    flush(mels, parts, out)

    keep = ["file", "source", "origin", "kind", "label", "sentence", "group", "slot", "y"]
    windows = pd.DataFrame(rows).join(clips[keep], on="clip")
    windows["y"] = windows.pop("yw").astype(int)  # 조각 정답(긴 답변 작아짐판만 클립 정답과 다를 수 있다)
    save_parts(parts, len(rows), out, windows["y"].to_numpy(np.int8))
    windows.to_csv(out.with_name(out.name + "_windows.csv"), index=False, encoding="utf-8-sig")
    print("클립 수\n", pd.crosstab([clips["source"], clips["label"], clips["y"]], clips["slot"]))
    print("조각 수\n", pd.crosstab([windows["source"], windows["y"], windows["codec"]], windows["slot"]))
    print("조각이 하나도 없는 클립:", len(clips) - windows["clip"].nunique())


if __name__ == "__main__":
    build(pick_clips(), CFG, OUT, CODEC)
