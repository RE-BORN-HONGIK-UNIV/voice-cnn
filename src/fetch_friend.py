"""지인 녹음(Supabase recordings 버킷)을 내려받아 16kHz 모노 WAV로 바꾸고 목록 표(data/friend_manifest.csv)를 만든다.
한 시도에 녹음 4개가 다 있는 것만 쓰고, 사람(sid) 단위로 약 30%를 새 시험지로 떼어 splits/split_friend_v2.csv에 고정한다.
비밀 키는 voice-cnn/.env의 SUPABASE_SECRET_KEY에서 읽는다. 이미 받은 파일은 다시 받지 않는다.
"""
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import soundfile as sf
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "friend_raw"
WAV = ROOT / "data" / "friend_wav"
MANIFEST = ROOT / "data" / "friend_manifest.csv"
SPLIT = ROOT / "splits" / "split_friend_v2.csv"
URL = "https://jvqzyangfsddrlcbfdqd.supabase.co/storage/v1"
BUCKET = "recordings"
SR = 16000
TEST_RATIO = 0.3
SEED = 42
# 녹음 종류 → 모델 라벨
MODEL_LABEL = {"normal": "normal", "fade": "energy",
               "prolong_front": "prolongation", "prolong_mid": "prolongation"}

load_dotenv(ROOT / ".env")
KEY = os.environ["SUPABASE_SECRET_KEY"]
HEAD = {"apikey": KEY, "Authorization": f"Bearer {KEY}"}


def list_dir(prefix):
    """버킷 안 한 폴더의 항목 이름 목록을 돌려준다."""
    r = requests.post(f"{URL}/object/list/{BUCKET}", headers=HEAD,
                      json={"prefix": prefix, "limit": 1000, "offset": 0})
    r.raise_for_status()
    items = r.json()
    assert len(items) < 1000, f"{prefix}: 1000개 넘음, 페이지 나누기 필요"
    return [i["name"] for i in items]


def download_all():
    """모든 sid 폴더의 파일을 data/friend_raw/<sid>/로 받는다."""
    for sid in list_dir(""):
        for name in list_dir(f"{sid}/"):
            out = RAW / sid / name
            if out.exists():
                continue
            r = requests.get(f"{URL}/object/{BUCKET}/{sid}/{name}", headers=HEAD)
            r.raise_for_status()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(r.content)


def to_wav(src, dst):
    """시간 표시가 깨진 webm도 되도록 소리만 꺼내 왼쪽 채널 16kHz 모노로 저장한다."""
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-af", "pan=mono|c0=c0",
                          "-f", "s16le", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, dtype=np.int16)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, audio, SR, subtype="PCM_16")
    return len(audio) / SR


def build_manifest():
    """받은 녹음과 json을 읽어 목록 표를 만들고, 4개가 다 있는 시도만 남긴다."""
    rows = []
    for audio in sorted(p for p in RAW.glob("*/*") if p.suffix != ".json"):
        attempt, mission, kind = audio.stem.split("_", 2)
        meta_path = audio.with_suffix(".json")
        if not meta_path.exists():
            # json만 올라가지 못한 녹음: 같은 시도의 다른 json에서 성별·기기·대본 세트를 빌린다(대본 문장은 빈칸)
            sibling = next(audio.parent.glob(f"{attempt}_*.json"), None)
            if sibling is None:
                continue
            meta = {**json.loads(sibling.read_text(encoding="utf-8")), "script": None}
        else:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        wav = WAV / audio.parent.name / f"{audio.stem}.wav"
        dur = sf.info(wav).duration if wav.exists() else to_wav(audio, wav)
        ua = meta.get("ua", "")
        rows.append({
            "sid": meta_path.parent.name, "attempt": int(attempt), "mission": int(mission),
            "kind": kind, "label": MODEL_LABEL[kind], "gender": meta.get("gender"),
            "device": "iphone" if "iPhone" in ua else "android" if "Android" in ua else "other",
            "agc": (meta.get("mic") or {}).get("autoGainControl"),
            "duration_sec": round(dur, 2), "script_set": meta.get("script_set"),
            "script": meta.get("script"), "stretch": meta.get("stretch"), "path": str(wav.relative_to(ROOT)),
        })
    df = pd.DataFrame(rows)
    full = df.groupby(["sid", "attempt"])["kind"].transform("nunique") == 4
    print(f"4개가 다 없는 시도에서 {(~full).sum()}개 제외")
    df = df[full].reset_index(drop=True)
    df.to_csv(MANIFEST, index=False, encoding="utf-8-sig")
    return df


def make_split(df):
    """성별마다 사람을 섞어 약 30%를 test, 나머지를 trainval로 정한다. 이미 있으면 그대로 쓴다."""
    if SPLIT.exists():
        return pd.read_csv(SPLIT)
    rng = random.Random(SEED)
    people = df.groupby("sid")["gender"].first()
    slots = {}
    for _, sids in people.groupby(people.fillna("unknown")):
        sids = sorted(sids.index)
        rng.shuffle(sids)
        n_test = round(len(sids) * TEST_RATIO)
        slots.update({s: "test" if i < n_test else "trainval" for i, s in enumerate(sids)})
    split = pd.DataFrame({"sid": list(slots), "split": list(slots.values())})
    split.to_csv(SPLIT, index=False)
    return split


def main():
    """내려받기 → 변환·목록 표 → 사람 단위 나누기 → 요약 출력."""
    download_all()
    df = build_manifest()
    df = df.merge(make_split(df), on="sid", how="left")
    assert df["split"].notna().all(), "나누기 표에 없는 새 사람이 있음: 표를 지우고 다시 만들지 정해야 함"
    assert not (df.groupby("sid")["split"].nunique() > 1).any()
    print(df.groupby("split")["sid"].nunique().rename("사람 수"))
    print(pd.crosstab(df["split"], df["label"], margins=True))
    print(pd.crosstab(df.drop_duplicates("sid")["split"], df.drop_duplicates("sid")["gender"]))
    print(pd.crosstab(df.drop_duplicates("sid")["device"], df.drop_duplicates("sid")["agc"]))
    print("너무 짧은 녹음(1초 미만):", (df["duration_sec"] < 1).sum())


if __name__ == "__main__":
    main()
