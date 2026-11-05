"""유튜브에서 떨림 후보 구간을 찾는다: 검색어로 영상을 찾아 앞부분 소리만 받고, 음높이 잔물결이 센 5초 구간을 골라 잘라 둔다.
고른 구간은 review_tremor.py cand로 듣고 판정한다. 이미 데이터에 쓴 영상은 건너뛴다.
사용: python src/find_tremor_youtube.py
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "yt_tremor"
# 강의·팁 영상에는 떨리는 목소리가 없어서, 감정이 북받친 수상 소감·운동선수 인터뷰 위주로 찾는다
QUERIES = ["수상소감 눈물", "수상소감 울먹", "연기대상 수상소감 눈물", "연예대상 수상소감 울컥", "신인상 수상소감 떨리는",
           "가요대상 수상소감 울음", "금메달 인터뷰 눈물", "올림픽 인터뷰 울먹", "국가대표 인터뷰 울컥", "은퇴 기자회견 눈물"]
NOT_SPEECH = ["방법", "극복", "how to", "강의", "꿀팁", "해결", "스피치", "발성", "노래", "lyrics", "mv"]  # 제목에 있으면 강의·노래라 뺀다
PER_QUERY, HEAD_SEC, MAX_DUR = 8, 180, 1800  # 검색어당 영상 수, 받을 앞부분(초), 너무 긴 영상(방송 전체)은 뺀다
SR, HOP, SEG, PER_VIDEO, KEEP = 16000, 160, 5.0, 3, 90
YT = ["--js-runtimes", "node", "--no-update"]  # 요즘 유튜브는 JS 실행기가 있어야 소리 주소를 풀 수 있다


def search():
    """검색어마다 영상 id·제목을 모은다(이미 쓴 영상·이미 들어 본 후보 영상·너무 긴 영상·강의/노래는 뺀다)."""
    used = set(pd.read_csv(ROOT / "data" / "manifest.csv")["video"].dropna())
    heard = ROOT / "labels" / "tremor_youtube.csv"
    if heard.exists():
        used |= {Path(f).stem[:11] for f in pd.read_csv(heard, encoding="utf-8-sig")["file"]}  # 후보 파일 이름 앞 11자 = 영상 id
    rows = []
    for q in QUERIES:
        out = subprocess.run([sys.executable, "-m", "yt_dlp", *YT, "--flat-playlist", "--print", "%(id)s\t%(duration)s\t%(title)s",
                              f"ytsearch{PER_QUERY}:{q}"], capture_output=True, text=True, encoding="utf-8").stdout
        for line in out.splitlines():
            vid, dur, title = line.split("\t", 2)
            lecture = any(w in title.lower() for w in NOT_SPEECH)
            if vid not in used and not lecture and dur not in ("NA", "None") and float(dur) <= MAX_DUR:
                rows.append({"video": vid, "title": title, "query": q})
    return pd.DataFrame(rows).drop_duplicates("video")


def download(vid):
    """영상 앞부분 소리만 받아 16 kHz 모노 wav로 저장한다. 실패하면 None."""
    wav = OUT / "audio" / f"{vid}.wav"
    if not wav.exists():
        tmp = OUT / "audio" / f"{vid}.tmp"
        # 구간만 받기(--download-sections)는 유튜브가 403으로 막아서 통째로 받고 ffmpeg로 앞부분만 남긴다
        subprocess.run([sys.executable, "-m", "yt_dlp", "-q", *YT, "-f", "bestaudio", "-o", str(tmp),
                        f"https://www.youtube.com/watch?v={vid}"], capture_output=True)
        if not tmp.exists():
            return None
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-t", str(HEAD_SEC), "-ac", "1", "-ar", str(SR), str(wav)])
        tmp.unlink()
    return wav if wav.exists() else None


def segment_scores(wav):
    """5초 구간(2.5초 간격)마다 떨림 점수 = 0.25초보다 빠른 음높이 잔물결의 세기(유성음이 절반 넘는 구간만)."""
    y, _ = librosa.load(wav, sr=SR)
    f0, _, _ = librosa.pyin(y, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=HOP)
    s = pd.Series(12 * np.log2(f0 / np.nanmedian(f0)))
    inner = s.rolling(7, center=True).count() == 7  # 유성음 경계(음높이가 튀는 곳)는 뺀다
    res2 = (s - s.rolling(25, center=True, min_periods=5).mean()).where(inner) ** 2
    n, step = int(SEG * SR / HOP), int(SEG * SR / HOP / 2)
    out = []
    for i in range(0, max(1, len(s) - n), step):
        w = res2.iloc[i:i + n]
        if w.notna().mean() >= 0.5:
            out.append((round(i * HOP / SR, 2), float(w.mean())))
    return y, out


def candidates(row):
    """영상 하나에서 점수 높은 구간을 최대 2개(겹치지 않게) 잘라 저장하고 목록 줄을 돌려준다."""
    wav = OUT / "audio" / f"{row['video']}.wav"
    try:
        y, scores = segment_scores(wav)
    except Exception:  # 소리가 없거나 음높이를 못 재는 영상은 건너뛴다
        return []
    rows = []
    for start, sc in sorted(scores, key=lambda x: -x[1]):
        if len(rows) == PER_VIDEO:
            break
        if any(abs(start - r["start"]) < SEG for r in rows):
            continue
        f = OUT / "cand" / f"{row['video']}_{start:06.1f}.wav"
        sf.write(f, y[int(start * SR):int((start + SEG) * SR)], SR)
        rows.append({**row, "start": start, "score": round(sc, 3), "file": f"cand/{f.name}", "path": str(f),
                     "url": f"https://www.youtube.com/watch?v={row['video']}&t={int(start)}"})
    return rows


def main():
    """검색 → 소리 받기 → 구간 점수 → 상위 후보를 data/yt_tremor/candidates.csv로 저장."""
    for d in ("audio", "cand"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    vids = search()
    print(f"영상 {len(vids)}개 받는 중", flush=True)
    with ThreadPoolExecutor(4) as ex:
        ok = list(ex.map(download, vids["video"]))
    vids = vids[[w is not None for w in ok]]
    print(f"받은 영상 {len(vids)}개, 떨림 점수 계산 중", flush=True)
    with ProcessPoolExecutor(2) as ex:  # 4개면 다른 작업과 겹칠 때 메모리가 모자랐다
        rows = [r for rs in ex.map(candidates, vids.to_dict("records")) for r in rs]
    cand = pd.DataFrame(rows).sort_values("score", ascending=False).head(KEEP)
    cand.to_csv(OUT / "candidates.csv", index=False, encoding="utf-8-sig")
    print(f"후보 {len(cand)}개 → {OUT / 'candidates.csv'}")


if __name__ == "__main__":
    main()
