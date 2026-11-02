"""지인 녹음의 자동 점검값과 그림을 만들어 직접 확인할 거리를 줄인다(소리 없이 눈으로 1차 확인 가능).
labels/friend_review.csv(240개 전부: 잡음·잘림·fade 음량 차이, 제외 칸)와 labels/friend_prolong_marks.csv(연장 구간 추정값, 고쳐 쓰는 칸)를 만들고,
outputs/friend_check/에 연장·fade 그림 묶음을 저장한다. 손으로 고친 표는 덮어쓰지 않는다.
"""
import librosa
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fetch_friend import MANIFEST, ROOT, SPLIT

SR, HOP = 16000, 160
FPS = SR / HOP  # 초당 프레임 수
REVIEW = ROOT / "labels" / "friend_review.csv"
MARKS = ROOT / "labels" / "friend_prolong_marks.csv"
FIG = ROOT / "outputs" / "friend_check"
FADE_MIN_DB = 6  # 앞뒤 차이가 이보다 작으면 들어서 확인
PER_SHEET = 12
plt.rcParams["font.family"] = "Malgun Gothic"


def frame_db(y):
    """프레임별 음량(dB)."""
    return 20 * np.log10(librosa.feature.rms(y=y, frame_length=400, hop_length=HOP)[0] + 1e-9)


def quality(y, db):
    """잘림 비율(%)과 말-잡음 차이(dB, 큰 프레임 95% 값 - 작은 프레임 10% 값)."""
    return round(100 * np.mean(np.abs(y) > 0.99), 2), round(np.percentile(db, 95) - np.percentile(db, 10), 1)


def fade_delta(db):
    """말소리 구간을 셋으로 나눠 앞 1/3과 뒤 1/3의 음절 크기(상위 10% dB) 차이(클수록 잘 작아짐)."""
    # 앞뒤 잡음·딸깍 소리를 말로 잡지 않도록 시작·끝은 가장 큰 소리 -20dB 안쪽, 비교는 쉬는 틈을 빼려고 상위 10%로
    idx = np.flatnonzero(db > db.max() - 20)
    third = (idx[-1] - idx[0]) // 3
    return round(np.percentile(db[idx[0]:idx[0] + third], 90) - np.percentile(db[idx[-1] - third:idx[-1] + 1], 90), 1)


def guess_prolong(y, db):
    """0.1초 떨어진 소리가 계속 비슷한 가장 긴 구간을 연장 추정으로 돌려준다(시작초, 끝초). 정확도가 낮아 힌트로만 쓴다."""
    lag, th, max_gap = 10, 60, 10  # 지인 240개로 맞춘 값: 0.6초 이상 추정이 연장 54%, 정상·에너지 7%(배경 잡음을 피하려고 큰 소리 -15dB 안쪽만)
    mf = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, n_fft=512, win_length=400, hop_length=HOP)[1:]
    n = min(mf.shape[1], len(db))
    ok = np.zeros(n, bool)
    ok[lag:] = (np.linalg.norm(mf[:, lag:n] - mf[:, :n - lag], axis=0) < th) & (db[lag:n] > db.max() - 15)
    best, start, last = (0, 0), None, 0
    for i in range(n + max_gap + 1):
        if i < n and ok[i]:
            start, last = (i if start is None else start), i
        elif start is not None and i - last > max_gap:
            best = max(best, (start - lag, last), key=lambda r: r[1] - r[0])
            start = None
    a, b = max(best[0], 0) / FPS, best[1] / FPS
    return round(a, 2), round(min(b, a + 3.0), 2)  # 학습 규칙상 한 구간은 3초 이하


def draw(rows, items, title, path):
    """한 장에 녹음 12개의 멜 그림을 그리고, 추정 구간은 주황색, fade는 음량 곡선을 덧그린다."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 2.1 * len(rows)))
    for ax, (_, r), (y, db, span) in zip(np.atleast_1d(axes), rows.iterrows(), items):
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=512, hop_length=HOP, n_mels=64, fmax=7000), ref=np.max)
        t = len(y) / SR
        ax.imshow(m, origin="lower", aspect="auto", extent=[0, t, 0, 64], cmap="magma", vmin=-70)
        if span:
            ax.axvspan(*span, color="orange", alpha=0.25)
            ax.axvline(span[0], color="orange"), ax.axvline(span[1], color="orange")
        else:
            ax.plot(np.arange(len(db)) / FPS, (db - db.max() + 60).clip(0) * 64 / 60, color="cyan", lw=1)
        ax.set_xticks(np.arange(0, t, 0.5)), ax.set_xticks(np.arange(0, t, 0.1), minor=True)
        ax.grid(axis="x", which="both", alpha=0.25), ax.set_yticks([])
        hint = r["script"].replace(r["stretch"], f"[{r['stretch']}]", 1) if isinstance(r["stretch"], str) else r["script"]
        ax.set_title(f"#{r['no']}  {r['kind']}  {hint}  ({r['split']})", loc="left", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    """점검값을 재서 두 표를 만들고(이미 있으면 그대로 둠), 그림 묶음을 저장한 뒤 확인할 개수를 출력한다."""
    df = pd.read_csv(MANIFEST).merge(pd.read_csv(SPLIT), on="sid")
    df.insert(0, "no", range(1, len(df) + 1))
    loaded, rec = [], []
    for _, r in df.iterrows():
        y, _ = librosa.load(ROOT / r["path"], sr=SR)
        db = frame_db(y)
        clip, snr = quality(y, db)
        span = guess_prolong(y, db) if r["label"] == "prolongation" else None
        rec.append({"clipped_pct": clip, "snr_db": snr,
                    "fade_delta_db": fade_delta(db) if r["kind"] == "fade" else None, "span": span})
        loaded.append((y, db, span))
    df = pd.concat([df, pd.DataFrame(rec)], axis=1)
    df["check"] = np.select(
        [df["clipped_pct"] > 0.1, df["snr_db"] < 20, df["fade_delta_db"].notna() & (df["fade_delta_db"] < FADE_MIN_DB)],
        ["잘림", "잡음", "덜 작아짐"], "")
    print("자동 점검에서 확인할 것:", df.loc[df["check"] != "", "check"].value_counts().to_dict())

    if not REVIEW.exists():
        cols = ["no", "path", "kind", "split", "script", "clipped_pct", "snr_db", "fade_delta_db", "check"]
        df[cols].assign(exclude="", note="").to_csv(REVIEW, index=False, encoding="utf-8-sig")
    pro = df[df["label"] == "prolongation"]
    if not MARKS.exists():
        pd.DataFrame({"no": pro["no"], "file": pro["path"], "duration_sec": pro["duration_sec"],
                      "start_sec": [s[0] for s in pro["span"]], "end_sec": [s[1] for s in pro["span"]],
                      "checked": "", "note": ""}).to_csv(MARKS, index=False, encoding="utf-8-sig")

    FIG.mkdir(parents=True, exist_ok=True)
    for name, part in [("prolong", pro), ("fade", df[df["kind"] == "fade"])]:
        for k in range(0, len(part), PER_SHEET):
            rows = part.iloc[k:k + PER_SHEET]
            draw(rows, [loaded[i] for i in rows.index], f"{name} {k // PER_SHEET + 1}",
                 FIG / f"{name}_{k // PER_SHEET + 1:02d}.png")
    print("그림:", FIG)


if __name__ == "__main__":
    main()
