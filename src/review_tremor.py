"""실제 떨림 클립을 다시 듣고 판정하는 페이지를 내 컴퓨터에서 띄운다(python src/review_tremor.py → 브라우저가 열림).
그림은 멜(위) + 음높이 곡선(아래)이고, 흰 점선은 컴퓨터가 추정한 떨림 구간이다. 판정과 구간은 누를 때마다 labels/tremor_relisten.csv에 저장한다.
python src/review_tremor.py cand 는 유튜브 떨림 후보(find_tremor_youtube.py 결과)를 같은 화면으로 판정해 labels/tremor_youtube.csv에 저장한다.
python src/review_tremor.py neg 는 유튜브 후보 중 '제외'한 조각을 다시 듣고 확실히 떨림이 아닌 것만 골라 labels/tremor_youtube_neg.csv에 저장한다
(같은 방송 소리 안에서 떨림/아님을 가르게 해서 "방송 녹음 = 떨림" 지름길을 막는 '아님' 재료).
"""
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import librosa
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_tremor_set import ROOT, table

MODE = sys.argv[1] if len(sys.argv) > 1 else "real"
CAND = MODE == "cand"
OUT = ROOT / "labels" / {"cand": "tremor_youtube.csv", "neg": "tremor_youtube_neg.csv"}.get(MODE, "tremor_relisten.csv")
FIG = ROOT / "outputs" / "tremor_check" / {"cand": "cand", "neg": "neg"}.get(MODE, "clip")
PAGE = ROOT / "src" / "review_tremor.html"
SR, HOP, PORT = 16000, 160, 8766
VERDICTS = ["떨림", "확실히 아님", "애매", "빼기"] if MODE == "neg" else ["떨림", "긴장만", "애매", "제외"]


def clips():
    """실제 떨림 클립 목록(파일·경로·자리·예전 메모). 후보 모드면 유튜브 후보 목록(메모 자리에 제목·주소)."""
    if MODE == "neg":
        c = pd.read_csv(ROOT / "data" / "yt_tremor" / "candidates.csv", encoding="utf-8-sig")
        heard = pd.read_csv(ROOT / "labels" / "tremor_youtube.csv", encoding="utf-8-sig", dtype=str).fillna("")
        x = heard[heard["verdict"] == "제외"]
        title = x["file"].map(dict(zip(c["file"], c["title"]))).fillna("")
        return x.assign(path=x["file"].map(lambda f: str(ROOT / "data" / "yt_tremor" / f)), slot="유튜브 아님 후보",
                        old_note=title + " · 처음 메모: " + x["note"]).reset_index(drop=True)
    if CAND:
        c = pd.read_csv(ROOT / "data" / "yt_tremor" / "candidates.csv", encoding="utf-8-sig")
        return c.assign(slot="유튜브 후보", old_note=c["title"] + " · " + c["url"])
    df, relisten = table()
    t = df[(df["source"] == "real") & (df["label"] == "tremor")].reset_index(drop=True)
    old = relisten.set_index("file")["note"].fillna("")
    return t.assign(old_note=t["file"].map(old).fillna(""))


def results():
    """판정 표를 읽는다. 없거나 목록에 새 클립이 생겼으면(유튜브 후보를 다시 찾은 경우) 빈 줄을 더한다. 예전 판정은 그대로 둔다."""
    old = pd.read_csv(OUT, encoding="utf-8-sig", dtype=str).fillna("") if OUT.exists() else pd.DataFrame(columns=["file"])
    new = clips()["file"][~clips()["file"].isin(old["file"])]
    if len(new) or not OUT.exists():
        empty = pd.DataFrame({"file": new, "verdict": "", "start_sec": "", "end_sec": "", "note": ""})
        pd.concat([old, empty]).fillna("").to_csv(OUT, index=False, encoding="utf-8-sig")
    return pd.read_csv(OUT, encoding="utf-8-sig", dtype=str).fillna("")


def tremor_guess(st):
    """음높이(반음)에서 0.25초보다 느린 억양을 빼고 남은 잔물결이 가장 센 구간(초)을 찾는다. 힌트용이다."""
    s = pd.Series(st)
    inner = s.rolling(7, center=True).count() == 7  # 유성음 경계(음높이 측정이 튀는 곳)는 뺀다
    res = (s - s.rolling(25, center=True, min_periods=5).mean()).where(inner)
    power = res.pow(2).rolling(50, center=True, min_periods=25).mean()  # 0.5초, 절반 이상 유성음
    if power.notna().sum() == 0:
        return None
    on = power >= 0.5 * power.max()
    i = j = int(power.idxmax())
    while i > 0 and on[i - 1]:
        i -= 1
    while j < len(on) - 1 and on[j + 1]:
        j += 1
    pad = 25  # 잔물결 창(0.5초)의 반만큼 넓힌다
    return [round(max(0, i - pad) * HOP / SR, 2), round(min(len(s), j + pad) * HOP / SR, 2)]


def analyze(i):
    """클립 하나의 그림(여백 없음, 가로 = 녹음 길이)과 추정 구간을 만들어 캐시한다."""
    png, js = FIG / f"{i}.png", FIG / f"{i}.json"
    if not js.exists():
        y, _ = librosa.load(clips().loc[i, "path"], sr=SR)
        dur = len(y) / SR
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=512, hop_length=HOP, n_mels=80, fmax=7000), ref=np.max)
        f0, _, _ = librosa.pyin(y, fmin=60, fmax=500, sr=SR, frame_length=1024, hop_length=HOP)
        st = 12 * np.log2(f0 / np.nanmedian(f0))
        fig = plt.figure(figsize=(14, 4.5), dpi=100)
        a, b = fig.add_axes([0, 0.4, 1, 0.6]), fig.add_axes([0, 0, 1, 0.4])
        a.imshow(m, origin="lower", aspect="auto", cmap="magma", vmin=-70, extent=[0, dur, 0, 80])
        b.plot(np.arange(len(st)) * HOP / SR, st, color="tab:blue", lw=1.3)
        for h in (-3, 0, 3):
            b.axhline(h, color="gray", lw=0.5 if h else 0.8, ls=":" if h else "-")
        for ax in (a, b):
            ax.set_xlim(0, dur), ax.axis("off")
        b.set_ylim(-6, 6)
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(png)
        plt.close(fig)
        js.write_text(json.dumps({"dur": dur, "guess": tremor_guess(st)}), encoding="utf-8")
    return png.read_bytes(), json.loads(js.read_text(encoding="utf-8"))


def save(d):
    """클립 하나의 판정·구간·메모를 저장한다."""
    assert d["verdict"] in VERDICTS + [""], d
    s, e = d["start"], d["end"]  # 구간이 여러 개면 "1.0;3.2"처럼 ;로 잇는다
    assert s.count(";") == e.count(";"), d
    assert (s == e == "") or all(0 <= float(a) < float(b) for a, b in zip(s.split(";"), e.split(";"))), d
    r = results()
    r.loc[r["file"] == d["file"], ["verdict", "start_sec", "end_sec", "note"]] = [d["verdict"], s, e, d["note"]]
    r.to_csv(OUT, index=False, encoding="utf-8-sig")


class Handler(BaseHTTPRequestHandler):
    """페이지·목록·소리·그림을 주고, 저장 요청을 받는다(내 컴퓨터 안에서만)."""

    def send(self, body, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p, c = self.path.split("?")[0], clips()
        idx = p.rsplit("/", 1)[-1]
        ok = idx.isdigit() and int(idx) < len(c)
        if p == "/":
            page = PAGE.read_text(encoding="utf-8").replace('const V = ["떨림", "긴장만", "애매", "제외"];', f"const V = {json.dumps(VERDICTS, ensure_ascii=False)};")
            self.send(page.encode(), "text/html; charset=utf-8")
        elif p == "/data":
            r = results().set_index("file")
            data = []
            for i, x in c.iterrows():
                data.append({"i": i, "file": x["file"], "slot": x["slot"], "old_note": x["old_note"], **analyze(i)[1],
                             "verdict": r.loc[x["file"], "verdict"], "start": r.loc[x["file"], "start_sec"],
                             "end": r.loc[x["file"], "end_sec"], "note": r.loc[x["file"], "note"]})
            self.send(json.dumps(data, ensure_ascii=False).encode(), "application/json")
        elif p.startswith("/audio/") and ok:
            self.send(open(c.loc[int(idx), "path"], "rb").read(), "audio/wav")
        elif p.startswith("/img/") and ok:
            self.send(analyze(int(idx))[0], "image/png")
        else:
            self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        try:
            save(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send(b"ok", "text/plain")
        except Exception as e:  # 저장 실패는 화면에 알려서 다시 누르게 한다
            self.send(str(e).encode(), "text/plain", 400)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}/"
    print("떨림 확인 페이지:", url, "(끄려면 Ctrl+C)")
    webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
