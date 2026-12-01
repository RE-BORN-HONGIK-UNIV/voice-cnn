"""지인 녹음 확인 페이지를 내 컴퓨터에서 띄운다(python src/review_friend.py → 브라우저가 열림).
연장 120개는 구간을 끌어서 고치고 확인하며, 자동 점검에서 걸린 녹음은 통과·제외를 고른다.
고른 값은 누를 때마다 labels/friend_prolong_marks.csv와 labels/friend_review.csv에 바로 저장한다.
"""
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import librosa
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from check_friend import FIG, MARKS, REVIEW, ROOT, SR, frame_db
from fetch_friend import MANIFEST

PAGE = ROOT / "src" / "review_friend.html"
CLIP_FIG = FIG / "clip"
PORT = 8765


def tables():
    """두 확인 표를 읽는다(빈 칸은 빈 문자열)."""
    return (pd.read_csv(MARKS, encoding="utf-8-sig", dtype=str).fillna(""),
            pd.read_csv(REVIEW, encoding="utf-8-sig", dtype=str).fillna(""))


def items():
    """화면에 띄울 녹음 목록: 연장 전부 + 자동 점검에 걸린 나머지."""
    marks, review = tables()
    man = pd.read_csv(MANIFEST, dtype={"stretch": str}).fillna("")
    review = review.join(man[["duration_sec", "stretch"]].set_axis(review.index))
    m = marks.set_index("no")
    out = []
    for _, r in review.iterrows():
        pro = r["no"] in m.index
        if not pro and not r["check"]:
            continue
        mk = m.loc[r["no"]] if pro else {}
        out.append({"no": r["no"], "kind": r["kind"], "split": r["split"], "script": r["script"],
                    "stretch": r["stretch"], "check": r["check"], "fade_delta_db": r["fade_delta_db"],
                    "duration": float(r["duration_sec"]), "exclude": r["exclude"], "note": r["note"],
                    "prolong": pro, "start": mk.get("start_sec", ""), "end": mk.get("end_sec", ""),
                    "checked": mk.get("checked", "")})
    return out


def clip_png(no):
    """녹음 하나의 멜 그림(여백 없음, 가로 = 녹음 길이)을 만들어 캐시한다."""
    path = CLIP_FIG / f"{no}.png"
    if not path.exists():
        man = pd.read_csv(MANIFEST)
        y, _ = librosa.load(ROOT / man.loc[int(no) - 1, "path"], sr=SR)
        m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=512, hop_length=160, n_mels=80, fmax=7000), ref=np.max)
        db = frame_db(y)
        fig = plt.figure(figsize=(14, 3), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(m, origin="lower", aspect="auto", cmap="magma", vmin=-70, extent=[0, len(y) / SR, 0, 80])
        ax.plot(np.arange(len(db)) * 160 / SR, (db - db.max() + 60).clip(0) * 80 / 60, color="cyan", lw=0.8, alpha=0.6)
        ax.set_xlim(0, len(y) / SR), ax.axis("off")
        CLIP_FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path.read_bytes()


def save(d):
    """한 녹음의 확인 결과를 두 표에 저장한다."""
    marks, review = tables()
    i = review.index[review["no"] == d["no"]][0]
    review.loc[i, ["exclude", "note"]] = [d["exclude"], d["note"]]
    if "start" in d:  # 연장 화면에서 온 저장만 구간을 바꾼다
        j = marks.index[marks["no"] == d["no"]][0]
        s, e = float(d["start"]), float(d["end"])
        assert 0 <= s < e, d  # 끝이 시작보다 앞이면 저장하지 않는다
        marks.loc[j, ["start_sec", "end_sec", "checked", "note"]] = [f"{s:.2f}", f"{e:.2f}", d["checked"], d["note"]]
        marks.to_csv(MARKS, index=False, encoding="utf-8-sig")
    review.to_csv(REVIEW, index=False, encoding="utf-8-sig")


class Handler(BaseHTTPRequestHandler):
    """페이지·목록·소리·그림을 주고, 저장 요청을 받는다(내 컴퓨터 안에서만)."""

    def send(self, body, ctype, code=200):
        """응답 하나를 보낸다."""
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """페이지·목록·소리·그림 요청에 답한다."""
        p = self.path.split("?")[0]
        man = pd.read_csv(MANIFEST)
        if p == "/":
            self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif p == "/data":
            self.send(json.dumps(items(), ensure_ascii=False).encode(), "application/json")
        elif p.startswith("/audio/") and p[7:].isdigit() and 1 <= int(p[7:]) <= len(man):
            self.send((ROOT / man.loc[int(p[7:]) - 1, "path"]).read_bytes(), "audio/wav")
        elif p.startswith("/img/") and p[5:].isdigit() and 1 <= int(p[5:]) <= len(man):
            self.send(clip_png(p[5:]), "image/png")
        else:
            self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        """판정을 저장한다."""
        try:
            save(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send(b"ok", "text/plain")
        except Exception as e:  # 저장 실패는 화면에 알려서 다시 누르게 한다
            self.send(str(e).encode(), "text/plain", 400)

    def log_message(self, *args):
        """요청 기록을 화면에 찍지 않는다."""
        pass


if __name__ == "__main__":
    assert (pd.read_csv(MANIFEST).index + 1 == pd.read_csv(REVIEW)["no"]).all()  # 번호 = 목록 표 줄 순서
    url = f"http://127.0.0.1:{PORT}/"
    print("확인 페이지:", url, "(끄려면 Ctrl+C)")
    webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
