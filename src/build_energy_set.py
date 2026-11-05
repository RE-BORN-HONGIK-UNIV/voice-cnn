"""에너지 모델의 학습 재료를 골라 3초 조각 로그-멜 배열로 바꿔 data/energy_<버전>.npz와 조각 목록 CSV로 저장한다.
v2는 지인 녹음(작아짐 = 있음, 정상·연장 = 아님)을 더하고 지인 시험지를 새 시험지로 쓴다. 사용: python src/build_energy_set.py [v1|v2]
재료는 점점 작아지는 목소리만 쓰고, 조각마다 음량을 맞춘다. 자르기·저장은 build_tremor_set.build를 쓴다.
유튜브가 아닌 공부용 클립의 압축 흉내 판을 항상 더한다(떨림에서 효과가 있었다).
v2는 합성 v2 작아짐판이 Drive에 있으면 같은 목소리·문장의 보통·천천히·연장판과 한 세트로 공부용에 넣는다(얼마나 쓸지는 train.py가 고른다).
python src/build_energy_set.py v2 strong 은 말끝만 약하게 작아진 판 대신 처음부터 강하게 작아진 판(energy_strong)을 넣어 data/energy_v2_strong으로 저장한다.
"""
import json
import sys

import pandas as pd

from build_prolongation_set import SYN2, syn2_clips, with_friend
from build_tremor_set import ROOT, build, table

STRONG = "strong" in sys.argv
LONG = "long" in sys.argv  # 합성 v2 대신 3문장을 이어 붙인 긴 답변(energy_long)을 넣는다
FADE2 = SYN2.parent / ("energy_strong" if STRONG else "energy")
FADE_LONG = SYN2.parent / "energy_long"

CFG = json.loads((ROOT / "configs" / "energy.json").read_text(encoding="utf-8"))
VER = sys.argv[1] if len(sys.argv) > 1 else "v1"
OUT = ROOT / "data" / f"energy_{VER}{'_strong' if STRONG else ''}{'_long' if LONG else ''}"
SYN_KINDS = ["energy_fade_out", "normal_energy", "slow_normal", "prolongation", "tremor_v1"]
# 커지는 클립(en_10)과 들쭉날쭉한 긴 클립(en_30~40)은 v1에서 쓰지 않는다
LEFT_OUT = {"energy/en_10.wav", *(f"energy/en_{i}.wav" for i in range(30, 41))}


def pick_clips():
    """에너지 모델에 쓸 클립을 골라 자리(slot)와 정답(y)을 붙인다."""
    df, relisten = table()
    real, syn = df[df["source"] == "real"], df[df["source"] == "synthetic"]
    # 뺄 파일·효과음, 다시 듣기에서 '작아짐' 판정이 라벨과 어긋나거나 들쭉날쭉 유형인 클립은 뺀다.
    # '연장도 있음'·'떨림도 있음'은 그대로 쓴다.
    note = relisten["note"].fillna("")
    mismatch = note.str.contains("작아짐|들쑥날쑥|들쭉날쭉")
    bad = set(relisten.loc[(relisten["exclude"] == "O") | (note == "효과음") | mismatch, "file"]) | LEFT_OUT
    # 배경음 클립은 학습에 없으면 지름길을 배울 수 없으므로 검증용에만 남긴다(검증용 에너지가 2개뿐이라)
    music = set(relisten.loc[note == "배경음", "file"])
    real = real[~real["file"].isin(bad) & ~(real["file"].isin(music) & (real["slot"] != "val"))]
    syn = syn[syn["kind"].isin(SYN_KINDS) & ~syn["qc"].isin(["hold", "exclude"])]

    clips = pd.concat([real, syn])
    if VER == "v2":
        clips = with_friend(clips)
        if LONG:
            clips = pd.concat([clips, long_clips()])
        elif (FADE2 / "manifest.csv").exists():
            clips = pd.concat([clips, syn2_energy()])
    clips["y"] = (clips["label"] == "energy").astype(int)
    assert clips["slot"].notna().all()
    return clips.reset_index(drop=True)


def syn2_energy():
    """합성 v2 세트(보통·천천히·연장 = 아님)에 같은 목소리·문장의 작아짐판(있음)을 더한다. 연장 품질로 뺀 세트는 작아짐판도 뺀다."""
    s = syn2_clips()
    f = pd.read_csv(FADE2 / "manifest.csv", encoding="utf-8-sig")
    f["group"] = "syn2:" + f["voice_name"] + "__" + f["sentence_id"]
    f = f[f["group"].isin(s["group"])]
    return pd.concat([s, f.assign(file="syn2e/" + f["file"], path=f["file"].map(lambda x: str(FADE2 / "audio" / x)),
                                  source="synthetic", origin="syn2", kind="syn2_fade_strong" if STRONG else "syn2_fade", label="energy",
                                  sentence=f["sentence_id"], variant="", slot="train")])


def long_clips():
    """이어 붙인 긴 답변의 작아짐판·그대로판 짝을 공부용으로 붙인다. 조각 정답은 build가 작아짐 곡선으로 조각마다 매긴다."""
    m = pd.read_csv(FADE_LONG / "manifest.csv", encoding="utf-8-sig")
    pairs = [m.assign(file="syn2l/" + m["stem"] + f"__{k}.wav", path=m["stem"].map(lambda s, k=k: str(FADE_LONG / "audio" / f"{s}__{k}.wav")),
                      kind=f"syn2_long_{k}", label="energy" if k == "fade" else "normal") for k in ("fade", "flat")]
    return pd.concat(pairs).assign(source="synthetic", origin="syn2long", group=lambda d: "syn2long:" + d["stem"],
                                   sentence="", variant="", slot="train")


if __name__ == "__main__":
    build(pick_clips(), CFG, OUT, codec=True)
