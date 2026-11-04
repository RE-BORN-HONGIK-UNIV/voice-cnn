"""에너지 모델의 학습 재료를 골라 3초 조각 로그-멜 배열로 바꿔 data/energy_<버전>.npz와 조각 목록 CSV로 저장한다.
v2는 지인 녹음(작아짐 = 있음, 정상·연장 = 아님)을 더하고 지인 시험지를 새 시험지로 쓴다. 사용: python src/build_energy_set.py [v1|v2]
재료는 17번, 손질은 18번 티켓을 따른다(점점 작아지는 목소리만, 조각마다 음량 맞추기). 자르기·저장은 build_tremor_set.build를 쓴다.
유튜브가 아닌 공부용 클립의 압축 흉내 판을 항상 더한다(19번 티켓에서 떨림에 효과가 있었다).
"""
import json
import sys

import pandas as pd

from build_prolongation_set import with_friend
from build_tremor_set import ROOT, build, table

CFG = json.loads((ROOT / "configs" / "energy.json").read_text(encoding="utf-8"))
VER = sys.argv[1] if len(sys.argv) > 1 else "v1"
OUT = ROOT / "data" / f"energy_{VER}"
SYN_KINDS = ["energy_fade_out", "normal_energy", "slow_normal", "prolongation", "tremor_v1"]
# 커지는 클립(en_10)과 들쭉날쭉한 긴 클립(en_30~40)은 v1에서 쓰지 않는다(17번 티켓)
LEFT_OUT = {"energy/en_10.wav", *(f"energy/en_{i}.wav" for i in range(30, 41))}


def pick_clips():
    """17번 티켓 규칙대로 에너지 모델에 쓸 클립을 골라 자리(slot)와 정답(y)을 붙인다."""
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
    clips["y"] = (clips["label"] == "energy").astype(int)
    assert clips["slot"].notna().all()
    return clips.reset_index(drop=True)


if __name__ == "__main__":
    build(pick_clips(), CFG, OUT, codec=True)
