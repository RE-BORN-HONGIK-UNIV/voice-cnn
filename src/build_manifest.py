"""실제·합성 음성 파일을 한 줄씩 담은 전체 목록 표(data/manifest.csv)를 만든다.
실제 음성은 voice_data_v2.xlsx, 합성 음성은 synthetic_v1 메타데이터·QC 기록에서 정보를 가져온다.
길이와 샘플레이트는 파일 머리말에서 직접 읽는다.
"""
import re
from pathlib import Path

import pandas as pd
import soundfile as sf

REAL_DIR = Path(r"C:\Users\seoyn\Documents\Reborn_Project_V2\01_Dataset_Raw")
REAL_XLSX = REAL_DIR.parent / "voice_data_v2.xlsx"
SYN_DIR = Path(r"G:\내 드라이브\tts_dataset\synthetic_v1")
OUT = Path(__file__).resolve().parent.parent / "data" / "manifest.csv"

# 합성 폴더 이름 → 라벨
SYN_LABEL = {
    "normal_energy": "normal",
    "slow_normal": "normal",
    "prolongation": "prolongation",
    "tremor_v1": "tremor",
    "world_resynth_normal": "normal",  # 떨림 모델의 WORLD 지름길 끊기용
    "energy_fade_in": "energy",
    "energy_fade_out": "energy",
}
# 합성 폴더별 청취 QC 상태 (tts-dataset/docs/experiment_log.md 기준, 2026-10-10)
SYN_LISTEN = {"normal_energy": "청취 완료", "prolongation": "청취 완료"}


def video_id(url):
    """유튜브 주소에서 영상 ID 11자리를 뽑는다."""
    m = re.search(r"(?:v=|youtu\.be/|live/)([\w-]{11})", str(url))
    return m.group(1) if m else ""


def key(name):
    """엑셀 sample_id와 파일 이름을 맞추려고 대소문자와 -/_ 차이를 없앤다."""
    return str(name).lower().replace("-", "_")


def real_rows():
    """실제 음성 파일마다 한 줄을 만든다."""
    sheets = pd.concat(pd.read_excel(REAL_XLSX, sheet_name=None).values())
    info = sheets.set_index(sheets["sample_id"].map(key))
    rows = []
    for wav in sorted(REAL_DIR.glob("*/*.wav")):
        r = info.loc[key(wav.stem)] if key(wav.stem) in info.index else None
        origin = "youtube" if r is not None and pd.notna(r["video_url"]) else wav.stem.split("_")[0]
        # 다시 듣기 결과 Korean·kaggle은 전부 합성 음성이었다(2026-10-17)
        reason = {"counsel": "전화 음질", "Korean": "합성 음성", "kaggle": "합성 음성"}.get(origin, "")
        rows.append({
            "path": str(wav), "label": wav.parent.name, "kind": wav.parent.name,
            "source": "real", "origin": origin,
            # 엑셀에 없는 파일(friend 등)은 출처 하나가 화자 한 명이다
            "speaker": r["speaker_id"] if r is not None else origin,
            "video": video_id(r["video_url"]) if r is not None else "",
            "sentence": "",
            "memo": r["memo"] if r is not None and pd.notna(r["memo"]) else "",
            "qc": "", "qc_note": "다시 듣기 전" if r is not None else "엑셀에 없음",
            "exclude": bool(reason), "exclude_reason": reason,
        })
    return rows


def syn_qc():
    """합성 파일 이름 → (qc, qc_note, 제외 사유) 사전을 QC 기록들로 만든다."""
    md, qc = SYN_DIR / "metadata", {}
    for r in pd.read_csv(md / "normal_qc.csv").itertuples():
        qc[r.filename] = (r.status.lower(), "", "")
    for r in pd.read_csv(SYN_DIR / "qc" / "prolongation_v1_technical_qc.csv").itertuples():
        # REVIEW 23개는 clipping 정밀 검사에서 모두 PASS
        qc[r.filename] = ("pass", "", "")
    for r in pd.read_csv(md / "slow_normal_v1_qc_report.csv").itertuples():
        qc[r.output_filename] = (r.status.lower(), "", "")
    for r in pd.read_csv(md / "slow_normal_v1_listening_qc_review_log.csv").itertuples():
        qc[r.output_filename] = (r.final_judgment, r.review_reason, "")
    for r in pd.read_csv(md / "tremor_v1_qc_v2.csv").itertuples():
        qc[r.output_filename] = ("review" if r.soft_flag else "pass", r.flags if pd.notna(r.flags) else "", "")
    for r in pd.read_csv(md / "tremor_v1_manual_review.csv").itertuples():
        if r.decision == "exclude":
            qc[r.output_filename] = ("exclude", r.review_reason, r.manual_observation)
    for r in pd.read_csv(md / "fade_qc_pairs.csv").itertuples():
        qc[r.variant_filename] = (r.status, r.issues if pd.notna(r.issues) else "", "")
    # S028/sent_01은 원본 교정 후 파생본 재생성·청취 통과로 보류 해제 (2026-10-10)
    for name in list(qc):
        if name.startswith("spkS028__sent_01__"):
            qc[name] = ("pass", "원본 교정 후 재생성", "")
    return qc


def syn_rows():
    """합성 음성 파일마다 한 줄을 만든다."""
    qc, rows = syn_qc(), []
    for kind, label in SYN_LABEL.items():
        for wav in sorted((SYN_DIR / "audio" / kind).glob("*.wav")):
            spk, sent = wav.stem.split("__")[:2]
            status, note, reason = qc.get(wav.name, ("", "QC 기록 없음", ""))
            listen = SYN_LISTEN.get(kind, "청취 미완")
            rows.append({
                "path": str(wav), "label": label, "kind": kind,
                "source": "synthetic", "origin": "tts",
                "speaker": spk.removeprefix("spk"), "video": "", "sentence": sent, "memo": "",
                "qc": status, "qc_note": "; ".join(x for x in [listen, note] if x),
                "exclude": bool(reason), "exclude_reason": reason,
            })
    return rows


def main():
    """표를 만들고 길이·샘플레이트를 채운 뒤 저장하고 요약을 출력한다."""
    df = pd.DataFrame(real_rows() + syn_rows())
    heads = [sf.info(p) for p in df["path"]]
    df.insert(9, "duration_sec", [round(h.duration, 3) for h in heads])
    df.insert(10, "sample_rate", [h.samplerate for h in heads])
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"저장: {OUT} ({len(df)}행)")


if __name__ == "__main__":
    main()
