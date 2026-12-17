"""[TV1] src/error_analysis.py on synthetic per-frame scores (no torch, no data needed)."""
import json

import numpy as np
import pytest
import pandas as pd

from src import error_analysis as E


def _toy():
    labels = {"Fighting001_x264": np.r_[np.zeros(20), np.ones(10), np.zeros(20)].astype(int),
              "Shoplifting001_x264": np.r_[np.zeros(40), np.ones(5), np.zeros(5)].astype(int),
              "Normal_Videos_001_x264": np.zeros(50, int),
              "Normal_Videos_002_x264": np.zeros(50, int)}
    cls = {"Fighting001_x264": "Fighting", "Shoplifting001_x264": "Shoplifting",
           "Normal_Videos_001_x264": "NormalVideos", "Normal_Videos_002_x264": "NormalVideos"}
    scores = {v: np.full(len(y), 0.1) for v, y in labels.items()}
    scores["Fighting001_x264"][22:30] = 0.9            # detected, 2 images after the event starts
    scores["Shoplifting001_x264"][10:15] = 0.9          # high score outside the event only -> missed
    scores["Normal_Videos_002_x264"][5:9] = 0.8          # 4 consecutive images -> false alarm
    scores["Normal_Videos_001_x264"][5:7] = 0.8          # 2 images -> below the 3-image alarm rule
    return scores, labels, cls


def test_video_outcomes():
    vt = E.video_table(*_toy(), thr=0.5, alarm_frames=3).set_index("video")
    assert vt.loc["Fighting001_x264", "outcome"] == "TP"
    assert vt.loc["Fighting001_x264", "delay_frames"] == 2
    assert vt.loc["Shoplifting001_x264", "outcome"] == "FN"
    assert vt.loc["Normal_Videos_002_x264", "outcome"] == "FP"
    assert vt.loc["Normal_Videos_001_x264", "outcome"] == "TN"
    assert vt.loc["Fighting001_x264", "video_auc"] == pytest.approx(0.9)     # 8 of 10 event images above every other image


def test_delay_ignores_alarms_between_two_events():
    y = np.r_[np.zeros(5), np.ones(3), np.zeros(5), np.ones(4)].astype(int)
    s = np.full(len(y), 0.1)
    s[10] = 0.9                                   # alarm in the gap -> not a detection of event 1
    s[15] = 0.9                                   # event 2 caught -> TP, but no delay for event 1
    vt = E.video_table({"Arson001_x264": s}, {"Arson001_x264": y}, {"Arson001_x264": "Arson"})
    assert vt.loc[0, "outcome"] == "TP" and np.isnan(vt.loc[0, "delay_frames"])
    s[6] = 0.9
    vt = E.video_table({"Arson001_x264": s}, {"Arson001_x264": y}, {"Arson001_x264": "Arson"})
    assert vt.loc[0, "delay_frames"] == 1


def test_class_summary_and_picks():
    vt = E.video_table(*_toy())
    cs = E.class_summary(vt)
    assert cs.loc["Fighting", "detected_pct"] == 100 and cs.loc["Shoplifting", "detected_pct"] == 0
    assert cs.loc["NormalVideos", "false_alarm_pct"] == 50
    picks = E.pick_examples(vt)
    assert {"Fighting001_x264", "Shoplifting001_x264", "Normal_Videos_002_x264"} <= set(picks)
    assert len(picks) == len(set(picks))


def test_per_class_table_reads_eval_json(tmp_path):
    for tag, auc in [("r2plus1d_18_cls", 0.7), ("mobilenet_gru_cls", 0.6), ("not_listed_cls", 0.9)]:
        (tmp_path / f"{tag}.json").write_text(json.dumps({"frame_auc": auc, "per_class_auc": {"Fighting": auc}}))
    (tmp_path / "r2plus1d_18_cls_fp32_bench.json").write_text(json.dumps({"fps": 100}))
    df = E.per_class_table(tables_dir=tmp_path)
    assert list(df.columns) == ["r2plus1d_18_cls", "mobilenet_gru_cls"]       # sorted by frame AUC, defaults only
    assert df.loc["Fighting", "r2plus1d_18_cls"] == 0.7 and pd.isna(df.loc["Abuse", "r2plus1d_18_cls"])
