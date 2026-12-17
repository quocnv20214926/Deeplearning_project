"""[Owner: TV4] UI: choose source (upload/webcam/RTSP), model and threshold;
show video + real-time score chart + event table.
    streamlit run app/streamlit_app.py
"""

import json
import math
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from streamlit_webrtc import WebRtcMode, create_video_source_track, webrtc_streamer

from app.alerts import EventRecorder, browser_compatible_clip_path, list_recent_events
from app.inference import SlidingWindowInference
from app.live_video import LiveVideoProcessor
from app.video_source import VideoSource
from src.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
MODEL_OPTIONS = {
    "M1 R(2+1)D-18": ("m1_r2plus1d.yaml", "r2plus1d_18"),
    "M2 I3D-R50": ("m2_i3d.yaml", "i3d_r50"),
    "M3 Swin3D-T": ("m3_swin3d.yaml", "swin3d_t"),
    "M4 X3D-S": ("m4_x3d.yaml", "x3d_s"),
    "B0 MobileNet-GRU": ("b0_mobilenet_gru.yaml", "mobilenet_gru"),
}
THRESHOLD_REPORT_PATH = ROOT / "results" / "tables" / "thresholds.json"
DEFAULT_ALERT_SETTINGS = {
    "threshold": 0.5,
    "smooth_window": 1,
    "trigger_count": 3,
    "clear_count": 3,
    "low_margin": 0.1,
    "cooldown_seconds": 5.0,
}
MAX_SCORE_HISTORY = 1000

st.set_page_config(page_title="CCTV Anomaly Detection", layout="wide")
st.title("Surveillance Camera Anomaly Detection")
st.write("AI-powered video anomaly detection system")

for key, initial in (
    ("video_source", None),
    ("temp_video_path", None),
    ("inference", None),
    ("score_rows", []),
    ("inference_error", None),
    ("last_frame_index", -1),
    ("active_source_type", None),
    ("live_video_processor", None),
    ("event_recorder", None),
    ("selected_event_media", None),
    ("hidden_event_ids", set()),
    ("uploaded_input_finished", False),
    ("source_generation", 0),
    ("config_notice", None),
    ("recommended_settings", None),
    ("recommendation_error", None),
    ("recommendation_model_label", None),
):
    if key not in st.session_state:
        st.session_state[key] = initial


def append_score(row):
    rows = st.session_state.score_rows
    rows.append(row)
    if len(rows) > MAX_SCORE_HISTORY:
        del rows[:-MAX_SCORE_HISTORY]


def stop_video():
    video = st.session_state.video_source
    if video is not None and not video.stop():
        return False

    processor = st.session_state.live_video_processor
    if processor is not None:
        processor.stop()
    recorder = st.session_state.event_recorder
    if recorder is not None and not recorder.close():
        return False

    temp_path = st.session_state.temp_video_path
    if temp_path:
        Path(temp_path).unlink(missing_ok=True)

    st.session_state.video_source = None
    st.session_state.temp_video_path = None
    st.session_state.inference = None
    st.session_state.score_rows = []
    st.session_state.inference_error = None
    st.session_state.last_frame_index = -1
    st.session_state.active_source_type = None
    st.session_state.live_video_processor = None
    st.session_state.event_recorder = None
    st.session_state.uploaded_input_finished = False
    st.session_state.source_generation += 1
    return True


def on_source_type_change():
    was_monitoring = st.session_state.video_source is not None
    if stop_video():
        if was_monitoring:
            st.session_state.config_notice = (
                "Input type changed; monitoring stopped. Start again to use the new source."
            )
    else:
        st.session_state.config_notice = (
            "The video reader is still stopping. Try changing the input again shortly."
        )

    if st.session_state.get("source_type") != "Upload Video":
        st.session_state.pop("uploaded_video", None)


def on_inference_config_change():
    if st.session_state.video_source is not None:
        if stop_video():
            st.session_state.config_notice = (
                "Inference settings changed; monitoring stopped. Start again to apply them."
            )
        else:
            st.session_state.config_notice = (
                "The video reader is still stopping. Try changing the settings again shortly."
            )


def load_model_recommendation(model_tag):
    try:
        with THRESHOLD_REPORT_PATH.open(encoding="utf-8") as report_file:
            reports = json.load(report_file)
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Could not load selector recommendations: {exc}"

    report = reports.get(model_tag) if isinstance(reports, dict) else None
    if not isinstance(report, dict):
        return (
            None,
            f"No selector recommendation found for {model_tag} "
            f"in {THRESHOLD_REPORT_PATH}",
        )
    if report.get("calibration_split") != "val":
        return (
            None,
            f"Selector recommendation for {model_tag} is not calibrated "
            "on validation data",
        )

    recommendation = report.get("recommended_for_app")
    hysteresis = report.get("hysteresis")
    if not isinstance(recommendation, dict) or not isinstance(hysteresis, dict):
        return (
            None,
            f"Selector report for {model_tag} is missing app or hysteresis settings",
        )

    try:
        threshold = float(recommendation["threshold"])
        smooth_window = int(recommendation["smooth_window"])
        settings = {
            "threshold": threshold,
            "smooth_window": smooth_window,
            "trigger_count": int(
                recommendation.get(
                    "trigger_count", hysteresis.get("trigger_count", 3)
                )
            ),
            "clear_count": int(
                recommendation.get("clear_count", hysteresis.get("clear_count", 3))
            ),
            "low_margin": float(
                recommendation.get("low_margin", hysteresis.get("low_margin", 0.1))
            ),
            "cooldown_seconds": float(hysteresis.get("cooldown_seconds", 5.0)),
        }
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"Invalid selector settings for {model_tag}: {exc}"

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        return None, f"Selector threshold for {model_tag} must be between 0 and 1"
    if not 1 <= smooth_window <= 10:
        return (
            None,
            f"Selector smoothing window for {model_tag} must be between 1 and 10",
        )
    if settings["trigger_count"] < 1 or settings["clear_count"] < 1:
        return (
            None,
            f"Selector trigger and clear counts for {model_tag} must be positive",
        )
    if (
        not math.isfinite(settings["low_margin"])
        or not 0 <= settings["low_margin"] <= 1
    ):
        return None, f"Selector low margin for {model_tag} must be between 0 and 1"
    if (
        not math.isfinite(settings["cooldown_seconds"])
        or settings["cooldown_seconds"] < 0
    ):
        return None, f"Selector cooldown for {model_tag} must be non-negative"
    return settings, None


def apply_model_recommendation(model_label):
    _, model_name = MODEL_OPTIONS[model_label]
    settings, error = load_model_recommendation(f"{model_name}_mil")
    st.session_state.recommended_settings = settings
    st.session_state.recommendation_error = error
    defaults = settings or DEFAULT_ALERT_SETTINGS
    st.session_state.threshold = defaults["threshold"]
    st.session_state.smooth_window = defaults["smooth_window"]
    st.session_state.recommendation_model_label = model_label


def on_model_change():
    on_inference_config_change()
    apply_model_recommendation(st.session_state.model_label)


def on_threshold_change():
    recorder = st.session_state.event_recorder
    if recorder is not None:
        recorder.set_threshold(st.session_state.threshold)


if st.session_state.recommendation_model_label is None:
    apply_model_recommendation(
        st.session_state.get("model_label", next(iter(MODEL_OPTIONS)))
    )


st.sidebar.header("Video Input")
source_type = st.sidebar.selectbox(
    "Select input type",
    ["Upload Video", "Webcam", "RTSP"],
    key="source_type",
    on_change=on_source_type_change,
)

uploaded_file = None
rtsp_url = ""
if source_type == "Upload Video":
    uploaded_file = st.sidebar.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov", "mkv"],
        key="uploaded_video",
    )
elif source_type == "Webcam":
    st.sidebar.write("Using the default webcam (camera 0)")
else:
    rtsp_url = st.sidebar.text_input("RTSP URL", key="rtsp_url")

model_label = st.sidebar.selectbox(
    "Model",
    list(MODEL_OPTIONS),
    key="model_label",
    on_change=on_model_change,
)
device_options = {"CPU": "cpu"}
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name()
    device_options[f"GPU: {gpu_name}"] = "cuda"
default_device = next(
    (label for label, value in device_options.items() if value == "cuda"), "CPU"
)
selected_device = st.sidebar.selectbox(
    "Inference device",
    list(device_options),
    index=list(device_options).index(default_device),
    key="device_choice",
    on_change=on_inference_config_change,
)
device = device_options[selected_device]
threshold = st.sidebar.slider(
    "Alert threshold",
    min_value=0.0,
    max_value=1.0,
    value=st.session_state.threshold,
    step=0.000001,
    key="threshold",
    on_change=on_threshold_change,
)
smooth_window = st.sidebar.slider(
    "Score smoothing window",
    min_value=1,
    max_value=10,
    value=st.session_state.smooth_window,
    key="smooth_window",
    on_change=on_inference_config_change,
)

config_name, model_name = MODEL_OPTIONS[model_label]
checkpoint_path = ROOT / "weights" / f"{model_name}_mil.pt"
st.sidebar.caption(f"Using: {device}")
recommended_settings = st.session_state.recommended_settings
if recommended_settings is None:
    st.sidebar.warning(st.session_state.recommendation_error)
else:
    st.sidebar.caption(
        "Recommended threshold: "
        f"{recommended_settings['threshold']:.6f} | "
        "Recommended smoothing window: "
        f"{recommended_settings['smooth_window']}"
    )
if not checkpoint_path.is_file():
    st.sidebar.warning(f"Checkpoint not found: {checkpoint_path}")

current_video = st.session_state.video_source
start_disabled = (
    current_video is not None
    or not checkpoint_path.is_file()
    or (source_type == "Upload Video" and uploaded_file is None)
)
start_button = st.sidebar.button(
    "Start Monitoring",
    disabled=start_disabled,
    width="stretch",
)
stop_button = st.sidebar.button(
    "Stop Monitoring",
    disabled=current_video is None,
    width="stretch",
)

if st.session_state.config_notice:
    st.sidebar.info(st.session_state.config_notice)
    st.session_state.config_notice = None

if start_button:
    source = None
    temp_path = None
    video = None
    live_processor = None
    event_recorder = None
    try:
        if source_type == "Upload Video":
            if uploaded_file is None:
                st.sidebar.error("Please upload a video first.")
            else:
                suffix = Path(uploaded_file.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name
                source = temp_path
        elif source_type == "Webcam":
            source = 0
        elif rtsp_url.strip():
            source = rtsp_url.strip()
        else:
            st.sidebar.error("Please enter an RTSP URL.")

        if source is not None:
            with st.spinner("Loading model and opening video source..."):
                cfg = load_config(ROOT / "configs" / config_name)
                inference = SlidingWindowInference(
                    cfg,
                    checkpoint_path,
                    mode="mil",
                    device=device,
                    smooth_window=smooth_window,
                )
                video = VideoSource(source).start()
                score_interval = (
                    inference.frame_step
                    * inference.stride
                    / video.fps
                )
                pre_event_seconds = 0.0
                buffer_seconds = 5.0 + (smooth_window + 2) * score_interval
                event_recorder = EventRecorder(
                    output_dir=ROOT / "results" / "events",
                    db_path=ROOT / "results" / "events.db",
                    fps=video.fps,
                    threshold=threshold,
                    pre_seconds=pre_event_seconds,
                    buffer_seconds=buffer_seconds,
                    cooldown_seconds=(
                        recommended_settings["cooldown_seconds"]
                        if recommended_settings is not None
                        else DEFAULT_ALERT_SETTINGS["cooldown_seconds"]
                    ),
                    trigger_count=(
                        recommended_settings["trigger_count"]
                        if recommended_settings is not None
                        else DEFAULT_ALERT_SETTINGS["trigger_count"]
                    ),
                    clear_count=(
                        recommended_settings["clear_count"]
                        if recommended_settings is not None
                        else DEFAULT_ALERT_SETTINGS["clear_count"]
                    ),
                    low_margin=(
                        recommended_settings["low_margin"]
                        if recommended_settings is not None
                        else DEFAULT_ALERT_SETTINGS["low_margin"]
                    ),
                    realtime_cooldown=source_type in {"Webcam", "RTSP"},
                    source_path=(
                        source if source_type == "Upload Video" else None
                    ),
                )

            st.session_state.video_source = video
            st.session_state.temp_video_path = temp_path
            st.session_state.inference = inference
            st.session_state.score_rows = []
            st.session_state.inference_error = None
            st.session_state.last_frame_index = -1
            st.session_state.uploaded_input_finished = False
            st.session_state.active_source_type = source_type
            live_processor = (
                LiveVideoProcessor(video, inference, alerts=event_recorder)
                if source_type in {"Webcam", "RTSP"}
                else None
            )
            st.session_state.live_video_processor = live_processor
            st.session_state.event_recorder = event_recorder
            st.session_state.event_buffer_seconds = buffer_seconds
            st.session_state.config_notice = None
            st.rerun()
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        if live_processor is not None:
            live_processor.stop()
        if event_recorder is not None:
            event_recorder.close()
        if video is not None:
            video.stop()
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)
        st.sidebar.error(f"Cannot start monitoring: {exc}")

if stop_button:
    if stop_video():
        st.rerun()
    else:
        st.sidebar.warning("The video reader is still stopping. Try again shortly.")


st.subheader("Video Monitoring")
video_column, info_column = st.columns([2, 1])

with video_column:
    st.subheader("Live Video")
    if source_type == "Upload Video" and uploaded_file is not None:
        # Autoplay (muted) while the uploaded file is being analysed, so the preview runs alongside the
        # score chart instead of waiting for a manual click on Play.
        monitoring_upload = (
            st.session_state.video_source is not None
            and st.session_state.active_source_type == "Upload Video"
        )
        st.video(
            uploaded_file.getvalue(),
            autoplay=monitoring_upload,
            muted=monitoring_upload,
        )
    elif (
        source_type in {"Webcam", "RTSP"}
        and st.session_state.video_source is not None
        and st.session_state.live_video_processor is not None
    ):
        live_processor = st.session_state.live_video_processor
        source_track = create_video_source_track(
            callback=live_processor.next_frame,
            key=f"live-source-{st.session_state.source_generation}",
            fps=30,
        )
        webrtc_streamer(
            key=f"live-preview-{st.session_state.source_generation}",
            mode=WebRtcMode.RECVONLY,
            source_video_track=source_track,
            desired_playing_state=True,
            media_stream_constraints={"video": True, "audio": False},
            media_toggle_controls=False,
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
        )
    else:
        st.info("Select a video source and start monitoring.")

info_placeholder = info_column.empty()
scores_placeholder = st.empty()
events_placeholder = st.empty()


def process_uploaded_frames(video):
    inference = st.session_state.inference
    event_recorder = st.session_state.event_recorder
    for frame_number in range(64):
        success, frame, frame_index, timestamp = video.read_with_metadata(
            timeout=0.01 if frame_number == 0 else 0
        )
        if not success:
            break
        if frame_index is None:
            frame_index = st.session_state.get("last_frame_index", -1) + 1
            timestamp = frame_index / video.fps
        st.session_state.last_frame_index = frame_index
        if event_recorder is not None:
            event_recorder.add_frame(frame, timestamp, frame_index)
        if inference is not None and st.session_state.inference_error is None:
            try:
                row = inference.process_frame(frame, frame_index, timestamp)
            except (RuntimeError, ValueError) as exc:
                st.session_state.inference_error = str(exc)
            else:
                if row is not None:
                    append_score(row)
                    if event_recorder is not None:
                        event_recorder.add_score(row)
    if (
        video.is_ended()
        and video.frames.empty()
        and not st.session_state.uploaded_input_finished
    ):
        if inference is not None and st.session_state.inference_error is None:
            for row in inference.flush():
                append_score(row)
                if event_recorder is not None:
                    event_recorder.add_score(row)
        if event_recorder is not None:
            last_timestamp = max(0, st.session_state.last_frame_index) / video.fps
            event_recorder.finish_input(last_timestamp)
        st.session_state.uploaded_input_finished = True


def drain_live_scores():
    processor = st.session_state.live_video_processor
    if processor is None:
        return
    for row in processor.drain_scores():
        append_score(row)
    processor_error = processor.get_error()
    if processor_error:
        st.session_state.inference_error = processor_error


@st.fragment(run_every=0.5)
def display_monitoring():
    video = st.session_state.video_source
    if video is not None:
        if st.session_state.active_source_type == "Upload Video":
            process_uploaded_frames(video)
        else:
            drain_live_scores()

    rows = st.session_state.score_rows
    score_frame = pd.DataFrame(rows)
    latest = rows[-1] if rows else None

    with info_placeholder.container():
        st.subheader("Detection Status")
        if video is None:
            st.warning("No video source connected")
        elif video.error:
            st.error("Video source error")
        elif video.is_ended() and video.frames.empty():
            st.info("Video source finished")
        else:
            st.success("Video source connected")

        if st.session_state.inference_error:
            st.error(f"Inference failed: {st.session_state.inference_error}")
        elif video is not None and video.error:
            st.error(f"Video error: {video.error}")
        elif video is not None and video.is_ended() and video.frames.empty():
            st.warning("The video has ended.")

        st.subheader("Anomaly Detection")
        if latest is None:
            st.metric("Anomaly Score", "Waiting for clip")
        else:
            st.metric("Anomaly Score", f"{latest['score']:.3f}")
            if latest["score"] >= threshold:
                st.warning("Alert: score is at or above the threshold.")
            else:
                st.success("Score is below the alert threshold.")

        st.subheader("System Information")
        st.write(f"Input type: {source_type}")
        st.write(f"Model: {model_label}")
        st.write(f"Checkpoint: {checkpoint_path.relative_to(ROOT)}")
        st.write(f"Checkpoint available: {'yes' if checkpoint_path.is_file() else 'no'}")
        st.write(f"Device: {device}")
        st.write(f"Alert threshold: {threshold:.2f}")
        st.write(f"Score smoothing window: {smooth_window}")
        recorder = st.session_state.event_recorder
        if recorder is not None and recorder.get_error():
            st.error(f"Event recording failed: {recorder.get_error()}")
        st.write(f"Scores retained: {len(rows)}")

    with scores_placeholder.container():
        st.subheader("Anomaly Score Over Time")
        if score_frame.empty:
            st.info("Scores will appear when a complete clip has been sampled.")
        else:
            st.line_chart(score_frame.set_index("timestamp_seconds")[["score"]])
            st.download_button(
                "Download score CSV",
                data=score_frame.to_csv(index=False).encode("utf-8"),
                file_name="anomaly_scores.csv",
                mime="text/csv",
            )

    with events_placeholder.container():
        st.subheader("Recorded Alert Events")
        event_frame = list_recent_events(ROOT / "results" / "events.db")
        if event_frame.empty:
            st.info("No confirmed alert events have been recorded.")
            st.session_state.selected_event_media = None
        else:
            hidden_event_ids = st.session_state.hidden_event_ids
            visible_events = event_frame.loc[
                ~event_frame["event_id"].astype(str).isin(hidden_event_ids)
            ]
            if visible_events.empty:
                st.info("No visible alert events.")
            else:
                if st.button("Clear table", key="clear_alert_table"):
                    hidden_event_ids.update(event_frame["event_id"].astype(str))
                    st.session_state.selected_event_media = None
                    st.rerun()

                header = st.columns([1.4, 1.4, 0.7, 0.7, 2.4, 2.4, 0.9, 0.9])
                for column, label in zip(
                    header,
                    (
                        "Started",
                        "Ended",
                        "Peak",
                        "Threshold",
                        "Snapshot path",
                        "Clip path",
                        "Snapshot",
                        "Clip",
                    ),
                ):
                    column.markdown(f"**{label}**")

                for _, event in visible_events.iterrows():
                    event_id = str(event["event_id"])
                    snapshot_path = (
                        None
                        if pd.isna(event["snapshot_path"])
                        else Path(str(event["snapshot_path"]))
                    )
                    clip_path = (
                        None
                        if pd.isna(event["clip_path"])
                        else Path(str(event["clip_path"]))
                    )
                    columns = st.columns(
                        [1.4, 1.4, 0.7, 0.7, 2.4, 2.4, 0.9, 0.9]
                    )
                    columns[0].write(str(event["started_at"]))
                    columns[1].write(
                        "In progress"
                        if pd.isna(event["ended_at"])
                        else str(event["ended_at"])
                    )
                    columns[2].write(f"{event['peak_score']:.3f}")
                    columns[3].write(f"{event['threshold']:.2f}")
                    columns[4].caption(str(snapshot_path or ""))
                    columns[5].caption(str(clip_path or ""))
                    if columns[6].button(
                        "Snapshot",
                        key=f"view_snapshot_{event_id}",
                        disabled=snapshot_path is None or not snapshot_path.is_file(),
                        help="View this alert's snapshot",
                    ):
                        st.session_state.selected_event_media = {
                            "event_id": event_id,
                            "kind": "snapshot",
                            "path": str(snapshot_path),
                        }
                    if columns[7].button(
                        "Clip",
                        key=f"view_clip_{event_id}",
                        disabled=clip_path is None or not clip_path.is_file(),
                        help="View this alert's clip",
                    ):
                        st.session_state.selected_event_media = {
                            "event_id": event_id,
                            "kind": "clip",
                            "path": str(clip_path),
                        }

                selected_media = st.session_state.selected_event_media
                if selected_media is not None:
                    selected_path = Path(selected_media["path"])
                    if not selected_path.is_file():
                        st.error(f"Selected event media is unavailable: {selected_path}")
                        st.session_state.selected_event_media = None
                    elif selected_media["kind"] == "snapshot":
                        st.subheader("Selected Alert Snapshot")
                        st.image(selected_path, width="stretch")
                    else:
                        st.subheader("Selected Alert Clip")
                        try:
                            playback_path = browser_compatible_clip_path(selected_path)
                        except OSError as exc:
                            st.error(f"Could not prepare event clip for playback: {exc}")
                        else:
                            st.video(str(playback_path))


display_monitoring()
