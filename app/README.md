# Running the anomaly-detection app

The Streamlit app uses MIL checkpoints only. It supports video upload, webcam, and RTSP input; threshold and score-smoothing settings can be adjusted in the sidebar.

## Required files

From the repository root, make sure these files are present:

- The five MIL checkpoints in `weights/`:
  - `r2plus1d_18_mil.pt`
  - `i3d_r50_mil.pt`
  - `swin3d_t_mil.pt`
  - `x3d_s_mil.pt`
  - `mobilenet_gru_mil.pt`
- `results/tables/thresholds.json`, containing validation-calibrated `recommended_for_app` settings for the models.

The app loads the selected model's recommended threshold and smoothing window as defaults. The sidebar values remain adjustable. If a valid recommendation is unavailable, the app displays a warning and uses its fallback values.

## Run locally

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

Or, after activating the project's Python environment:

```powershell
streamlit run app\streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501).

## Build and run with Docker

Build the image from the repository root. The root `Dockerfile` uses the PyTorch CUDA runtime image and installs the project requirements:

```powershell
docker build -t cctv-anomaly-app .
```

Run with NVIDIA GPU access when Docker is configured for GPUs:

```powershell
docker run --rm --name cctv-anomaly-app `
  --gpus all `
  -p 8501:8501 `
  --mount "type=bind,source=$($PWD.Path)\weights,target=/app/weights,readonly" `
  --mount "type=bind,source=$($PWD.Path)\results,target=/app/results" `
  cctv-anomaly-app
```

The weights mount is read-only. The results mount is writable so recorded alert clips, snapshots, and the SQLite event database persist on the host. Open [http://localhost:8501](http://localhost:8501).

For CPU-only execution, use the same command without `--gpus all`. The app selects CPU when CUDA is unavailable in the container.

### Input notes

- Uploaded videos work through the app UI.
- RTSP streams must be reachable from inside the container. For a service running on the Docker host, use `host.docker.internal` where supported.
- A host webcam is not automatically exposed to a container. On Linux, pass the camera device to Docker (for example, `--device=/dev/video0:/dev/video0`). Docker Desktop on Windows/macOS may not support direct webcam passthrough; use upload or RTSP in that case.
- Ensure Docker Desktop is allowed to access the repository folders used by the bind mounts.
