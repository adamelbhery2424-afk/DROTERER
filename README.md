# DROTERER — AI-Powered Drone Simulation & Fault Detection

DROTERER is a drone simulation project combining a C-based simulator, a Python telemetry server, a 1D Convolutional Neural Network (CNN) for fault classification, and a live web dashboard.

> **Scope:** This repository describes a simulation using synthetic data. It is not flight-certified software and must not be used to control a real drone.

## Architecture

- **C simulator (`drone.c`)** — simulates motor RPM and temperature, battery/GPS/tilt telemetry, PID stabilization, obstacle avoidance, A* path planning, and Return-to-Home (RTH)/landing behavior.
- **Python server (`server.py`)** — streams simulator telemetry to the browser using Server-Sent Events (SSE), and accepts dashboard control commands.
- **1D-CNN (`train.py`, `model.pt`)** — classifies telemetry windows into healthy, minor motor fault, or severe motor fault categories.
- **Web dashboard (`index.html`)** — presents live telemetry, GPS/path information, AI decisions, alerts, and controls.
- **Tests and experiments** — `decision_test.py`, `flight_test.py`, and `robust_test.py`.

## Repository contents

| File | Purpose |
|---|---|
| `drone.c` | C simulator source |
| `server.py` | Python HTTP/SSE server and decision logic |
| `train.py` | CNN architecture and training script |
| `gen_data.py` | Synthetic dataset generation |
| `data.npz` | Generated training data |
| `model.pt`, `model_v1.pt`, `model_v2.pt` | Saved model checkpoints |
| `index.html` | Browser dashboard |
| `decision_test.py`, `flight_test.py`, `robust_test.py` | Decision, flight, and robustness tests |
| `DROTERTER_Official_Project_Report.docx` | Project report |
| `Presentation1.pptx` | Project presentation |

## Requirements

- Python 3.10+ (Python 3.12 recommended)
- A C compiler such as GCC
- Python packages: NumPy and PyTorch

Install Python dependencies:

```bash
python -m pip install numpy torch
```

## Build and run

Run these commands from the project directory.

1. Compile the C simulator:

```bash
gcc -O2 -Wall -Wextra drone.c -o drone
```

2. Start the server:

```bash
python server.py
```

3. Open [http://localhost:8000](http://localhost:8000) in your browser.

The server attempts to load `model.pt`; if loading fails, it reports that it will use the fallback rule-based behavior. The model-training script uses `data.npz` and saves the resulting checkpoint to `model.pt`.

## Training the CNN

```bash
python train.py
```

This trains the 1D-CNN on the generated dataset and saves the model checkpoint. Training can take time depending on hardware and PyTorch configuration.

## Safety and limitations

- This project uses simulated telemetry and synthetic data.
- CNN outputs and RTH logic are experimental and have not been validated for real-world flight safety.
- Do not connect this software to a real aircraft or rely on it for safety-critical decisions.
- Review the code and dependency versions before running it.

## License

No license has been specified yet. Unless a license is added, standard copyright applies and reuse permissions are not automatically granted.
