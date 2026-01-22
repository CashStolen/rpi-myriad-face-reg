# Emoji Face (OpenVINO + OpenCV)

Real-time **multi-face detection + emotion recognition + emoji overlay** using **OpenVINO** and **OpenCV**.

Features:

- Multi-person face detection
- Emotion classification: **neutral / happy / sad / angry / surprised**
- Overlay PNG emoji stickers (with alpha channel)
- **MYRIAD** support (Intel NCS2 / Myriad X) with **CPU fallback**

---

## 1) Repo layout

- `src/emoji_face.py` — main demo (camera + detection + emotion + stickers)
- `scripts/download_models.sh` — downloads Open Model Zoo models into `models/`
- `emojis/` — 5 sticker PNGs (committed)
- `models/` — **not committed** (downloaded by script)

> Note: do **not** commit biometric data. If you later add a face database, keep it under `data/` (ignored by git).

---

## 2) Requirements (Python)

This repo is intentionally minimal:

- `numpy`
- `opencv-python`
- `openvino`

Install:

```bash
pip install -r requirements.txt
```

If you want the **Open Model Zoo downloader** (`omz_downloader`), install:

```bash
pip install "openvino-dev==2022.3.2"
```

---

## 3) Download models (Open Model Zoo)

This demo uses:

- `face-detection-adas-0001`
- `emotions-recognition-retail-0003`

Download (FP16 recommended for MYRIAD):

```bash
chmod +x scripts/download_models.sh
bash scripts/download_models.sh FP16
```

Expected paths after download:

```text
models/intel/face-detection-adas-0001/FP16/face-detection-adas-0001.xml
models/intel/face-detection-adas-0001/FP16/face-detection-adas-0001.bin

models/intel/emotions-recognition-retail-0003/FP16/emotions-recognition-retail-0003.xml
models/intel/emotions-recognition-retail-0003/FP16/emotions-recognition-retail-0003.bin
```

---

## 4) Run

Camera index depends on your machine. On Windows, USB cameras are often index **1**.

### Run with MYRIAD

```bash
python run.py --cam 1 --device MYRIAD --show_box
```

### Run with CPU (fallback / dev)

```bash
python run.py --cam 1 --device CPU --show_box
```

Press **ESC** or **Q** to exit.

---

## 5) MYRIAD notes

Check the device is visible:

```bash
python -c "from openvino.runtime import Core; print(Core().available_devices)"
```

If `MYRIAD` is missing, it is typically one of:

- stick not detected (USB / power / cable)
- permissions (Linux udev rules / groups)
- OpenVINO build without MYRIAD plugin

---

## License

MIT (see `LICENSE`)
