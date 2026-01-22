#!/usr/bin/env python3
"""Emoji Face (OpenVINO + OpenCV)

Real-time multi-face detection + emotion recognition + emoji overlay.
Designed for Intel MYRIAD (NCS2 / Myriad X), with CPU fallback.

Models (Open Model Zoo):
- face-detection-adas-0001 (1x3x384x672)
- emotions-recognition-retail-0003 (1x3x64x64)

Run examples:
  python -m src.emoji_face --cam 0 --device MYRIAD
  python -m src.emoji_face --cam 1 --device CPU
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Tuple, List

import cv2
import numpy as np
from openvino.runtime import Core


LABELS = ["neutral", "happy", "sad", "surprised", "angry"]


def overlay_png(dst_bgr: np.ndarray, png_bgra: np.ndarray, x: int, y: int) -> None:
    """Alpha-blend png (BGRA) onto dst (BGR) at (x,y). Safe clipping."""
    h, w = png_bgra.shape[:2]
    H, W = dst_bgr.shape[:2]
    if h == 0 or w == 0:
        return
    if x >= W or y >= H or x + w <= 0 or y + h <= 0:
        return

    x1 = max(x, 0)
    y1 = max(y, 0)
    x2 = min(x + w, W)
    y2 = min(y + h, H)

    px1 = x1 - x
    py1 = y1 - y
    px2 = px1 + (x2 - x1)
    py2 = py1 + (y2 - y1)

    roi = dst_bgr[y1:y2, x1:x2]
    src = png_bgra[py1:py2, px1:px2]

    if src.shape[2] < 4:
        return
    alpha = (src[:, :, 3:4].astype(np.float32) / 255.0)  # HxWx1
    roi[:] = (alpha * src[:, :, :3].astype(np.float32) + (1.0 - alpha) * roi.astype(np.float32)).astype(np.uint8)


def parse_faces_ssd(output: np.ndarray, frame_w: int, frame_h: int, conf_th: float) -> List[Tuple[float, Tuple[int,int,int,int]]]:
    """Parse SSD output [1,1,N,7] -> list of (conf, (x1,y1,x2,y2)) sorted by conf desc."""
    det = output.reshape(-1, 7)
    faces = []
    for (_, _, conf, x1, y1, x2, y2) in det:
        conf = float(conf)
        if conf < conf_th:
            continue
        x1 = int(max(0, min(frame_w - 1, x1 * frame_w)))
        y1 = int(max(0, min(frame_h - 1, y1 * frame_h)))
        x2 = int(max(0, min(frame_w - 1, x2 * frame_w)))
        y2 = int(max(0, min(frame_h - 1, y2 * frame_h)))
        if x2 <= x1 or y2 <= y1:
            continue
        faces.append((conf, (x1, y1, x2, y2)))
    faces.sort(key=lambda t: t[0], reverse=True)
    return faces


def pick_device(core: Core, requested: str) -> str:
    devs = core.available_devices
    if requested in devs:
        return requested
    # common aliases
    if requested.upper() == "MYRIAD" and "MYRIAD" in devs:
        return "MYRIAD"
    return "CPU" if "CPU" in devs else devs[0]


def load_emojis(dir_path: Path) -> Dict[str, np.ndarray]:
    names = ["neutral", "happy", "sad", "angry", "surprised"]
    out = {}
    for n in names:
        p = dir_path / f"{n}.png"
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"emoji not found: {p}")
        out[n] = img
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0, help="OpenCV camera index (USB often 1 on Windows)")
    ap.add_argument("--device", default="MYRIAD", help="OpenVINO device: MYRIAD or CPU")
    ap.add_argument("--fd_model", default=str(Path("models/intel/face-detection-adas-0001/FP16/face-detection-adas-0001.xml")))
    ap.add_argument("--emo_model", default=str(Path("models/intel/emotions-recognition-retail-0003/FP16/emotions-recognition-retail-0003.xml")))
    ap.add_argument("--fd_conf", type=float, default=0.6)
    ap.add_argument("--emoji_dir", default="emojis")
    ap.add_argument("--show_box", action="store_true", help="Draw face boxes and labels")
    ap.add_argument("--mirror", action="store_true", help="Mirror preview (selfie view)")
    args = ap.parse_args()

    core = Core()
    device = pick_device(core, args.device)
    print("OpenVINO devices:", core.available_devices)
    if device != args.device:
        print(f"[WARN] requested device '{args.device}' not found; using '{device}'")

    face_model = core.compile_model(args.fd_model, device)
    emo_model = core.compile_model(args.emo_model, device)

    emojis = load_emojis(Path(args.emoji_dir))

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW if (hasattr(cv2, 'CAP_DSHOW') and __import__('sys').platform.startswith('win')) else 0)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera index={args.cam}")

    t0 = time.time()
    n = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        if args.mirror:
            frame = cv2.flip(frame, 1)

        H, W = frame.shape[:2]
        # face-detection-adas-0001 expects 1x3x384x672
        inp = cv2.resize(frame, (672, 384), interpolation=cv2.INTER_LINEAR)
        inp = inp.transpose(2, 0, 1)[None, ...]

        out = face_model([inp])[face_model.output(0)]
        faces = parse_faces_ssd(out, W, H, args.fd_conf)

        for conf, (x1, y1, x2, y2) in faces:
            face_img = frame[y1:y2, x1:x2]
            if face_img.size == 0:
                continue

            emo_in = cv2.resize(face_img, (64, 64), interpolation=cv2.INTER_LINEAR)
            emo_in = emo_in.transpose(2, 0, 1)[None, ...]

            scores = emo_model([emo_in])[emo_model.output(0)].reshape(-1)
            label = LABELS[int(np.argmax(scores))]

            # Sticker size: a bit larger than face bbox
            bw, bh = (x2 - x1), (y2 - y1)
            size = int(max(bw, bh) * 1.15)
            size = max(24, size)

            sticker = cv2.resize(emojis[label], (size, size), interpolation=cv2.INTER_AREA)
            # Place above face (like "head sticker")
            ey = y1 - size
            ex = x1

            overlay_png(frame, sticker, ex, ey)

            if args.show_box:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

        n += 1
        fps = n / max(1e-6, (time.time() - t0))
        cv2.putText(frame, f"{device}  FPS {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Emoji Face (OpenVINO + OpenCV)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
