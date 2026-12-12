"""SILENTSOS - FULL-SCREEN DASHBOARD (your existing interface, now integrated).

This file keeps the original dashboard (blue theme, header, camera panel with
corner brackets, SYSTEM OVERVIEW sidebar with FACE/BODY/LEFT HAND/RIGHT HAND
cards, AI TRACKING DETAILS, flowing tech lines, ECG, footer) and connects it to:
  * the trained AI models (activity + SOS hand gesture)
  * SOS-gesture verification, fall + floor-immobility detection
  * the emergency confirmation countdown / cancel / send-now
  * WhatsApp notifications and the detection history

Changes vs the original, all deliberate:
  * the two original "NOT CONNECTED" rows (Fall model / Emergency contact) now
    show real state: AI MODEL and WHATSAPP;
  * the decorative circuit panel became the DETECTION HISTORY panel;
  * warm amber/red is used ONLY for emergency states; everything else stays blue.

Keys:  C cancel alert | S send now | P pause/resume monitoring | T test WhatsApp | Q / ESC quit
Mouse: click the CANCEL / SEND NOW buttons during a countdown.
"""
from __future__ import annotations

import ctypes
import logging
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from detection import emergency_manager as em
from detection.engine import (FALL_DET, FAILED, IMMOBILITY_DET, NORMAL, PENDING, SENT, SOS_BUILDING,
                              FrameResult, SilentSOSEngine)
from interface.runtime import CsvReplaySource, Snapshot, VisionWorker
from notifications.whatsapp_alert import WhatsAppNotifier
from utils.configuration import Config

log = logging.getLogger(__name__)

WINDOW_NAME = "SILENTSOS | AI HOLISTIC MONITOR"


# ------------------------------------------------------------
# COLOUR PALETTE (original blues) + emergency colours
# ------------------------------------------------------------
def rgb(r, g, b):
    return (b, g, r)


MIDNIGHT = rgb(8, 16, 34)
NAVY = rgb(12, 27, 54)
CARD = rgb(16, 34, 66)
SLATE = rgb(40, 64, 104)
OCEAN = rgb(30, 100, 180)
AZURE = rgb(0, 150, 255)
SKY = rgb(90, 190, 255)
ICY = rgb(190, 230, 255)
WHITE = rgb(245, 250, 255)
MUTED = rgb(125, 155, 192)
LINE = rgb(34, 58, 98)
AMBER = rgb(255, 176, 40)      # emergency only
RED = rgb(255, 82, 82)         # emergency only
FONT = cv2.FONT_HERSHEY_SIMPLEX

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]
FACE_COLOR, POSE_COLOR = rgb(110, 175, 235), SKY
LEFT_HAND_COLOR, RIGHT_HAND_COLOR = AZURE, ICY


# ------------------------------------------------------------
# ORIGINAL HELPERS (unchanged logic)
# ------------------------------------------------------------
def get_screen_size():
    try:
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        return 1600, 900


def get_points(data):
    if data is None:
        return []
    try:
        items = list(data)
    except (TypeError, ValueError):
        return []
    if not items:
        return []
    first = items[0]
    if hasattr(first, "x") and hasattr(first, "y"):
        return items
    if isinstance(first, (list, tuple)):
        return get_points(first)
    if hasattr(first, "landmark"):
        return list(first.landmark)
    return []


def draw_landmarks(frame, landmark_data, connections=None, color=(0, 255, 0), radius=3):
    pts_data = get_points(landmark_data)
    if not pts_data:
        return False
    h, w = frame.shape[:2]
    pts = [(max(0, min(int(l.x * w), w - 1)), max(0, min(int(l.y * h), h - 1))) for l in pts_data]
    if connections:
        for a, b in connections:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, radius, color, -1, cv2.LINE_AA)
    return True


def draw_array(frame, arr, connections, color, radius=3):
    """Draw a (N,>=2) landmark array (NaN rows skipped) - used for replay mode."""
    if arr is None or np.isnan(arr[:, :2]).all():
        return
    h, w = frame.shape[:2]
    pts = [None if np.isnan(r[:2]).any() else (int(r[0] * w), int(r[1] * h)) for r in arr]
    for a, b in connections:
        if a < len(pts) and b < len(pts) and pts[a] and pts[b]:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        if p:
            cv2.circle(frame, p, radius, color, -1, cv2.LINE_AA)


def annotate_frame(frame, raw, pose, left, right, res: FrameResult):
    """Original landmark drawing (face/body/hands) on the live frame."""
    if raw is not None:
        draw_landmarks(frame, raw.face_landmarks, color=FACE_COLOR, radius=1)
        draw_landmarks(frame, raw.pose_landmarks, POSE_CONNECTIONS, POSE_COLOR, 3)
        draw_landmarks(frame, raw.right_hand_landmarks, HAND_CONNECTIONS, LEFT_HAND_COLOR, 4)   # original mapping
        draw_landmarks(frame, raw.left_hand_landmarks, HAND_CONNECTIONS, RIGHT_HAND_COLOR, 4)
    else:
        draw_array(frame, pose, POSE_CONNECTIONS, POSE_COLOR, 3)
        draw_array(frame, right, HAND_CONNECTIONS, LEFT_HAND_COLOR, 4)
        draw_array(frame, left, HAND_CONNECTIONS, RIGHT_HAND_COLOR, 4)


def put_text(img, text, x, y, scale=0.6, color=WHITE, thickness=1):
    cv2.putText(img, str(text), (int(x), int(y)), FONT, scale, color, thickness, cv2.LINE_AA)


def text_w(text, scale, thickness=1):
    return cv2.getTextSize(str(text), FONT, scale, thickness)[0][0]


def rounded_rect(img, x1, y1, x2, y2, color, radius=16):
    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    radius = max(2, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for cx, cy in ((x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                   (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)):
        cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)


def panel(img, x1, y1, x2, y2, fill, border=None, radius=16):
    if border is not None:
        rounded_rect(img, x1, y1, x2, y2, border, radius)
        rounded_rect(img, x1 + 1, y1 + 1, x2 - 1, y2 - 1, fill, radius - 1)
    else:
        rounded_rect(img, x1, y1, x2, y2, fill, radius)


def fit_frame(frame, target_w, target_h):
    fh, fw = frame.shape[:2]
    scale = min(target_w / fw, target_h / fh)
    nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    canvas[:] = MIDNIGHT
    x, y = (target_w - nw) // 2, (target_h - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def draw_shield(img, cx, cy, s, fill, edge, check):
    pts = np.array([(cx, cy - s), (cx + 0.85 * s, cy - 0.6 * s), (cx + 0.85 * s, cy + 0.1 * s),
                    (cx + 0.5 * s, cy + 0.65 * s), (cx, cy + s), (cx - 0.5 * s, cy + 0.65 * s),
                    (cx - 0.85 * s, cy + 0.1 * s), (cx - 0.85 * s, cy - 0.6 * s)], dtype=np.int32)
    cv2.fillPoly(img, [pts], fill, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, edge, 2, cv2.LINE_AA)
    tick = np.array([(cx - 0.38 * s, cy), (cx - 0.1 * s, cy + 0.3 * s), (cx + 0.42 * s, cy - 0.3 * s)], dtype=np.int32)
    cv2.polylines(img, [tick], False, check, 3, cv2.LINE_AA)


def icon_camera(img, x, y, s, color):
    cv2.rectangle(img, (x, y + int(s * 0.25)), (x + s, y + int(s * 0.85)), color, 2)
    cv2.rectangle(img, (x + int(s * 0.3), y + int(s * 0.1)), (x + int(s * 0.6), y + int(s * 0.25)), color, 2)
    cv2.circle(img, (x + s // 2, y + int(s * 0.55)), int(s * 0.18), color, 2, cv2.LINE_AA)


def icon_phone(img, x, y, s, color):
    w = int(s * 0.6)
    x0 = x + (s - w) // 2
    cv2.rectangle(img, (x0, y), (x0 + w, y + s), color, 2)
    cv2.line(img, (x0 + w // 3, y + 4), (x0 + w - w // 3, y + 4), color, 1)
    cv2.circle(img, (x0 + w // 2, y + s - 5), 2, color, -1, cv2.LINE_AA)


def icon_nodes(img, x, y, s, color):
    rel = [(0.15, 0.2), (0.8, 0.15), (0.5, 0.5), (0.15, 0.85), (0.85, 0.8)]
    pts = [(int(x + px * s), int(y + py * s)) for px, py in rel]
    for a, b in [(0, 2), (1, 2), (2, 3), (2, 4), (0, 1), (3, 4)]:
        cv2.line(img, pts[a], pts[b], color, 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, p, max(2, int(s * 0.09)), color, -1, cv2.LINE_AA)


def draw_corner_brackets(img, x, y, w, h, color=SKY, length=30, inset=6):
    x1, y1, x2, y2 = x + inset, y + inset, x + w - inset, y + h - inset
    for cx, cy, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * length, cy), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * length), color, 2, cv2.LINE_AA)


# ---- flowing tech lines (original)
TAIL_LEN, TAIL_STEP = 14, 5
TAIL_RADII = [3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]
TAIL_COLORS = []
for _j in range(TAIL_LEN):
    _f = 1.0 - _j / float(TAIL_LEN)
    _target = WHITE if _j == 0 else ICY
    TAIL_COLORS.append(tuple(int(LINE[i] + (_target[i] - LINE[i]) * _f) for i in range(3)))


class FlowPath:
    def __init__(self, pts, speed=120.0, pulses=2):
        self.pts = np.array(pts, dtype=np.float32)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.total = float(self.cum[-1])
        self.speed, self.pulses = speed, pulses

    def at(self, d):
        d = min(max(d, 0.0), self.total)
        i = max(0, min(int(np.searchsorted(self.cum, d, side="right")) - 1, len(self.pts) - 2))
        seg_len = float(self.cum[i + 1] - self.cum[i])
        f = 0.0 if seg_len == 0 else (d - float(self.cum[i])) / seg_len
        p = self.pts[i] + (self.pts[i + 1] - self.pts[i]) * f
        return int(p[0]), int(p[1])


def draw_flow(img, path, t):
    cycle = path.total + TAIL_STEP * TAIL_LEN
    for k in range(path.pulses):
        head = (t * path.speed + k * cycle / path.pulses) % cycle
        for j in range(TAIL_LEN):
            d = head - j * TAIL_STEP
            if 0 <= d <= path.total:
                x, y = path.at(d)
                cv2.circle(img, (x, y), TAIL_RADII[j], TAIL_COLORS[j], -1, cv2.LINE_AA)


def make_ecg_template(n=180):
    wave = np.zeros(n, dtype=np.float32)
    wave[24:30] = [0.5, 1.0, 1.5, 1.0, 0.5, 0.0]
    wave[50], wave[52], wave[54], wave[55] = -0.6, 8.0, -2.5, 0.4
    wave[76:86] = [0.5, 1.2, 2.0, 2.6, 2.8, 2.6, 2.0, 1.2, 0.5, 0.0]
    return wave


ECG_TEMPLATE = make_ecg_template()


def draw_ecg(img, rect, t, color=SKY):
    x0, mid_y, w, h = rect
    amp = h / 8.5
    xs = np.arange(0, w, 2)
    idx = (xs + int(t * 70)) % len(ECG_TEMPLATE)
    ys = mid_y - ECG_TEMPLATE[idx] * amp
    pts = np.stack([x0 + xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)


# ------------------------------------------------------------
# STATIC LAYER (drawn once)
# ------------------------------------------------------------
def build_static(W, H):
    margin = max(16, int(W * 0.018))
    header_h = max(76, int(H * 0.105))
    footer_h = max(42, int(H * 0.06))
    gap = max(14, int(W * 0.012))
    side_w = max(320, min(400, int(W * 0.285)))
    content_top = header_h + margin // 2
    content_h = max(300, (H - footer_h - margin // 2) - content_top)
    camera_x, camera_y = margin, content_top
    camera_w = W - 2 * margin - side_w - gap
    side_x = camera_x + camera_w + gap

    top = np.array(MIDNIGHT, dtype=np.float32)
    bottom = np.array(rgb(10, 24, 50), dtype=np.float32)
    grad = np.linspace(top, bottom, H).astype(np.uint8)
    img = np.ascontiguousarray(np.repeat(grad[:, None, :], W, axis=1))
    for gx in range(0, W, 56):
        img[:, gx] = np.clip(img[:, gx].astype(np.int16) + 5, 0, 255)
    for gy in range(0, H, 56):
        img[gy, :] = np.clip(img[gy, :].astype(np.int16) + 5, 0, 255)
    paths: List[FlowPath] = []

    shield_s = int(header_h * 0.30)
    draw_shield(img, margin + shield_s + 4, header_h // 2, shield_s, OCEAN, SKY, WHITE)
    text_x = margin + 2 * shield_s + 22
    put_text(img, "SILENTSOS", text_x, header_h // 2 - 2, 1.0, WHITE, 2)
    put_text(img, "AI-POWERED VISUAL SAFETY MONITOR", text_x, header_h // 2 + 22, 0.45, SKY, 1)
    pill_w, pill_h = 250, 34
    px, py = W - margin - pill_w, header_h // 2 - pill_h // 2
    ecg_x0, ecg_x1 = text_x + 350, px - 30
    ecg_rect = (ecg_x0, header_h // 2, ecg_x1 - ecg_x0, int(header_h * 0.30)) if ecg_x1 - ecg_x0 >= 100 else None
    line_y = header_h - 2
    cv2.line(img, (margin, line_y), (W - margin, line_y), LINE, 1)
    paths.append(FlowPath([(margin, line_y), (W - margin, line_y)], speed=220, pulses=2))

    panel(img, camera_x, camera_y, camera_x + camera_w, camera_y + content_h, NAVY, SLATE, 18)
    icon_camera(img, camera_x + 16, camera_y + 9, 22, SKY)
    put_text(img, "LIVE CAMERA FEED", camera_x + 48, camera_y + 28, 0.48, SKY, 1)
    cam_rect = (camera_x + 12, camera_y + 42, camera_w - 24, content_h - 54)

    panel(img, side_x, content_top, side_x + side_w, content_top + content_h, NAVY, SLATE, 18)
    sx, sw = side_x + 18, side_w - 36
    put_text(img, "SYSTEM OVERVIEW", sx, content_top + 34, 0.55, WHITE, 2)
    cv2.line(img, (sx, content_top + 42), (sx + sw, content_top + 42), LINE, 1)
    s = max(0.75, min(1.0, content_h / 500.0))
    card_h, row_h, details_h = int(72 * s), max(50, int(54 * s)), 92
    grid_y = content_top + 54
    card_w = (sw - 10) // 2
    cards = [(sx, grid_y, card_w, card_h), (sx + card_w + 10, grid_y, card_w, card_h),
             (sx, grid_y + card_h + 10, card_w, card_h), (sx + card_w + 10, grid_y + card_h + 10, card_w, card_h)]
    details_y = grid_y + 2 * card_h + 10 + 14
    details_rect = (sx, details_y, sw, details_h)
    conn_label_y = details_y + details_h + 30
    put_text(img, "SYSTEM CONNECTIONS", sx, conn_label_y, 0.42, SKY, 1)
    row1_y = conn_label_y + 12
    row2_y = row1_y + row_h + 8
    rows = [(sx, row1_y, sw, row_h), (sx, row2_y, sw, row_h)]
    hist_y = row2_y + row_h + 14
    hist_bottom = content_top + content_h - 14
    hist_rect = (sx, hist_y, sw, hist_bottom - hist_y) if hist_bottom - hist_y >= 70 else None

    footer_line_y = H - footer_h + 4
    cv2.line(img, (margin, footer_line_y), (W - margin, footer_line_y), LINE, 1)
    paths.append(FlowPath([(W - margin, footer_line_y), (margin, footer_line_y)], speed=180, pulses=2))
    return img, {"cam": cam_rect, "cam_panel": (camera_x, camera_y, camera_w, content_h), "cards": cards,
                 "details": details_rect, "rows": rows, "history": hist_rect, "ecg": ecg_rect, "paths": paths,
                 "pill": (px, py, pill_w, pill_h), "margin": margin, "footer_y": H - footer_h // 2 + 6,
                 "W": W, "H": H, "header_h": header_h}


# ------------------------------------------------------------
# DYNAMIC LAYER
# ------------------------------------------------------------
def draw_status_card(img, rect, label, detected):
    x, y, w, h = rect
    panel(img, x, y, x + w, y + h, CARD, OCEAN if detected else SLATE, 12)
    cx, cy = x + 22, y + 24
    if detected:
        cv2.circle(img, (cx, cy), 5, SKY, -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 9, OCEAN, 1, cv2.LINE_AA)
    else:
        cv2.circle(img, (cx, cy), 5, MUTED, 1, cv2.LINE_AA)
    put_text(img, label, x + 40, y + 29, 0.42, MUTED, 1)
    put_text(img, "DETECTED" if detected else "NOT DETECTED", x + 16, y + h - 16,
             0.5 if w >= 165 else 0.42, WHITE if detected else MUTED, 1)


def draw_details(img, rect, fps, blendshapes, activity_line):
    x, y, w, h = rect
    panel(img, x, y, x + w, y + h, CARD, SLATE, 12)
    icon_nodes(img, x + 14, y + 14, 30, SKY)
    put_text(img, "AI TRACKING DETAILS", x + 56, y + 34, 0.42, SKY, 1)
    put_text(img, f"Processing speed: {fps:.1f} FPS", x + 16, y + 60, 0.45, WHITE, 1)
    put_text(img, activity_line, x + 16, y + 82, 0.45, WHITE, 1)


def connection_row(img, rect, label, status_text, level, icon):
    """level: ok | warn | bad | off"""
    x, y, w, h = rect
    col = {"ok": SKY, "warn": AMBER, "bad": RED, "off": MUTED}[level]
    panel(img, x, y, x + w, y + h, CARD, SLATE if level in ("off", "ok") else col, 12)
    icon(img, x + 14, y + h // 2 - 12, 24, SKY if level != "bad" else RED)
    put_text(img, label, x + 52, y + 23, 0.5, WHITE, 1)
    if level == "off":
        cv2.circle(img, (x + 56, y + 40), 4, col, 1, cv2.LINE_AA)
    else:
        cv2.circle(img, (x + 56, y + 40), 4, col, -1, cv2.LINE_AA)
    put_text(img, status_text, x + 68, y + 44, 0.40, ICY if level == "ok" else col, 1)


def draw_history(img, rect, manager: em.EmergencyManager):
    x, y, w, h = rect
    panel(img, x, y, x + w, y + h, CARD, SLATE, 12)
    put_text(img, "DETECTION HISTORY", x + 14, y + 24, 0.42, SKY, 1)
    events = list(reversed(manager.history))
    if not events:
        put_text(img, "No emergency events yet", x + 14, y + 52, 0.42, MUTED, 1)
        return
    line_h = 22
    max_rows = max(1, int((h - 40) // line_h))
    for i, ev in enumerate(events[:max_rows]):
        yy = y + 48 + i * line_h
        label = {em.PENDING: "PENDING", em.SENDING: "SENDING", em.SENT: "SENT", em.FAILED: "FAILED",
                 em.CANCELLED: "CANCELLED"}[ev.status]
        if ev.status == em.SENT and ev.notification_status == "simulated":
            label = "TEST MODE"
        col = {em.SENT: ICY, em.CANCELLED: MUTED, em.FAILED: RED}.get(ev.status, AMBER)
        short = "SOS" if ev.detection_type == em.SOS_GESTURE else "FALL"
        put_text(img, f"{ev.detected_at.strftime('%H:%M:%S')}  {short}  {ev.confidence * 100:.0f}%", x + 14, yy, 0.40, WHITE, 1)
        put_text(img, label, x + w - 14 - text_w(label, 0.40), yy, 0.40, col, 1)


def _bar(img, x, y, w, h, frac, color, back=SLATE):
    cv2.rectangle(img, (x, y), (x + w, y + h), back, -1)
    cv2.rectangle(img, (x, y), (x + int(w * max(0.0, min(1.0, frac))), y + h), color, -1)


def draw_camera_overlays(canvas, layout, snap: Snapshot, status: str, res: Optional[FrameResult],
                         cfg: Config, buttons: dict, manager, engine_monitoring: bool):
    ix, iy, iw, ih = layout["cam"]
    pending = manager.active is not None and manager.active.status == em.PENDING
    alert = status in (PENDING, SOS_BUILDING, FALL_DET, IMMOBILITY_DET, FAILED)
    # ---- bottom status strip
    strip_h = 92
    sy = iy + ih - strip_h - 8
    ov = canvas.copy()
    cv2.rectangle(ov, (ix + 8, sy), (ix + iw - 8, sy + strip_h), MIDNIGHT, -1)
    cv2.addWeighted(ov, 0.72, canvas, 0.28, 0, canvas)
    col = RED if status in (PENDING, FAILED) else AMBER if alert else ICY
    put_text(canvas, "DETECTION STATUS", ix + 22, sy + 22, 0.42, SKY, 1)
    put_text(canvas, status, ix + 22, sy + 52, 0.8, col, 2)
    if not engine_monitoring:
        put_text(canvas, "MONITORING PAUSED", ix + 22, sy + 80, 0.5, AMBER, 1)
    elif res is not None:
        act = f"{res.activity.replace('_', ' ').upper()}  {res.activity_confidence * 100:.0f}%" if res.activity else "ACTIVITY: --"
        put_text(canvas, act, ix + 22, sy + 80, 0.5, ICY, 1)
        bx = ix + iw // 2
        bw = iw // 2 - 40
        sp = res.sos_probability
        put_text(canvas, f"SOS GESTURE  {'--' if sp is None else f'{sp * 100:.0f}%'}", bx, sy + 26, 0.42, SKY, 1)
        _bar(canvas, bx, sy + 34, bw, 9, res.sos_progress, AMBER if res.sos_progress > 0 else SKY)
        put_text(canvas, f"FLOOR IMMOBILITY  {res.immobility_elapsed:.0f}/{cfg.immobility_seconds:.0f}s", bx, sy + 66, 0.42, SKY, 1)
        _bar(canvas, bx, sy + 74, bw, 9, res.immobility_progress, AMBER if res.immobility_progress > 0 else SKY)
    # ---- countdown overlay
    buttons.clear()
    if pending:
        ev = manager.active
        rem = ev.remaining(manager.clock())
        bw_, bh_ = min(iw - 80, 640), 230
        bx_, by_ = ix + (iw - bw_) // 2, iy + (ih - strip_h - bh_) // 2 - 10
        blink = int(time.time() * 2) % 2 == 0
        ov = canvas.copy()
        cv2.rectangle(ov, (bx_, by_), (bx_ + bw_, by_ + bh_), rgb(40, 8, 12), -1)
        cv2.addWeighted(ov, 0.88, canvas, 0.12, 0, canvas)
        cv2.rectangle(canvas, (bx_, by_), (bx_ + bw_, by_ + bh_), RED if blink else AMBER, 3)
        title = "EMERGENCY ALERT - " + ("SOS GESTURE" if ev.detection_type == em.SOS_GESTURE else "POSSIBLE FALL")
        put_text(canvas, title, bx_ + 24, by_ + 40, 0.8, WHITE, 2)
        put_text(canvas, f"{rem:0.0f}", bx_ + 24, by_ + 130, 3.0, RED, 5)
        put_text(canvas, "seconds until WhatsApp alert is sent", bx_ + 150, by_ + 100, 0.55, ICY, 1)
        put_text(canvas, "Press C or click CANCEL if you are safe", bx_ + 150, by_ + 126, 0.5, MUTED, 1)
        _bar(canvas, bx_ + 24, by_ + 148, bw_ - 48, 8, rem / max(0.1, ev.countdown_seconds), RED)
        b1 = (bx_ + 24, by_ + 170, 180, 44)
        b2 = (bx_ + 224, by_ + 170, 180, 44)
        for (x, y, w, h), text, fill in ((b1, "CANCEL  (C)", OCEAN), (b2, "SEND NOW  (S)", rgb(150, 30, 30))):
            panel(canvas, x, y, x + w, y + h, fill, WHITE, 10)
            put_text(canvas, text, x + (w - text_w(text, 0.6, 2)) // 2, y + 29, 0.6, WHITE, 2)
        buttons["cancel"], buttons["send"] = b1, b2
    if snap.frame is None:
        msg = "CAMERA DISCONNECTED - trying to reconnect..." if not snap.camera_ok else "WAITING FOR VIDEO..."
        if snap.tracker_error:
            msg2 = snap.tracker_error
            put_text(canvas, msg2[:90], ix + 30, iy + ih // 2 + 40, 0.55, AMBER, 1)
        put_text(canvas, msg, ix + 30, iy + ih // 2, 0.8, AMBER, 2)


def render_dashboard(static, layout, snap: Snapshot, engine: SilentSOSEngine, manager: em.EmergencyManager,
                     notifier: WhatsAppNotifier, cfg: Config, t: float, buttons: dict) -> np.ndarray:
    canvas = static.copy()
    ix, iy, iw, ih = layout["cam"]
    frame = snap.frame if snap.frame is not None else np.zeros((720, 1280, 3), np.uint8)
    canvas[iy:iy + ih, ix:ix + iw] = fit_frame(frame, iw, ih)
    draw_corner_brackets(canvas, ix, iy, iw, ih)
    res = snap.result
    status = res.status if res else NORMAL
    # camera panel LIVE dot
    cpx, cpy, cpw, _ = layout["cam_panel"]
    live_x = cpx + cpw - 80
    live_col = SKY if snap.camera_ok else MUTED
    cv2.circle(canvas, (live_x, cpy + 23), 5, live_col, -1 if snap.camera_ok else 1, cv2.LINE_AA)
    put_text(canvas, "LIVE" if snap.camera_ok else "OFFLINE", live_x + 14, cpy + 28, 0.48, ICY if snap.camera_ok else MUTED, 1)

    # header pill: monitoring status
    px, py, pw, ph = layout["pill"]
    active = engine.monitoring
    panel(canvas, px, py, px + pw, py + ph, NAVY, OCEAN if active else AMBER, 17)
    cv2.circle(canvas, (px + 20, py + 17), 5, SKY if active else AMBER, -1, cv2.LINE_AA)
    cv2.circle(canvas, (px + 20, py + 17), 9, OCEAN if active else AMBER, 1, cv2.LINE_AA)
    put_text(canvas, "MONITORING ACTIVE" if active else "MONITORING PAUSED", px + 38, py + 22, 0.42, ICY if active else AMBER, 1)
    if layout["ecg"] is not None:
        draw_ecg(canvas, layout["ecg"], t, RED if status in (PENDING, FAILED) else SKY)
    for path in layout["paths"]:
        draw_flow(canvas, path, t)

    # sidebar cards (original four)
    for rect, label, flag in zip(layout["cards"], ["FACE", "BODY", "LEFT HAND", "RIGHT HAND"],
                                 [snap.face, snap.body, snap.left_card, snap.right_card]):
        draw_status_card(canvas, rect, label, flag)
    act_line = (f"Activity: {res.activity.replace('_', ' ')}" if res and res.activity else "Activity: --")
    draw_details(canvas, layout["details"], snap.fps, snap.blendshapes, act_line)

    ai_ok = engine.activity.available and engine.hand.available
    connection_row(canvas, layout["rows"][0], "AI model", "MODEL LOADED" if ai_ok else "MODEL UNAVAILABLE",
                   "ok" if ai_ok else "bad", icon_nodes)
    wlabel = notifier.status_label()
    wlevel = {"NOTIFICATION SENT": "ok", "NOTIFICATION FAILED": "bad", "NOT CONFIGURED": "off",
              "SENDING...": "warn"}.get(wlabel, "ok" if notifier.configured and not cfg.dry_run else "warn")
    connection_row(canvas, layout["rows"][1], "WhatsApp alerts", wlabel, wlevel, icon_phone)
    if layout["history"] is not None:
        draw_history(canvas, layout["history"], manager)

    draw_camera_overlays(canvas, layout, snap, status, res, cfg, buttons, manager, engine.monitoring)

    # footer
    ty = layout["footer_y"]
    margin, W = layout["margin"], layout["W"]
    items = [("CAMERA CONNECTED" if snap.camera_ok else "CAMERA DISCONNECTED", snap.camera_ok),
             ("AI MODEL LOADED" if ai_ok else "AI MODEL UNAVAILABLE", ai_ok),
             ("WHATSAPP: " + wlabel, wlevel in ("ok",))]
    if cfg.dry_run:
        items.append(("TEST MODE - NO REAL MESSAGES", False))
    fx = margin
    for text, on in items:
        cv2.circle(canvas, (fx + 5, ty - 4), 4, SKY if on else MUTED, -1 if on else 1, cv2.LINE_AA)
        put_text(canvas, text, fx + 18, ty, 0.42, ICY if on else MUTED, 1)
        fx += 18 + text_w(text, 0.42) + 30
    hint = "C CANCEL  S SEND NOW  P PAUSE  T TEST WHATSAPP  Q/ESC EXIT"
    put_text(canvas, hint, W - margin - text_w(hint, 0.42), ty, 0.42, MUTED, 1)
    return canvas


# ------------------------------------------------------------
# APPLICATION LOOP
# ------------------------------------------------------------
def run(cfg: Config, engine: SilentSOSEngine, manager: em.EmergencyManager, notifier: WhatsAppNotifier,
        replay: Optional[CsvReplaySource] = None, windowed: bool = False) -> None:
    sw, sh = get_screen_size()
    if sw < 800 or sh < 600:
        sw, sh = 1600, 900
    static, layout = build_static(sw, sh)
    tracker = None
    if replay is None:
        # Load MediaPipe in the main thread (same as the working holistic script),
        # then hand it to the vision thread.
        from utils.configuration import HOLISTIC_MODEL_PATH
        if HOLISTIC_MODEL_PATH.is_file():
            try:
                from detection.pose_detection import HolisticTracker
                tracker = HolisticTracker(HOLISTIC_MODEL_PATH)
            except Exception:  # noqa: BLE001
                import logging
                logging.getLogger(__name__).exception("MediaPipe failed to load")
    worker = VisionWorker(cfg, engine, annotate_frame, replay, tracker=tracker)
    worker.start()
    buttons: dict = {}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for name, (bx, by, bw, bh) in list(buttons.items()):
            if bx <= x <= bx + bw and by <= y <= by + bh:
                (engine.cancel_emergency if name == "cancel" else manager.confirm_now)()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    if not windowed:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    t0 = time.perf_counter()
    try:
        while True:
            manager.tick()                      # countdown progresses even if the camera stalls
            snap = worker.snapshot()
            canvas = render_dashboard(static, layout, snap, engine, manager, notifier, cfg,
                                      time.perf_counter() - t0, buttons)
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("c"), ord("C")):
                engine.cancel_emergency()
            elif key in (ord("s"), ord("S")):
                manager.confirm_now()
            elif key in (ord("p"), ord("P")):
                engine.set_monitoring(not engine.monitoring)
            elif key in (ord("t"), ord("T")):
                notifier.send_test_async()
    finally:
        worker.stop()
        worker.join(timeout=3)
        cv2.destroyAllWindows()
