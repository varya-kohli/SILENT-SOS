import cv2
import mediapipe as mp
import time
import os
import traceback
import ctypes
import numpy as np

# ============================================================
# SILENTSOS - FULL-SCREEN HOLISTIC TRACKING DASHBOARD (BLUE)
# Preserves the original MediaPipe face/body/hand tracking.
# NOTE: No trained fall detector and no emergency-contact
# notification are connected yet. The dashboard says so honestly.
# ============================================================

CAMERA_INDEX = 1
CAMERA_BACKEND = cv2.CAP_MSMF
MODEL_PATH = "holistic_landmarker.task"
WINDOW_NAME = "SILENTSOS | AI HOLISTIC MONITOR"

# Change these to True ONLY when the feature is truly integrated.
FALL_MODEL_CONNECTED = False
EMERGENCY_CONTACT_CONNECTED = False

BaseOptions = mp.tasks.BaseOptions
Vision = mp.tasks.vision


# ------------------------------------------------------------
# COLOUR PALETTE (all shades of blue). Written as RGB, converted
# to BGR because OpenCV uses BGR order.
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

FONT = cv2.FONT_HERSHEY_SIMPLEX

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)
]

# Landmark colours drawn on the live video (blue shades only)
FACE_COLOR = rgb(110, 175, 235)
POSE_COLOR = SKY
LEFT_HAND_COLOR = AZURE
RIGHT_HAND_COLOR = ICY


# ------------------------------------------------------------
# ORIGINAL TRACKING HELPERS (unchanged logic)
# ------------------------------------------------------------
def get_screen_size():
    """Get the true Windows display size; safe fallback if unavailable."""
    try:
        user32 = ctypes.windll.user32
        try:
            user32.SetProcessDPIAware()  # report real pixels, not scaled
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
    if hasattr(data, "landmark"):
        return list(data.landmark)
    return []


def count_blendshapes(data):
    if data is None:
        return 0
    try:
        items = list(data)
    except (TypeError, ValueError):
        return 0
    if not items:
        return 0
    first = items[0]
    if hasattr(first, "category_name"):
        return len(items)
    if isinstance(first, (list, tuple)):
        return len(first)
    return len(items)


def draw_landmarks(frame, landmark_data, connections=None,
                   color=(0, 255, 0), radius=3):
    points_data = get_points(landmark_data)
    if not points_data:
        return False

    height, width = frame.shape[:2]
    points = []
    for landmark in points_data:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        points.append((x, y))

    if connections:
        for start, end in connections:
            if start < len(points) and end < len(points):
                cv2.line(frame, points[start], points[end],
                         color, 2, cv2.LINE_AA)

    for point in points:
        cv2.circle(frame, point, radius, color, -1, cv2.LINE_AA)
    return True


def open_camera():
    camera = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
    if camera.isOpened():
        return camera
    camera.release()

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if camera.isOpened():
        return camera
    camera.release()
    return None


# ------------------------------------------------------------
# BASIC DRAWING HELPERS
# ------------------------------------------------------------
def put_text(img, text, x, y, scale=0.6, color=WHITE, thickness=1):
    cv2.putText(img, str(text), (int(x), int(y)), FONT, scale,
                color, thickness, cv2.LINE_AA)


def text_w(text, scale, thickness=1):
    return cv2.getTextSize(str(text), FONT, scale, thickness)[0][0]


def rounded_rect(img, x1, y1, x2, y2, color, radius=16):
    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    radius = max(2, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    cv2.circle(img, (x1 + radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x2 - radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x1 + radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
    cv2.circle(img, (x2 - radius, y2 - radius), radius, color, -1, cv2.LINE_AA)


def panel(img, x1, y1, x2, y2, fill, border=None, radius=16):
    """Rounded panel with an optional thin coloured border."""
    if border is not None:
        rounded_rect(img, x1, y1, x2, y2, border, radius)
        rounded_rect(img, x1 + 1, y1 + 1, x2 - 1, y2 - 1, fill, radius - 1)
    else:
        rounded_rect(img, x1, y1, x2, y2, fill, radius)


def fit_frame(frame, target_w, target_h):
    """Resize WITHOUT stretching; letterbox the feed inside its panel."""
    fh, fw = frame.shape[:2]
    scale = min(target_w / fw, target_h / fh)
    new_w = max(1, int(fw * scale))
    new_h = max(1, int(fh * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    canvas[:] = MIDNIGHT
    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


# ------------------------------------------------------------
# ICONS (drawn with OpenCV shapes, no image files needed)
# ------------------------------------------------------------
def draw_shield(img, cx, cy, s, fill, edge, check):
    """Shield with a check mark: the SilentSOS logo symbol."""
    pts = np.array([
        (cx, cy - s), (cx + 0.85 * s, cy - 0.6 * s),
        (cx + 0.85 * s, cy + 0.1 * s), (cx + 0.5 * s, cy + 0.65 * s),
        (cx, cy + s), (cx - 0.5 * s, cy + 0.65 * s),
        (cx - 0.85 * s, cy + 0.1 * s), (cx - 0.85 * s, cy - 0.6 * s)
    ], dtype=np.int32)
    cv2.fillPoly(img, [pts], fill, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, edge, 2, cv2.LINE_AA)
    tick = np.array([
        (cx - 0.38 * s, cy), (cx - 0.1 * s, cy + 0.3 * s),
        (cx + 0.42 * s, cy - 0.3 * s)
    ], dtype=np.int32)
    cv2.polylines(img, [tick], False, check, 3, cv2.LINE_AA)


def icon_camera(img, x, y, s, color):
    cv2.rectangle(img, (x, y + int(s * 0.25)),
                  (x + s, y + int(s * 0.85)), color, 2)
    cv2.rectangle(img, (x + int(s * 0.3), y + int(s * 0.1)),
                  (x + int(s * 0.6), y + int(s * 0.25)), color, 2)
    cv2.circle(img, (x + s // 2, y + int(s * 0.55)),
               int(s * 0.18), color, 2, cv2.LINE_AA)


def icon_phone(img, x, y, s, color):
    w = int(s * 0.6)
    x0 = x + (s - w) // 2
    cv2.rectangle(img, (x0, y), (x0 + w, y + s), color, 2)
    cv2.line(img, (x0 + w // 3, y + 4), (x0 + w - w // 3, y + 4), color, 1)
    cv2.circle(img, (x0 + w // 2, y + s - 5), 2, color, -1, cv2.LINE_AA)


def icon_nodes(img, x, y, s, color):
    """Small connected-node graphic (AI network symbol)."""
    rel = [(0.15, 0.2), (0.8, 0.15), (0.5, 0.5), (0.15, 0.85), (0.85, 0.8)]
    pts = [(int(x + px * s), int(y + py * s)) for px, py in rel]
    for a, b in [(0, 2), (1, 2), (2, 3), (2, 4), (0, 1), (3, 4)]:
        cv2.line(img, pts[a], pts[b], color, 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, p, max(2, int(s * 0.09)), color, -1, cv2.LINE_AA)


def draw_corner_brackets(img, x, y, w, h, color=SKY, length=30, inset=6):
    """Scanner-style corner brackets around the camera feed."""
    x1, y1 = x + inset, y + inset
    x2, y2 = x + w - inset, y + h - inset
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1),
                             (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * length, cy), color, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * length), color, 2, cv2.LINE_AA)


# ------------------------------------------------------------
# FLOWING TECH LINES
# A FlowPath is a polyline. Glowing dots travel along it.
# ------------------------------------------------------------
TAIL_LEN = 14
TAIL_STEP = 5
TAIL_RADII = [3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]
TAIL_COLORS = []
for _j in range(TAIL_LEN):
    _f = 1.0 - _j / float(TAIL_LEN)
    _target = WHITE if _j == 0 else ICY
    TAIL_COLORS.append(tuple(
        int(LINE[i] + (_target[i] - LINE[i]) * _f) for i in range(3)))


class FlowPath:
    def __init__(self, pts, speed=120.0, pulses=2):
        self.pts = np.array(pts, dtype=np.float32)
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.total = float(self.cum[-1])
        self.speed = speed
        self.pulses = pulses

    def at(self, d):
        d = min(max(d, 0.0), self.total)
        i = int(np.searchsorted(self.cum, d, side="right")) - 1
        i = max(0, min(i, len(self.pts) - 2))
        seg_len = float(self.cum[i + 1] - self.cum[i])
        f = 0.0 if seg_len == 0 else (d - float(self.cum[i])) / seg_len
        p = self.pts[i] + (self.pts[i + 1] - self.pts[i]) * f
        return int(p[0]), int(p[1])


def draw_path_static(img, path, color=LINE):
    pts = path.pts.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)
    for p in (path.pts[0], path.pts[-1]):
        cv2.circle(img, (int(p[0]), int(p[1])), 3, SLATE, -1, cv2.LINE_AA)


def draw_flow(img, path, t):
    cycle = path.total + TAIL_STEP * TAIL_LEN
    for k in range(path.pulses):
        head = (t * path.speed + k * cycle / path.pulses) % cycle
        for j in range(TAIL_LEN):
            d = head - j * TAIL_STEP
            if d < 0 or d > path.total:
                continue
            x, y = path.at(d)
            cv2.circle(img, (x, y), TAIL_RADII[j], TAIL_COLORS[j],
                       -1, cv2.LINE_AA)


def make_ecg_template(n=180):
    wave = np.zeros(n, dtype=np.float32)
    wave[24:30] = [0.5, 1.0, 1.5, 1.0, 0.5, 0.0]
    wave[50] = -0.6
    wave[52] = 8.0
    wave[54] = -2.5
    wave[55] = 0.4
    wave[76:86] = [0.5, 1.2, 2.0, 2.6, 2.8, 2.6, 2.0, 1.2, 0.5, 0.0]
    return wave


ECG_TEMPLATE = make_ecg_template()


def draw_ecg(img, rect, t):
    """Decorative scrolling pulse line (a visual element only)."""
    x0, mid_y, w, h = rect
    amp = h / 8.5
    xs = np.arange(0, w, 2)
    idx = (xs + int(t * 70)) % len(ECG_TEMPLATE)
    ys = mid_y - ECG_TEMPLATE[idx] * amp
    pts = np.stack([x0 + xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, SKY, 1, cv2.LINE_AA)


# ------------------------------------------------------------
# STATIC LAYER: drawn ONCE (background, panels, labels, icons)
# ------------------------------------------------------------
def draw_connection_row(img, x, y, w, h, label, connected, icon):
    panel(img, x, y, x + w, y + h, CARD, SLATE, 12)
    icon(img, x + 14, y + h // 2 - 12, 24, SKY)
    put_text(img, label, x + 52, y + 23, 0.5, WHITE, 1)
    status = "CONNECTED" if connected else "NOT CONNECTED"
    color = ICY if connected else MUTED
    if connected:
        cv2.circle(img, (x + 56, y + 40), 4, SKY, -1, cv2.LINE_AA)
    else:
        cv2.circle(img, (x + 56, y + 40), 4, MUTED, 1, cv2.LINE_AA)
    put_text(img, status, x + 68, y + 44, 0.40, color, 1)


def build_static(W, H):
    margin = max(16, int(W * 0.018))
    header_h = max(76, int(H * 0.105))
    footer_h = max(42, int(H * 0.06))
    gap = max(14, int(W * 0.012))
    side_w = max(320, min(400, int(W * 0.285)))

    content_top = header_h + margin // 2
    content_bottom = H - footer_h - margin // 2
    content_h = max(300, content_bottom - content_top)
    camera_x = margin
    camera_y = content_top
    camera_w = W - 2 * margin - side_w - gap
    side_x = camera_x + camera_w + gap

    # --- Background: vertical gradient + very faint grid
    top = np.array(MIDNIGHT, dtype=np.float32)
    bottom = np.array(rgb(10, 24, 50), dtype=np.float32)
    grad = np.linspace(top, bottom, H).astype(np.uint8)
    img = np.ascontiguousarray(np.repeat(grad[:, None, :], W, axis=1))
    for gx in range(0, W, 56):
        img[:, gx] = np.clip(img[:, gx].astype(np.int16) + 5, 0, 255)
    for gy in range(0, H, 56):
        img[gy, :] = np.clip(img[gy, :].astype(np.int16) + 5, 0, 255)

    paths = []

    # --- Header
    shield_s = int(header_h * 0.30)
    draw_shield(img, margin + shield_s + 4, header_h // 2, shield_s,
                OCEAN, SKY, WHITE)
    text_x = margin + 2 * shield_s + 22
    put_text(img, "SILENTSOS", text_x, header_h // 2 - 2, 1.0, WHITE, 2)
    put_text(img, "AI-POWERED VISUAL SAFETY MONITOR", text_x,
             header_h // 2 + 22, 0.45, SKY, 1)

    pill_w, pill_h = 220, 34
    px = W - margin - pill_w
    py = header_h // 2 - pill_h // 2
    panel(img, px, py, px + pill_w, py + pill_h, NAVY, OCEAN, 17)
    cv2.circle(img, (px + 20, py + 17), 5, SKY, -1, cv2.LINE_AA)
    cv2.circle(img, (px + 20, py + 17), 9, OCEAN, 1, cv2.LINE_AA)
    put_text(img, "MONITORING ACTIVE", px + 38, py + 22, 0.42, ICY, 1)

    ecg_x0 = text_x + 350
    ecg_x1 = px - 30
    ecg_rect = None
    if ecg_x1 - ecg_x0 >= 100:
        ecg_rect = (ecg_x0, header_h // 2, ecg_x1 - ecg_x0,
                    int(header_h * 0.30))

    line_y = header_h - 2
    cv2.line(img, (margin, line_y), (W - margin, line_y), LINE, 1)
    paths.append(FlowPath([(margin, line_y), (W - margin, line_y)],
                          speed=220, pulses=2))

    # --- Camera panel
    panel(img, camera_x, camera_y, camera_x + camera_w,
          camera_y + content_h, NAVY, SLATE, 18)
    icon_camera(img, camera_x + 16, camera_y + 9, 22, SKY)
    put_text(img, "LIVE CAMERA FEED", camera_x + 48, camera_y + 28,
             0.48, SKY, 1)
    live_x = camera_x + camera_w - 80
    cv2.circle(img, (live_x, camera_y + 23), 5, AZURE, -1, cv2.LINE_AA)
    put_text(img, "LIVE", live_x + 14, camera_y + 28, 0.48, ICY, 1)

    cam_rect = (camera_x + 12, camera_y + 42,
                camera_w - 24, content_h - 54)

    # --- Sidebar
    panel(img, side_x, content_top, side_x + side_w,
          content_top + content_h, NAVY, SLATE, 18)
    sx = side_x + 18
    sw = side_w - 36
    put_text(img, "SYSTEM OVERVIEW", sx, content_top + 34, 0.55, WHITE, 2)
    cv2.line(img, (sx, content_top + 42), (sx + sw, content_top + 42),
             LINE, 1)

    s = max(0.75, min(1.0, content_h / 500.0))
    card_h = int(72 * s)
    row_h = max(50, int(54 * s))
    details_h = 92

    grid_y = content_top + 54
    card_w = (sw - 10) // 2
    cards = [
        (sx, grid_y, card_w, card_h),
        (sx + card_w + 10, grid_y, card_w, card_h),
        (sx, grid_y + card_h + 10, card_w, card_h),
        (sx + card_w + 10, grid_y + card_h + 10, card_w, card_h),
    ]
    grid_bottom = grid_y + 2 * card_h + 10

    details_y = grid_bottom + 14
    details_rect = (sx, details_y, sw, details_h)

    conn_label_y = details_y + details_h + 30
    put_text(img, "SYSTEM CONNECTIONS", sx, conn_label_y, 0.42, SKY, 1)
    row1_y = conn_label_y + 12
    row2_y = row1_y + row_h + 8
    draw_connection_row(img, sx, row1_y, sw, row_h, "Fall model",
                        FALL_MODEL_CONNECTED, icon_nodes)
    draw_connection_row(img, sx, row2_y, sw, row_h, "Emergency contact",
                        EMERGENCY_CONTACT_CONNECTED, icon_phone)

    # --- Decorative circuit panel (only if there is room)
    decor_y = row2_y + row_h + 14
    decor_bottom = content_top + content_h - 14
    decor_h = decor_bottom - decor_y
    if decor_h >= 90:
        panel(img, sx, decor_y, sx + sw, decor_bottom, CARD, SLATE, 12)
        pad = 16
        dw, dh = sw - 2 * pad, decor_h - 2 * pad
        norm_paths = [
            [(0.0, 0.15), (0.35, 0.15), (0.45, 0.35), (1.0, 0.35)],
            [(0.0, 0.55), (0.2, 0.55), (0.3, 0.75), (0.7, 0.75),
             (0.8, 0.55), (1.0, 0.55)],
            [(0.0, 0.95), (0.5, 0.95), (0.6, 0.85), (1.0, 0.85)],
        ]
        for npts in norm_paths:
            pts = [(sx + pad + int(nx * dw), decor_y + pad + int(ny * dh))
                   for nx, ny in npts]
            fp = FlowPath(pts, speed=110, pulses=2)
            draw_path_static(img, fp)
            paths.append(fp)

    # --- Footer
    footer_line_y = H - footer_h + 4
    cv2.line(img, (margin, footer_line_y), (W - margin, footer_line_y),
             LINE, 1)
    paths.append(FlowPath([(W - margin, footer_line_y),
                           (margin, footer_line_y)], speed=180, pulses=2))

    ty = H - footer_h // 2 + 6
    items = [
        ("CAMERA CONNECTED", True),
        ("AI LANDMARK TRACKING ACTIVE", True),
        ("NOTIFICATIONS " + ("CONNECTED" if EMERGENCY_CONTACT_CONNECTED
                             else "NOT CONNECTED"),
         EMERGENCY_CONTACT_CONNECTED),
    ]
    fx = margin
    for text, active in items:
        if active:
            cv2.circle(img, (fx + 5, ty - 4), 4, SKY, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (fx + 5, ty - 4), 4, MUTED, 1, cv2.LINE_AA)
        put_text(img, text, fx + 18, ty, 0.42,
                 ICY if active else MUTED, 1)
        fx += 18 + text_w(text, 0.42) + 34

    exit_text = "PRESS Q OR ESC TO EXIT"
    put_text(img, exit_text, W - margin - text_w(exit_text, 0.42), ty,
             0.42, MUTED, 1)

    layout = {
        "cam": cam_rect,
        "cards": cards,
        "details": details_rect,
        "ecg": ecg_rect,
        "paths": paths,
    }
    return img, layout


# ------------------------------------------------------------
# DYNAMIC LAYER: drawn every frame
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
    value_scale = 0.5 if w >= 165 else 0.42
    put_text(img, "DETECTED" if detected else "NOT DETECTED",
             x + 16, y + h - 16, value_scale,
             WHITE if detected else MUTED, 1)


def draw_details(img, rect, fps, blendshapes):
    x, y, w, h = rect
    panel(img, x, y, x + w, y + h, CARD, SLATE, 12)
    icon_nodes(img, x + 14, y + 14, 30, SKY)
    put_text(img, "AI TRACKING DETAILS", x + 56, y + 34, 0.42, SKY, 1)
    put_text(img, f"Processing speed: {fps:.1f} FPS",
             x + 16, y + 60, 0.45, WHITE, 1)
    put_text(img, f"Face blendshapes: {blendshapes}",
             x + 16, y + 82, 0.45, WHITE, 1)


def render_dashboard(static, layout, frame, statuses, fps, t):
    canvas = static.copy()

    ix, iy, iw, ih = layout["cam"]
    canvas[iy:iy + ih, ix:ix + iw] = fit_frame(frame, iw, ih)
    draw_corner_brackets(canvas, ix, iy, iw, ih)

    face, body, left_hand, right_hand, blendshapes = statuses
    labels = ["FACE", "BODY", "LEFT HAND", "RIGHT HAND"]
    flags = [face, body, left_hand, right_hand]
    for rect, label, flag in zip(layout["cards"], labels, flags):
        draw_status_card(canvas, rect, label, flag)

    draw_details(canvas, layout["details"], fps, blendshapes)

    if layout["ecg"] is not None:
        draw_ecg(canvas, layout["ecg"], t)
    for path in layout["paths"]:
        draw_flow(canvas, path, t)

    return canvas


# ------------------------------------------------------------
# MAIN PROGRAM
# ------------------------------------------------------------
def main():
    if not os.path.isfile(MODEL_PATH):
        print("ERROR: Holistic model file not found.")
        print("Expected location:", os.path.abspath(MODEL_PATH))
        print("Keep holistic_landmarker.task beside this Python file.")
        return

    print("=" * 55)
    print("SILENTSOS - AI HOLISTIC TRACKING")
    print("=" * 55)

    camera = open_camera()
    if camera is None:
        print("ERROR: Camera could not open. Check CAMERA_INDEX.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    screen_w, screen_h = get_screen_size()
    if screen_w < 800 or screen_h < 600:
        screen_w, screen_h = 1600, 900
    print(f"Dashboard size: {screen_w} x {screen_h}")

    static, layout = build_static(screen_w, screen_h)

    options = Vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=Vision.RunningMode.VIDEO,
        output_face_blendshapes=True
    )

    start_time = time.perf_counter()
    last_timestamp_ms = -1
    fps = 0.0
    fps_start = time.perf_counter()
    fps_frames = 0

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )

        with Vision.HolisticLandmarker.create_from_options(options) as landmarker:
            print("Tracking started. Press Q or Esc to exit.")

            while True:
                success, frame = camera.read()
                if not success or frame is None:
                    print("ERROR: Camera frame unavailable.")
                    break

                # Mirror before landmark detection and drawing.
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int((time.perf_counter() - start_time) * 1000)
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                face_detected = draw_landmarks(
                    frame, result.face_landmarks,
                    color=FACE_COLOR, radius=1
                )
                body_detected = draw_landmarks(
                    frame, result.pose_landmarks, POSE_CONNECTIONS,
                    color=POSE_COLOR, radius=3
                )

                # Preserve the original handedness-to-display mapping.
                left_detected = draw_landmarks(
                    frame, result.right_hand_landmarks, HAND_CONNECTIONS,
                    color=LEFT_HAND_COLOR, radius=4
                )
                right_detected = draw_landmarks(
                    frame, result.left_hand_landmarks, HAND_CONNECTIONS,
                    color=RIGHT_HAND_COLOR, radius=4
                )

                blendshape_count = count_blendshapes(result.face_blendshapes)

                fps_frames += 1
                elapsed = time.perf_counter() - fps_start
                if elapsed >= 1.0:
                    fps = fps_frames / elapsed
                    fps_frames = 0
                    fps_start = time.perf_counter()

                t = time.perf_counter() - start_time
                dashboard = render_dashboard(
                    static, layout, frame,
                    (face_detected, body_detected, left_detected,
                     right_detected, blendshape_count),
                    fps, t
                )

                cv2.imshow(WINDOW_NAME, dashboard)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

    except Exception as error:
        print("\nSILENTSOS ERROR:", type(error).__name__, ":", error)
        traceback.print_exc()

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("\nSILENTSOS: Tracking stopped.")


if __name__ == "__main__":
    main()