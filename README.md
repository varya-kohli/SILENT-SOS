# SilentSOS - AI emergency detection with WhatsApp alerts

Watches a camera for (A) the **Silent SOS hand gesture** and (B) a **fall followed by floor immobility**.
Either one starts a **confirmation countdown**; if nobody cancels, a **WhatsApp message** goes to your emergency contact.
It runs inside **your existing full-screen dashboard** (same look, now connected to the models).

> **Safety notice.** This is a student/prototype system trained on recordings of **one person**. It is **not
> medically validated**, not a certified alarm, and must not be relied on as the only way to get help. Test it
> thoroughly in your own room, with your own camera, before trusting it. See `reports/model_evaluation_report.md`.

---------------------------------------------------------------------------

## 1. Quick start (Windows + Visual Studio Code)

1. Install **Python 3.10 - 3.12** (tick "Add to PATH"). Open the `SilentSOS` folder in VS Code (`File > Open Folder`).
2. Terminal (`Ctrl+` `` ` ``):
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   In VS Code press `Ctrl+Shift+P` -> *Python: Select Interpreter* -> choose `.venv`.
3. Keep **`holistic_landmarker.task`** (MediaPipe model you already use) in this folder next to `main.py`.
4. Copy `.env.example` to `.env`. Leave `SILENTSOS_DRY_RUN=1` while testing (nothing is sent).
   Set `SILENTSOS_CAMERA_INDEX` (your scripts used `1`; try `0` if the camera does not open).
5. Run:
   ```
   python main.py
   ```
   The trained models are already in `models/`. To retrain after recording new data: `python main.py --train`.

| Command | What it does |
|---|---|
| `python main.py` | live camera + dashboard (**test mode**: no real messages) |
| `python main.py --camera 0 --windowed` | other camera / not full-screen |
| `python main.py --demo-csv data/other_training_datasets/silentsos_dataset_20261114_224225.csv` | replay a recording through the full app, **no camera needed** |
| `python main.py --test-whatsapp` | send/simulate one test notification and exit |
| `python main.py --live` | allow **real** WhatsApp messages (same as `SILENTSOS_DRY_RUN=0`) |
| `python main.py --train` | train + evaluate the models from `data/` |
| `python main.py --record` | your original data-collection program (to record more data) |

Dashboard keys: **C** cancel alert - **S** send now - **P** pause/resume monitoring - **T** test WhatsApp - **Q/Esc** quit.
During a countdown you can also click the **CANCEL** / **SEND NOW** buttons.

---------------------------------------------------------------------------

## 2. What the dashboard shows

| Area | States |
|---|---|
| Header pill | MONITORING ACTIVE / MONITORING PAUSED |
| Footer + camera panel | CAMERA CONNECTED / DISCONNECTED (auto-reconnect every 2 s) |
| AI MODEL row | MODEL LOADED / MODEL UNAVAILABLE |
| Detection strip (over video) | NORMAL ACTIVITY - SOS GESTURE DETECTED - POSSIBLE FALL DETECTED - FLOOR IMMOBILITY DETECTED - EMERGENCY CONFIRMATION PENDING - EMERGENCY NOTIFICATION SENT (or NOTIFICATION FAILED) |
| WHATSAPP row | NOT CONFIGURED - CONFIGURED - TEST MODE (SIMULATED) - SENDING - NOTIFICATION SENT - NOTIFICATION FAILED |
| DETECTION HISTORY | last emergencies: time, type, confidence, outcome (also saved in `logs/emergency_history.csv`) |

The camera, MediaPipe and the models run on a **worker thread**; WhatsApp requests run on **another thread**;
the window only draws, so it does not freeze. The countdown also keeps running if the camera drops.

---------------------------------------------------------------------------

## 3. How detection works

### A. Silent SOS gesture (`detection/hand_detection.py`, `detection/sos_detection.py`)
1. A trained classifier scores each visible hand every frame (hand-shape only: normalised landmark geometry,
   finger curl, thumb position; left hands are mirrored so one model serves both).
2. `SOSGestureVerifier` raises an alert only if the probability stays ≥ `SOS_PROBABILITY_THRESHOLD` for
   `SOS_REQUIRED_SECONDS`, in ≥ `SOS_MIN_POSITIVE_FRACTION` of the frames, with no gap longer than 0.6 s.
   A single frame can never trigger. The progress bar in the UI shows this build-up.
3. Holding the gesture does not re-trigger after cancel/send; it must be released first.

### B. Fall + floor immobility (`detection/fall_detection.py`, `immobility_detection.py`)
Rule-based and temporal (explicit thresholds you can read and change):
1. *Upright* (torso tilt < 30° and body box narrow) -> *floor level* (tilt > 55° or box wide) **within 1.2 s**,
   with a body-angle change ≥ 45° inside ~1 s and the hips dropping ≥ 0.10 of the frame height = **possible fall**.
2. Then the person must stay at floor level **and motionless for `IMMOBILITY_SECONDS`** (default 10 s).
   Movement resets the timer; getting up (upright 1.5 s) cancels the episode; leaving the camera view abandons it.
3. Slow lying down, sitting and bending never start the fall state.

Why rules and not only machine learning: your recordings contain few falls from one person; a learned fall class would
mostly memorise the recording session. The activity model's output is shown in the UI but **no alert depends on it**.

### C. Emergency manager (`detection/emergency_manager.py`)
One event at a time: type, confidence, timestamp, status (PENDING -> SENDING -> SENT/FAILED, or CANCELLED),
countdown, cancel flag, notification status. While an event is active and for a cooldown afterwards
(`COOLDOWN_AFTER_SENT_SECONDS` 300 s, `COOLDOWN_AFTER_CANCEL_SECONDS` 30 s) new triggers are ignored and counted,
so the same emergency can never spam the contact.

---------------------------------------------------------------------------

## 4. WhatsApp setup (Meta WhatsApp Cloud API - official)

The code uses `POST https://graph.facebook.com/<version>/<PHONE_NUMBER_ID>/messages` with a Bearer token.
**It is not active until you complete these steps and a real test succeeds.**

1. Create a Meta developer account and an app of type **Business**; add the **WhatsApp** product.
2. In *WhatsApp > API Setup* note the **Phone number ID** (a test number is provided) and generate an **access token**.
   The temporary token expires in ~24 h; for permanent use create a **System User** token with
   `whatsapp_business_messaging` permission.
3. **Recipient / opt-in.** The emergency contact must agree to receive these messages. With the free test number you
   must add their number under *To* (recipient list) and they confirm a code. Production use requires your own
   verified business phone number and an opted-in recipient.
4. **Template (required).** WhatsApp only allows free-form text within 24 h after the *recipient* last messaged you.
   An emergency alert may arrive at any time, so the default mode uses an **approved template**. In
   *WhatsApp Manager > Message templates* create a **Utility** template named `silent_sos_alert`, language `English (US)`,
   body exactly:
   ```
   SILENT SOS EMERGENCY ALERT

   A possible emergency situation has been detected by the Silent SOS monitoring system.

   Detection type: {{1}}
   Detection time: {{2}}

   Please check on the individual immediately.

   Location: {{3}}

   This is an automated emergency notification.
   ```
   Wait until its status is **Approved** (the same text is in `notifications/whatsapp_alert.py` as `TEMPLATE_BODY_EXAMPLE`).
   Meta may re-categorise or reject templates; if so adjust the wording and `WHATSAPP_TEMPLATE_NAME`.
5. Edit `.env`:
   ```
   WHATSAPP_ACCESS_TOKEN=...            # never share or commit this
   WHATSAPP_PHONE_NUMBER_ID=...
   WHATSAPP_RECIPIENT=919876543210      # digits, country code, no +
   LOCATION_TEXT=Flat 12, Hazratganj, Lucknow
   ```
6. **Test**, first simulated, then real:
   ```
   python main.py --test-whatsapp            # dry run, prints the message
   python main.py --test-whatsapp --live     # sends ONE test message to WHATSAPP_RECIPIENT
   ```
   Only after the real test message arrives on the contact's phone is WhatsApp truly working. Errors (expired token,
   recipient not allowed, template not approved, no network) are shown in plain words in the terminal / history.
7. For normal use set `SILENTSOS_DRY_RUN=0` in `.env` (or start with `--live`).

Pricing, rate limits and API versions are set by Meta and change; check the official WhatsApp Business Platform docs.
(Twilio's WhatsApp API is a possible alternative; it was not implemented.)

---------------------------------------------------------------------------

## 5. Project layout

```
main.py                         single entry point
silentsos_extractor_corrected.py  YOUR original recorder (kept, run with --record)
legacy/silentsos_fullscreen_dashboard_original.py   your original dashboard, untouched
interface/existing_interface.py   your dashboard, integrated with detection
interface/runtime.py            camera/MediaPipe worker thread, CSV replay source
detection/features.py           SHARED feature code (training AND live)
detection/{hand_detection,pose_detection,activity_recognition}.py
detection/{sos_detection,fall_detection,immobility_detection}.py
detection/emergency_manager.py, detection/engine.py
notifications/whatsapp_alert.py
training/{data_preprocessing,train_model,evaluate_model,evaluate_rules,evaluate_sos_temporal}.py
models/                         trained models + preprocessors + model_metadata.json
reports/                        evaluation reports
data/other_training_datasets/   your CSV files
logs/emergency_history.csv      created on first emergency; logs/silentsos.log
tests/                          scenario tests
```
Your separate recording files stay valid: the recorder's CSV format is unchanged, so new recordings dropped into
`data/` (or `data/other_training_datasets/`) are picked up by `python main.py --train`.

---------------------------------------------------------------------------

## 6. Testing

```
python -m unittest discover -s tests -v
```
29 scenario tests with synthetic landmark sequences and a fake clock (no camera, no network, no real messages):
sustained vs. single-frame SOS, flicker, gaps; countdown, cancel, cooldown/duplicate prevention; fall + immobility,
slow lying down, sitting/bending, getting up, leaving view; WhatsApp success / 4xx / network failure / dry-run
(network call mocked); training-vs-live feature parity; pause; end-to-end engine runs.

More checks: `python -m training.evaluate_rules` (replays your recordings through the fall detector),
`python -m training.evaluate_sos_temporal` (SOS verifier on out-of-fold probabilities),
`python main.py --demo-csv <file>` (whole app, no camera).

**What could NOT be tested here** (no webcam, display or WhatsApp credentials in the build environment):
live camera capture and the on-screen window on your machine, MediaPipe on live frames, a real WhatsApp delivery,
Windows-specific behaviour (MSMF camera backend, full-screen size). The CSV replay and the render check exercise the same
code except for the camera and MediaPipe steps. You must run the real-camera and real-WhatsApp checks yourself (section 1 and 4).

---------------------------------------------------------------------------

## 7. Where information came from

* **From your project:** recorder and dashboard code, CSV schema, MediaPipe Holistic API usage, camera settings,
  class names, all training data.
* **From research (limited web lookup):** the WhatsApp Cloud API message endpoint, template requirement outside the
  24 h window and opt-in (Meta developer docs); fall-detection literature that uses body-angle / bounding-box aspect
  ratio / sudden movement and a following period of inactivity (e.g. Planinc & Kampel 2012; Alam et al., arXiv 2401.01587;
  a pose-based CPU fall detector, arXiv 2503.19501). No external dataset was used or claimed.
* **My own decisions:** feature design, hand-only SOS model, thresholds, verifier and state machines, countdown /
  cooldown logic, UI additions. They are tuned on your recordings and need re-checking in your setup.

## 8. Measured results (your recordings, out-of-fold; details in `reports/`)

* **SOS hand model** (histogram gradient boosting): per-frame precision 0.72 / recall 0.61 (grouped CV). Holding out a whole
  session, per-frame recall at the 0.8 threshold was 0.18 - 0.67, which is why verification is temporal.
* **SOS verifier** at the defaults (0.80 / 2 s / 85 %): triggered on all 3 SOS recordings that contain visible hands
  (median 4.2 s from gesture start); the 4th SOS sequence had no detected hands. On ~54 min of non-SOS recordings it
  produced about **3 false countdowns per hour** - each one can be cancelled before any message is sent.
  Only 3-4 SOS sequences exist, so these figures are indicative.
* **Fall rules:** zero alerts on standing/walking/sitting/bending/picking-up/SOS recordings; 2 of 6 `simulated_fall`
  sequences alert (others recover before 10 s); **2 of 4 deliberate `lying_down` sequences also alert** (see limitations).
* **Activity model** (random forest, no camera-placement features): macro-F1 only about **0.34** on unseen sequences.
  Treat the activity label as informational; no alert uses it.

## 9. Known limitations

* One participant, few sequences per class: cross-sequence accuracy of the 9-class activity model is low (see report);
  it is informational only.
* The SOS model was trained on a limited number of gesture recordings; per-frame recall on unseen sessions is moderate,
  which is why verification is temporal. Re-record the gesture in your final room/camera position and retrain.
* A fast, deliberate drop to the floor followed by lying still looks like a fall; the countdown/cancel is the safeguard.
* Single person only (first detected person is used). Lighting, occlusion, camera angle and distance change accuracy.
* Alerts need power, a running computer, a working camera and internet.

## Quick start for a demo (Windows)

```
.venv\Scripts\activate
python main.py --windowed --camera 1        # live camera (default inline mode)
python main.py --windowed --camera 0        # if the laptop camera is wanted
python main.py --threaded --windowed        # background-thread vision (alternative)
python main.py --windowed --demo-csv data\other_training_datasets\silentsos_dataset.csv --demo-sequence 1
```
The last command replays a recorded sequence: a backup demo that needs no camera.
Keys: Q/Esc quit, C cancel countdown, S send now, P pause monitoring, T test notification.
Native crashes are written to `logs/crash.txt`; normal logs to `logs/silentsos.log`.
`holistic_landmarker.task` must sit next to `main.py`.

## Emergency contacts (up to 5 WhatsApp numbers)
Press **N** (or click "+ ADD PHONE NUMBER") on the dashboard, type the number, press Enter. Click **x** to remove one.
The list is saved in `contacts.json`. An alert goes to EVERY number; the WhatsApp row shows e.g. "SENT TO 2/3 NUMBERS".
With Meta's free test number, each recipient must first be added and verified under WhatsApp -> API Setup -> "To" (max 5),
and must have messaged the test number in the last 24 h for plain-text mode. "Accepted" means Meta took the request, not that the phone received it.

## Telegram backup channel (optional)
Alerts can also go to Telegram (no approval, no 24-hour window). Create a bot with @BotFather, put the token in `.env`
(`TELEGRAM_BOT_TOKEN`), have each person open the bot and press Start, run `python main.py --telegram-setup` and paste the
printed ids into `TELEGRAM_CHAT_IDS`. Alerts then go to WhatsApp AND Telegram.

## Phone call alert (optional)
With Twilio credentials in `.env` (TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN / TWILIO_FROM_NUMBER), a confirmed emergency also PLACES A
PHONE CALL to every number in the contact list; a voice reads the alert twice. Trial accounts can only call numbers verified in the Twilio console.

### Twilio TRIAL accounts: TwiML Bin (needed for the spoken alert)
Trial accounts cannot send the spoken text inline. Quick test: set `TWILIO_TWIML_URL=demo` (Twilio's sample voice) to check calls ring.
For the real alert: Twilio Console -> Develop/Builder tools -> TwiML Bins -> Create. Friendly name `silentsos`, content:
```
<Response><Say voice="alice" language="en-IN">{{Message}}</Say><Pause length="1"/><Say voice="alice" language="en-IN">{{Message}}</Say></Response>
```
Save, copy the bin URL into `TWILIO_TWIML_URL`.

Trial accounts cannot create TwiML Bins ("not available on a Trial account"). Use `TWILIO_TWIML_URL=echo` instead: the alert text is
passed in the address to Twilio's free "echo" Twimlet, which speaks it. (If it fails, upgrading the Twilio account removes the restriction.)

## Voice assistant (Windows)
On detection SilentSOS says "Emergency detected. Calling in 10 seconds. Say cancel to stop."
During the countdown say **cancel** (or **stop**) to cancel the call, or **call now** to call at once.
Uses Windows built-in speech (no installs); needs a microphone. Disable with `VOICE_ASSISTANT=0`.
The dashboard footer shows `VOICE: LISTENING`. Buttons/keys (C / S) always work too.
