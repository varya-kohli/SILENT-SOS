"""SilentSOS - single entry point.

    python main.py                       live camera + dashboard (TEST MODE: no real messages)
    python main.py --camera 0            choose camera index
    python main.py --windowed            not full screen
    python main.py --demo-csv FILE.csv   replay a recorded CSV through the whole app (no camera)
    python main.py --test-whatsapp       send/simulate ONE test notification and exit
    python main.py --train               train the models from data/ and exit
    python main.py --record              open the original data-collection program

Real WhatsApp messages are sent ONLY when SILENTSOS_DRY_RUN=0 in .env (or
--live is given) AND the WhatsApp credentials are configured.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_CRASH_FILE = None
sys.path.insert(0, str(ROOT))


def parse_args():
    ap = argparse.ArgumentParser(description="SilentSOS emergency detection system")
    ap.add_argument("--camera", type=int, help="camera index (default from .env / 1)")
    ap.add_argument("--windowed", action="store_true")
    ap.add_argument("--threaded", action="store_true", help="run vision in a background thread (default: inline)")
    ap.add_argument("--live", action="store_true", help="allow REAL WhatsApp messages (same as SILENTSOS_DRY_RUN=0)")
    ap.add_argument("--demo-csv", metavar="CSV", help="replay a recorded CSV instead of using the camera")
    ap.add_argument("--demo-sequence", type=int, help="only this sequence_id of the demo CSV")
    ap.add_argument("--demo-speed", type=float, default=1.0)
    ap.add_argument("--test-whatsapp", "--test-call", dest="test_whatsapp", action="store_true",
                    help="send/simulate ONE test alert (calls when ALERT_CHANNELS=call) and exit")
    ap.add_argument("--telegram-setup", action="store_true", help="list Telegram chat ids that messaged your bot")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--record", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    from utils.logging_config import setup_logging
    setup_logging()
    log = logging.getLogger("silentsos")
    try:    # native crashes (no Python traceback) get written to logs/crash.txt
        import faulthandler
        (ROOT / "logs").mkdir(exist_ok=True)
        global _CRASH_FILE
        _CRASH_FILE = open(ROOT / "logs" / "crash.txt", "w")
        faulthandler.enable(file=_CRASH_FILE, all_threads=True)
    except Exception:  # noqa: BLE001
        pass

    if args.train:
        from training import train_model, evaluate_model
        train_model.main()
        evaluate_model.main()
        return 0
    if args.record:
        return subprocess.call([sys.executable, str(ROOT / "silentsos_extractor_corrected.py")])

    from utils.configuration import Config, HISTORY_CSV
    cfg = Config.load()
    if args.camera is not None:
        cfg.camera_index = args.camera
    cfg.threaded_vision = args.threaded
    if args.live:
        cfg.dry_run = False
    if args.telegram_setup:
        from notifications.telegram_alert import setup_main
        return setup_main(cfg.telegram_bot_token)

    from notifications.whatsapp_alert import WhatsAppNotifier
    notifier = WhatsAppNotifier(cfg)

    if args.test_whatsapp:
        print("Mode:", "REAL SEND" if not cfg.dry_run else "TEST MODE (nothing is sent)")
        print(("Phone-call" if cfg.calls_only else "Alert channel") + " credentials configured:", cfg.whatsapp_configured)
        ok, status, detail = notifier.send_blocking("TEST NOTIFICATION (not a real emergency)", datetime.now())
        print(f"Result: {status} - {detail}")
        for number, ok, d in notifier.last_results:
            print(f"   ...{number[-4:]}  {'OK ' if ok else 'FAIL'}  {d}")
        print("Note: 'accepted' means Meta took the request; check the phone(s) to confirm delivery.")
        return 0 if ok else 1

    from detection.emergency_manager import EmergencyManager
    from detection.engine import SilentSOSEngine
    manager = EmergencyManager(cfg.confirmation_countdown_seconds, cfg.cooldown_after_sent_seconds,
                               cfg.cooldown_after_cancel_seconds, notifier=notifier,
                               history_path=HISTORY_CSV, dry_run=cfg.dry_run)
    engine = SilentSOSEngine(cfg, manager)
    if not (engine.activity.available and engine.hand.available):
        log.error("Trained models not found. Run:  python main.py --train")
    if cfg.dry_run:
        log.warning("TEST MODE: alerts are simulated, no call/message is sent.")
    elif not cfg.whatsapp_configured:
        log.warning("Live mode requested but alert credentials are missing - alerts will FAIL (check .env).")

    replay = None
    if args.demo_csv:
        from interface.runtime import CsvReplaySource
        replay = CsvReplaySource(args.demo_csv, args.demo_speed, args.demo_sequence)

    from interface import existing_interface
    existing_interface.run(cfg, engine, manager, notifier, replay=replay, windowed=args.windowed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
