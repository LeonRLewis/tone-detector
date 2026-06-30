#!/usr/bin/env python3
"""
tone_detector.py — detect a trained sequence of audio tones and fire alerts.

Modes:
  list-devices    Print available audio input devices.
  train           Build a detection profile from a WAV file or live recording.
  detect          Continuously monitor a microphone for the tone sequence.

Train examples:
  python tone_detector.py train --file chime.wav --profile chime.json
  python tone_detector.py train --profile chime.json --device 1

Detect examples:
  python tone_detector.py detect --profile chime.json
  python tone_detector.py detect --profile chime.json \\
      --log-file /var/log/tone_detector.log \\
      --mattermost-url https://mattermost.example.com \\
      --mattermost-token $MATTERMOST_BOT_TOKEN \\
      --mattermost-channel-id abc123

Custom alert handlers:
  Edit register_handlers() near the bottom of this file.
  Each handler is a callable: fn(event: dict) -> None
  event keys: timestamp (ISO8601), profile_name (str), recording_path (str|None)

Requirements:
  pip install sounddevice numpy requests
"""

import argparse
import collections
import json
import logging
import os
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

# ── constants ─────────────────────────────────────────────────────────────────

SAMPLE_RATE = 44100
CHANNELS = 1
DTYPE = np.float32

CHUNK_MS = 50
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_MS / 1000)

# Minimum frequency to consider (below this is typically mains hum / fan rumble)
MIN_FREQ_HZ = 150.0

# Minimum SNR above noise floor to consider a frequency "present"
MIN_SNR_DB = 6.0

# Rolling noise floor estimation window
NOISE_FLOOR_WINDOW_S = 5.0

# Audio captured before and after a detection event
PRE_RECORD_S = 3.0
POST_RECORD_S = 3.0

# Default profile tolerances
DEFAULT_TOLERANCE_PCT = 7.0
DEFAULT_MIN_DURATION_MS = 80
DEFAULT_MAX_GAP_MS = 3000

# ── logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("tone_detector")


# ── audio utilities ───────────────────────────────────────────────────────────

def dominant_freq(chunk: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Return (peak_frequency_hz, rms_amplitude) for an audio chunk."""
    windowed = chunk * np.hanning(len(chunk))
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(chunk), d=1.0 / sample_rate)

    mask = freqs >= MIN_FREQ_HZ
    spec = spectrum[mask]
    freq_bins = freqs[mask]

    if len(spec) == 0 or spec.max() == 0:
        return 0.0, 0.0

    peak_idx = int(np.argmax(spec))
    rms = float(np.sqrt(np.mean(chunk ** 2)))
    return float(freq_bins[peak_idx]), rms


def freq_matches(detected: float, target: float, tolerance_pct: float) -> bool:
    if target <= 0:
        return False
    return abs(detected - target) / target <= tolerance_pct / 100.0


def load_wav_mono(path: str) -> tuple[np.ndarray, int]:
    """Load a WAV file and return (mono_float32_array, sample_rate)."""
    with wave.open(path) as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        data = data.reshape(-1, nch).mean(axis=1)
    return data, sr


def save_wav(chunks: list[np.ndarray], path: str):
    audio = np.concatenate(chunks).flatten()
    audio_i16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_i16.tobytes())


# ── tone event extraction ─────────────────────────────────────────────────────

def extract_tone_events(audio: np.ndarray, sample_rate: int) -> list[dict]:
    """
    Segment audio into discrete tone events: sustained periods of a dominant
    frequency above the estimated noise floor.

    Returns a list of dicts: {freq_hz, start_s, duration_ms}
    """
    chunk_size = int(sample_rate * CHUNK_MS / 1000)

    # Estimate noise floor from the quietest 20th percentile of chunks
    rms_vals = [
        float(np.sqrt(np.mean(audio[i:i + chunk_size] ** 2)))
        for i in range(0, len(audio) - chunk_size, chunk_size)
    ]
    noise_rms = float(np.percentile(rms_vals, 20)) if rms_vals else 0.001
    threshold = noise_rms * (10 ** (MIN_SNR_DB / 20.0))

    events = []
    current_freq: Optional[float] = None
    tone_start: Optional[float] = None
    freq_buf: list[float] = []

    for i in range(0, len(audio) - chunk_size, chunk_size):
        chunk = audio[i:i + chunk_size]
        t = i / sample_rate
        freq, rms = dominant_freq(chunk, sample_rate)

        if rms > threshold and freq > MIN_FREQ_HZ:
            if current_freq is None:
                current_freq = freq
                tone_start = t
                freq_buf = [freq]
            elif abs(freq - current_freq) / max(current_freq, 1) < 0.10:
                freq_buf.append(freq)
            else:
                dur = (t - tone_start) * 1000
                if dur >= DEFAULT_MIN_DURATION_MS:
                    events.append({
                        "freq_hz": float(np.median(freq_buf)),
                        "start_s": tone_start,
                        "duration_ms": dur,
                    })
                current_freq = freq
                tone_start = t
                freq_buf = [freq]
        else:
            if current_freq is not None:
                dur = (t - tone_start) * 1000
                if dur >= DEFAULT_MIN_DURATION_MS:
                    events.append({
                        "freq_hz": float(np.median(freq_buf)),
                        "start_s": tone_start,
                        "duration_ms": dur,
                    })
            current_freq = None
            tone_start = None
            freq_buf = []

    return events


# ── list-devices mode ─────────────────────────────────────────────────────────

def cmd_list_devices(_args):
    print("Available audio input devices:\n")
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            print(f"  [{i:2d}]  {dev['name']}  "
                  f"({dev['max_input_channels']} ch, {dev['default_samplerate']:.0f} Hz)")
    print()


# ── train mode ────────────────────────────────────────────────────────────────

def cmd_train(args):
    print("=== Tone Profile Training ===\n")

    if args.file:
        print(f"Analyzing: {args.file}")
        audio, sr = load_wav_mono(args.file)
    else:
        print(f"Recording {args.duration}s from device {args.device or 'default'}.")
        print("Play your tones in sequence now...\n")
        input("Press Enter to start recording...")
        rec = sd.rec(
            int(args.duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            device=args.device,
        )
        sd.wait()
        print("Done.\n")
        audio = rec.flatten()
        sr = SAMPLE_RATE

    events = extract_tone_events(audio, sr)

    if not events:
        print(
            "No tones detected above the noise floor.\n"
            "Tips:\n"
            "  - Play the tones louder / closer to the mic\n"
            f"  - Lower --snr-db (currently {MIN_SNR_DB} dB)\n"
            "  - Use list-devices to confirm the right input device"
        )
        sys.exit(1)

    print(f"Detected {len(events)} tone event(s):\n")
    for i, ev in enumerate(events):
        print(f"  [{i + 1:2d}]  {ev['freq_hz']:7.1f} Hz   "
              f"start={ev['start_s']:5.2f}s   dur={ev['duration_ms']:5.0f} ms")

    print()
    selection = input(
        "Enter tone numbers to include in the profile (e.g. 2,7,9,11,16  or 'all'): "
    ).strip()

    if selection.lower() == "all":
        chosen = events
    else:
        try:
            indices = [int(x.strip()) - 1 for x in selection.split(",")]
            chosen = [events[i] for i in indices]
        except (ValueError, IndexError) as e:
            print(f"Invalid selection: {e}")
            sys.exit(1)

    if not chosen:
        print("No tones selected. Exiting.")
        sys.exit(1)

    print(f"\nBuilding profile from {len(chosen)} tone(s):")
    for i, ev in enumerate(chosen):
        print(f"  [{i + 1}]  {ev['freq_hz']:.1f} Hz  ({ev['duration_ms']:.0f} ms)")

    tol_input = input(f"\nFrequency tolerance % (default {DEFAULT_TOLERANCE_PCT}): ").strip()
    tolerance_pct = float(tol_input) if tol_input else DEFAULT_TOLERANCE_PCT

    gap_input = input(f"Max gap between tones ms (default {DEFAULT_MAX_GAP_MS}): ").strip()
    max_gap_ms = int(gap_input) if gap_input else DEFAULT_MAX_GAP_MS

    profile = {
        "name": Path(args.profile).stem,
        "tones": [
            {
                "freq_hz": ev["freq_hz"],
                "min_duration_ms": max(int(ev["duration_ms"] * 0.5), DEFAULT_MIN_DURATION_MS),
                "tolerance_pct": tolerance_pct,
            }
            for ev in chosen
        ],
        "max_gap_ms": max_gap_ms,
    }

    with open(args.profile, "w") as f:
        json.dump(profile, f, indent=2)
    print(f"\nProfile '{profile['name']}' saved to {args.profile}.")


# ── alert handlers ────────────────────────────────────────────────────────────

class FileLogHandler:
    """Append a timestamped line to a log file on each detection."""

    def __init__(self, log_path: str):
        self.log_path = log_path

    def __call__(self, event: dict):
        line = (
            f"{event['timestamp']}  "
            f"profile={event['profile_name']}  "
            f"recording={event.get('recording_path') or 'none'}\n"
        )
        with open(self.log_path, "a") as f:
            f.write(line)
        log.info("Logged detection to %s", self.log_path)


class MattermostHandler:
    """Post a message to a Mattermost channel via the REST API."""

    def __init__(self, url: str, token: str, channel_id: str):
        self.url = url.rstrip("/")
        self.token = token
        self.channel_id = channel_id

    def __call__(self, event: dict):
        import requests

        lines = [
            f":bell: **Tone sequence detected** — profile: `{event['profile_name']}`",
            f"Time: {event['timestamp']}",
        ]
        if event.get("recording_path"):
            lines.append(f"Recording: `{event['recording_path']}`")

        resp = requests.post(
            f"{self.url}/api/v4/posts",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            json={"channel_id": self.channel_id, "message": "\n".join(lines)},
            timeout=10,
        )
        if resp.ok:
            log.info("Mattermost alert sent to channel %s", self.channel_id)
        else:
            log.warning("Mattermost alert failed: %s — %s", resp.status_code, resp.text[:200])


def register_handlers(args) -> list[Callable]:
    """
    Return the list of active alert handlers for a detect run.

    To add a custom handler, append it here:
      handlers.append(my_handler)  # must be callable: fn(event: dict) -> None
    """
    handlers: list[Callable] = []

    if args.log_file:
        handlers.append(FileLogHandler(args.log_file))

    mm_url = args.mattermost_url or os.environ.get("MATTERMOST_URL", "")
    mm_token = args.mattermost_token or os.environ.get("MATTERMOST_BOT_TOKEN", "")
    mm_channel = args.mattermost_channel_id or os.environ.get("MATTERMOST_CHANNEL_ID", "")

    if mm_url and mm_token and mm_channel:
        handlers.append(MattermostHandler(mm_url, mm_token, mm_channel))

    # ── Add custom handlers below ─────────────────────────────────────────────
    # Example:
    #   handlers.append(WebhookHandler("https://my-other-service/notify"))
    # ─────────────────────────────────────────────────────────────────────────

    return handlers


# ── detect mode ───────────────────────────────────────────────────────────────

def cmd_detect(args):
    with open(args.profile) as f:
        profile = json.load(f)

    handlers = register_handlers(args)
    if not handlers:
        log.warning("No alert handlers configured — detections will only be logged here.")

    recordings_dir = Path(args.recordings_dir)
    recordings_dir.mkdir(parents=True, exist_ok=True)

    tones = profile["tones"]
    max_gap_ms = profile.get("max_gap_ms", DEFAULT_MAX_GAP_MS)
    n_tones = len(tones)

    log.info("Profile '%s' — %d tone(s), max gap %d ms", profile.get("name"), n_tones, max_gap_ms)
    log.info("Monitoring on device %s (Ctrl+C to stop)", args.device or "default")

    # Pre-roll circular buffer
    pre_roll_len = int(PRE_RECORD_S * SAMPLE_RATE / CHUNK_SIZE) + 1
    pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=pre_roll_len)

    # Adaptive noise floor
    noise_history: collections.deque[float] = collections.deque(
        maxlen=int(NOISE_FLOOR_WINDOW_S * 1000 / CHUNK_MS)
    )
    noise_floor_rms = 0.001

    # Tone tracking
    cur_freq: Optional[float] = None
    tone_start: Optional[float] = None
    freq_buf: list[float] = []

    # Sequence state
    seq_idx = 0
    last_tone_end: Optional[float] = None

    # Post-match state
    post_chunks: list[np.ndarray] = []
    post_remaining = 0
    match_pre_roll: list[np.ndarray] = []
    match_time: Optional[str] = None

    def on_tone(freq_hz: float, duration_ms: float, end_t: float):
        nonlocal seq_idx, last_tone_end, post_remaining, match_pre_roll, match_time, post_chunks

        # Gap timeout resets the sequence
        if seq_idx > 0 and last_tone_end is not None:
            gap_ms = (end_t - last_tone_end) * 1000
            if gap_ms > max_gap_ms:
                log.debug("Gap %.0f ms > max %.0f ms — reset", gap_ms, max_gap_ms)
                seq_idx = 0
                last_tone_end = None

        expected = tones[seq_idx]
        freq_ok = freq_matches(freq_hz, expected["freq_hz"], expected["tolerance_pct"])
        dur_ok = duration_ms >= expected.get("min_duration_ms", DEFAULT_MIN_DURATION_MS)

        if freq_ok and dur_ok:
            seq_idx += 1
            last_tone_end = end_t
            log.info("Tone %d/%d: %.1f Hz (%.0f ms)", seq_idx, n_tones, freq_hz, duration_ms)

            if seq_idx == n_tones:
                match_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                log.info("*** SEQUENCE MATCHED at %s ***", match_time)
                match_pre_roll = list(pre_roll)
                post_chunks = []
                post_remaining = int(POST_RECORD_S * SAMPLE_RATE / CHUNK_SIZE)
                seq_idx = 0
                last_tone_end = None
        elif freq_ok and not dur_ok:
            # Right frequency but held too briefly — likely a stutter/transient.
            # Don't reset; the full-duration version will follow.
            log.debug("Freq match but too short (%.0f ms < %.0f ms) — skipping",
                      duration_ms, expected.get("min_duration_ms", DEFAULT_MIN_DURATION_MS))
        else:
            # Different frequency entirely.
            # Only check if it matches the first tone (re-start); otherwise ignore.
            # Sequence counter only resets via gap timeout, not via unrelated tones —
            # this prevents chime "filler" notes between target tones from breaking the match.
            exp0 = tones[0]
            if (freq_matches(freq_hz, exp0["freq_hz"], exp0["tolerance_pct"])
                    and duration_ms >= exp0.get("min_duration_ms", DEFAULT_MIN_DURATION_MS)):
                log.debug("Restart: %.1f Hz matches tone[0]", freq_hz)
                seq_idx = 1
                last_tone_end = end_t
            else:
                log.debug("Unrelated tone %.1f Hz — ignoring (seq_idx stays %d)", freq_hz, seq_idx)

    def fire_alerts():
        nonlocal match_time
        rec_path = None
        all_chunks = match_pre_roll + post_chunks
        if all_chunks:
            ts_safe = match_time.replace(":", "-").replace("T", "_").rstrip("Z")
            rec_path = str(recordings_dir / f"detection_{ts_safe}.wav")
            save_wav(all_chunks, rec_path)
            log.info("Recording saved: %s", rec_path)

        event = {
            "timestamp": match_time,
            "profile_name": profile.get("name", "unknown"),
            "recording_path": rec_path,
        }
        for handler in handlers:
            try:
                handler(event)
            except Exception as exc:
                log.error("Handler %s failed: %s", type(handler).__name__, exc)
        match_time = None

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=CHUNK_SIZE,
            device=args.device,
        ) as stream:
            while True:
                chunk, _ = stream.read(CHUNK_SIZE)
                chunk = chunk.flatten()
                now = time.monotonic()

                freq, rms = dominant_freq(chunk, SAMPLE_RATE)

                # Update adaptive noise floor using quiet chunks
                if rms < noise_floor_rms * 4 or len(noise_history) < 10:
                    noise_history.append(rms)
                    noise_floor_rms = float(np.percentile(list(noise_history), 30))

                threshold = noise_floor_rms * (10 ** (MIN_SNR_DB / 20.0))
                active = rms > threshold and freq > MIN_FREQ_HZ

                # Always buffer for pre-roll
                pre_roll.append(chunk.copy())

                # Accumulate post-match recording
                if post_remaining > 0:
                    post_chunks.append(chunk.copy())
                    post_remaining -= 1
                    if post_remaining == 0:
                        fire_alerts()

                # Tone tracking state machine
                if active:
                    if cur_freq is None:
                        cur_freq = freq
                        tone_start = now
                        freq_buf = [freq]
                    elif abs(freq - cur_freq) / max(cur_freq, 1) < 0.10:
                        freq_buf.append(freq)
                    else:
                        dur = (now - tone_start) * 1000
                        on_tone(float(np.median(freq_buf)), dur, now)
                        cur_freq = freq
                        tone_start = now
                        freq_buf = [freq]
                else:
                    if cur_freq is not None:
                        dur = (now - tone_start) * 1000
                        on_tone(float(np.median(freq_buf)), dur, now)
                        cur_freq = None
                        tone_start = None
                        freq_buf = []

    except KeyboardInterrupt:
        log.info("Stopped.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Detect a trained sequence of audio tones and fire alerts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    # list-devices
    sub.add_parser("list-devices", help="Print available audio input devices.")

    # train
    p_train = sub.add_parser("train", help="Build a detection profile.")
    p_train.add_argument("--profile", default="profile.json",
                         help="Output profile JSON (default: profile.json).")
    p_train.add_argument("--file", default=None, metavar="WAV",
                         help="Analyze an existing WAV file instead of recording live.")
    p_train.add_argument("--device", type=int, default=None,
                         help="Input device index for live recording (see list-devices).")
    p_train.add_argument("--duration", type=float, default=15.0,
                         help="Seconds to record in live mode (default: 15).")

    # detect
    p_detect = sub.add_parser("detect", help="Continuously monitor for the tone sequence.")
    p_detect.add_argument("--profile", default="profile.json",
                          help="Profile JSON to load (default: profile.json).")
    p_detect.add_argument("--device", type=int, default=None,
                          help="Input device index (see list-devices).")
    p_detect.add_argument("--recordings-dir", default="./recordings",
                          help="Directory for event recordings (default: ./recordings).")
    p_detect.add_argument("--log-file", default=None,
                          help="Append detection events to this file.")
    p_detect.add_argument("--mattermost-url", default=None,
                          help="Mattermost server URL (or set MATTERMOST_URL env var).")
    p_detect.add_argument("--mattermost-token", default=None,
                          help="Mattermost bot token (or set MATTERMOST_BOT_TOKEN env var).")
    p_detect.add_argument("--mattermost-channel-id", default=None,
                          help="Mattermost channel ID (or set MATTERMOST_CHANNEL_ID env var).")

    args = parser.parse_args()

    if args.mode == "list-devices":
        cmd_list_devices(args)
    elif args.mode == "train":
        cmd_train(args)
    elif args.mode == "detect":
        cmd_detect(args)


if __name__ == "__main__":
    main()
