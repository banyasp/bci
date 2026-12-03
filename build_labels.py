# turns possessions.csv into 0/1 label arrays for each game, one per second and one per 5-second window, and checks that their 
#lengths match Dylan's pupil and feature arrays.

import os
import numpy as np
import pandas as pd

# ======================= SETTINGS =======================
POSSESSIONS_CSV = "possessions.csv"
PER_SECOND_CSV = "g1_per_second_9games.csv"
OUTPUT_DIR = os.path.join("data", "labels")

# Which possessions.csv column marks an event:
#   "event"        main target: |dWP| >= 0.10 (40 events, games 7 and 9 have none)
#   "event_top10"  comparison: top 10% of WP updates within each game
LABEL_COLUMN = "event"

# Dylan's settings
WINDOW_S = 5            # sliding-window length, seconds
STEP_S = 1              # how far each window moves, seconds
PUPIL_HZ = 20           # his pupil sampling rate
DYLAN_PUPIL_FILE = os.path.join("data", "processed", "pupil_game{game}.npy")   # "{game}" -> 1..9
DYLAN_FEATURES_FILE = os.path.join("data", "processed", "features_game{game}.npy")

# Extra seconds of 1s after each event (pupil lag). 0 = just the event's second.
WIDEN_AFTER_S = 0

# Backup game lengths in seconds (from subtask 1), used if PER_SECOND_CSV isn't uploaded
GAME_LENGTH_S = {1: 374, 2: 411, 3: 442, 4: 413, 5: 376, 6: 329, 7: 346, 8: 453, 9: 354}
# ========================================================


def video_lengths():
    if os.path.exists(PER_SECOND_CSV):
        ps = pd.read_csv(PER_SECOND_CSV)
        return ps.groupby("game")["time_s"].max().add(1).astype(int).to_dict()
    return GAME_LENGTH_S


def second_labels(event_times, length_s):
    """0/1 per second. A 1 at each event's second (plus WIDEN_AFTER_S seconds after it)."""
    labels = np.zeros(length_s, dtype=np.int8)
    placed = 0
    for t in event_times:
        t = int(t)
        if 0 <= t < length_s:
            labels[t : t + 1 + WIDEN_AFTER_S] = 1
            placed += 1
    return labels, placed


def window_labels(labels):
    """Window k covers seconds k*STEP_S .. k*STEP_S + WINDOW_S - 1. It's 1 if any event is inside."""
    starts = range(0, len(labels) - WINDOW_S + 1, STEP_S)
    return np.array([labels[s : s + WINDOW_S].max() for s in starts], dtype=np.int8)


def check(path, expected, axis):
    """Compare one dimension of Dylan's array with the length we expect."""
    if not os.path.exists(path):
        return "no file"
    actual = np.load(path).shape[axis]
    return "OK" if actual == expected else f"MISMATCH ({actual} vs {expected})"


def build_labels():
    poss = pd.read_csv(POSSESSIONS_CSV)
    lengths = video_lengths()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = []

    for game in sorted(poss["game"].unique()):
        g = poss[poss["game"] == game]
        event_times = g.loc[g[LABEL_COLUMN] == 1, "time_s"]

        sec, placed = second_labels(event_times, lengths[game])
        win = window_labels(sec)
        np.save(os.path.join(OUTPUT_DIR, f"labels_game{game}.npy"), sec)
        np.save(os.path.join(OUTPUT_DIR, f"labels_windows_game{game}.npy"), win)

        rows.append({
            "game": game,
            "teams": f"{g['home'].iloc[0]} vs {g['visitor'].iloc[0]}",
            "seconds": len(sec),
            "events": placed,
            "windows": len(win),
            "windows_with_event": int(win.sum()),
            # pupil: (16, seconds*20) -> check last axis; features: (16, windows, 3) -> axis 1
            "pupil_check": check(DYLAN_PUPIL_FILE.format(game=game), len(sec) * PUPIL_HZ, -1),
            "features_check": check(DYLAN_FEATURES_FILE.format(game=game), len(win), 1),
        })

    summary = pd.DataFrame(rows)
    print(f"Label column: {LABEL_COLUMN} | {WINDOW_S} s windows every {STEP_S} s"
          f" | widen after event: {WIDEN_AFTER_S} s\n")
    print(summary.to_string(index=False))
    print(f"\nTotal events placed: {summary['events'].sum()} of {int((poss[LABEL_COLUMN] == 1).sum())}")
    if summary[["pupil_check", "features_check"]].apply(lambda c: c.str.startswith("MISMATCH")).any().any():
        print("WARNING: some lengths don't match Dylan's arrays.")
    summary.to_csv(os.path.join(OUTPUT_DIR, "label_summary.csv"), index=False)
    return summary


if __name__ == "__main__":
    build_labels()
