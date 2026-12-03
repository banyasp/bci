#This file reads the authors' per-second game data and writes possessions.csv, with one 
#row per win-probability change and a 1 on each of the 40 exciting moments (changes of 10 points or more)
import numpy as np
import pandas as pd

# ======================= SETTINGS =======================
PER_SECOND_CSV = "g1_per_second_9games.csv"
OUTPUT_CSV = "possessions.csv"
EVENT_RULE = "fixed"     # "fixed" (abs_dwp >= FIXED_CUTOFF) or "top10" (top fraction per game)
FIXED_CUTOFF = 0.10      # 10 percentage points
TOP_FRACTION = 0.10
# ========================================================


def top_frac(g):
    """1 for the top TOP_FRACTION of updates in one game (at least 1 per game)."""
    k = max(1, int(round(TOP_FRACTION * len(g))))
    return (g["abs_dwp"] >= g["abs_dwp"].nlargest(k).min()).astype(int)


def build_possessions():
    sec = pd.read_csv(PER_SECOND_CSV).sort_values(["game", "time_s"]).reset_index(drop=True)
    print(sec.shape, "| seconds per game:", sec.groupby("game").size().to_dict())

    # One row per win-probability update
    sec["wp"] = sec["wp_home"] / 100                       # percent -> 0-1
    sec["wp_before"] = sec.groupby("game")["wp"].shift(1)  # value one second earlier
    upd = sec[sec["surprise_abs_dwp"] > 0].copy()          # seconds where WP changed

    plays = {"free_throw": "free throw", "two_pt": "2 pt", "three_pt": "3 pt",
             "dunk": "dunk", "turnover": "turnover"}
    upd["play"] = upd.apply(lambda r: ", ".join(v for k, v in plays.items() if r[k] == 1), axis=1)

    upd["wp_after"] = upd["wp"]
    upd["dwp"] = upd["wp_after"] - upd["wp_before"]
    upd["abs_dwp"] = upd["dwp"].abs()

    # Check: matches the authors' own surprise column
    assert np.allclose(upd["abs_dwp"] * 100, upd["surprise_abs_dwp"], atol=1e-6)
    print(len(upd), "updates")

    # Labels and direction
    upd["event_fixed"] = (upd["abs_dwp"] >= FIXED_CUTOFF - 1e-9).astype(int)
    upd["event_top10"] = upd.groupby("game", group_keys=False)[["abs_dwp"]].apply(top_frac)
    upd["event"] = upd["event_fixed"] if EVENT_RULE == "fixed" else upd["event_top10"]
    upd["direction"] = (np.sign(upd["wp_before"] - 0.5) * np.sign(upd["dwp"])).astype(int)

    cols = ["game", "home", "visitor", "time_s", "possession_num", "play",
            "wp_before", "wp_after", "dwp", "abs_dwp",
            "event", "event_fixed", "event_top10", "direction"]
    out = upd[cols].round(4).reset_index(drop=True)

    # Summary and save
    print(out.groupby(["game", "home"]).agg(updates=("event", "size"),
          event_fixed=("event_fixed", "sum"), event_top10=("event_top10", "sum"),
          max_abs_dwp=("abs_dwp", "max")).to_string(), "\n")
    ev = out[out.event == 1]
    print(f"Main rule '{EVENT_RULE}': {len(ev)} events | directions:",
          ev["direction"].value_counts().to_dict())

    out.to_csv(OUTPUT_CSV, index=False)
    print("Saved", OUTPUT_CSV)
    return out


if __name__ == "__main__":
    build_possessions()
