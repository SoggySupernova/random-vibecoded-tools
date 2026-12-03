#!/usr/bin/env python3
"""
Replay a feedback log (from the UI or --log) through the planner, without any audio.

Each log line carries a summary of both songs. This rebuilds approximate song maps from those summaries,
runs the *current* planner on every pair, and compares its pick with what you rated:

  python replay_log.py feedback.jsonl            # score the planner against your verdicts
  python replay_log.py feedback.jsonl -v         # also show every pick

For each pair the targets are the transitions you rated "good" (a pair with no good entry is judged only
on avoiding the picks you rated "bad"). A pick "matches" a target if it enters B within one bar of the same
place, leaves A within one bar (or both are natural cuts) and uses the same kind of transition.
Use it after changing the planner's costs to see whether the change agrees with you.
"""
import argparse
import json
import sys

import numpy as np

from songmap import SongMap, plan_transition, from_dict, PLANNER_VERSION


def song_from_summary(s):
    """Exact song map if the log has one (logs made since planner v3), else an approximation from the summary."""
    if "map" in s:
        return from_dict(s["map"])
    return approx_song(s)


def approx_song(s):
    bar_s, nb = s["bar_s"], s["bars"]
    t_bar0 = (s["section_times_s"] or [s["audible_s"][0]])[0]
    down = t_bar0 + np.arange(nb) * bar_s
    t0, t1 = s["audible_s"]
    # beats with the tempo drifting linearly from start to end
    n_beats = int((t1 - t0) / (60.0 / max(s["bpm_start"], 1)))
    frac = np.linspace(0, 1, max(n_beats, 16))
    periods = 60.0 / (s["bpm_start"] + (s["bpm_end"] - s["bpm_start"]) * frac)
    beats = t0 + np.concatenate([[0], np.cumsum(periods[:-1])])
    en = np.asarray(s["energy_db_per_bar"], float)
    if len(en) != nb:
        en = np.resize(en, nb)
    return SongMap(
        dur=s["duration_s"], t0=t0, t1=t1, beats=beats, downbeats=down, bar_len=bar_s, energy=en, low=en.copy(),
        sections=np.asarray(s["section_bars"], int), intro_end=s["intro_end_bar"], outro_start=s["outro_start_bar"],
        key=s["key"], key_conf=s["key_conf"], starts_abruptly=s["starts_abruptly"], ends_abruptly=s["ends_abruptly"],
        start_level=s["start_level_db"], end_level=s["end_level_db"])


def kind(p):
    if p.get("gapless"):
        return "gapless"
    return "cut" if p["volume"] == "cut" else "blend"


def matches(pick, tgt, bar_a, bar_b, strict=False):
    if tgt.get("gapless") or pick.get("gapless"):
        return bool(tgt.get("gapless") and pick.get("gapless"))
    if kind(pick) != kind(tgt):
        return False
    if strict and not (pick["natural_cut"] and tgt["natural_cut"]) and (
            pick["bars"] != tgt["bars"] or pick["volume"] != tgt["volume"]):
        return False
    both_nat = pick["natural_cut"] and tgt["natural_cut"]
    if not both_nat:
        if abs(pick["enter_b_s"] - tgt["enter_b_s"]) > bar_b * 1.25:
            return False
        if abs(pick["leave_a_s"] - tgt["leave_a_s"]) > bar_a * 1.25:
            return False
    return True


def describe(p):
    if p.get("gapless"):
        return "gapless join"
    if p["natural_cut"]:
        return "natural cut"
    return f"A {p['leave_a_s']:.1f}s -> B {p['enter_b_s']:.1f}s, {p['bars']} bars {p['volume']} eq={p['eq']} fx={p['effect']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.log) if l.strip()]
    pairs = {}
    for r in recs:
        pairs.setdefault((r["A"].get("file"), r["B"].get("file"), r["eagerness"]), []).append(r)
    ok = total = ok_avoid = n_avoid = 0
    exact = sum("map" in r["A"] for r in recs)
    versions = sorted({str(r.get("planner_version", "1-2")) for r in recs})
    print(f"{len(recs)} entries, {len(pairs)} pairs; logged by planner v{', v'.join(versions)}; replaying with v{PLANNER_VERSION}")
    print(f"song maps: {exact} exact, {len(recs) - exact} approximated from summaries"
          + ("  (approximated maps can put picks a bar off the real ones)" if exact < len(recs) else ""))
    # fidelity: does the replay reproduce what the real planner picked when the log was made?
    from automix import plan_dict as _pd
    same = n_fid = 0
    for r in recs:
        A_, B_ = song_from_summary(r["A"]), song_from_summary(r["B"])
        real = r["auto_plan"]
        if real.get("gapless"):
            continue
        n_fid += 1
        pp = _pd(plan_transition(A_, B_, r["eagerness"], r.get("max_gap", 0.10), {}))
        same += matches(pp, real, A_.bar_len, B_.bar_len, strict=True)
    if n_fid:
        print(f"fidelity: replay reproduces the real planner's own pick in {same}/{n_fid} entries"
              + ("" if same == n_fid else "  <- the harness is not exact here; treat scores as indicative"))
    print()
    for (fa, fb, e), rs in pairs.items():
        A, B = song_from_summary(rs[0]["A"]), song_from_summary(rs[0]["B"])
        pick = plan_transition(A, B, e, rs[0].get("max_gap", 0.10), {})
        from automix import plan_dict
        pd = plan_dict(pick)
        good = [r["rendered_plan"] for r in rs if r["verdict"] == "good"]
        bad = [r["rendered_plan"] for r in rs if r["verdict"] == "bad"]
        notes = [r["note"] for r in rs if r["note"]]
        label = f"{(fa or '?')[:28]} -> {(fb or '?')[:28]}"
        if good:
            total += 1
            full = any(matches(pd, g, A.bar_len, B.bar_len, strict=True) for g in good)
            near = full or any(matches(pd, g, A.bar_len, B.bar_len) for g in good)
            ok += near
            print(f"{'MATCH' if full else ('CLOSE' if near else 'MISS ')}  {label}\n        planner: {describe(pd)}")
            for g in good:
                print(f"        liked:   {'gapless' if g.get('gapless') else describe(g)}")
        else:
            repeats = [b for b in bad if matches(pd, b, A.bar_len, B.bar_len)]
            n_avoid += 1
            ok_avoid += not repeats
            print(f"{'AVOID' if not repeats else 'REPEAT'} {label}  (no good example; only judged on not repeating a bad pick)\n"
                  f"        planner: {describe(pd)}")
            for b in bad:
                print(f"        disliked: {describe(b)}")
        if args.verbose:
            print(f"        cost terms: {pd['cost_terms']}")
    print(f"\npairs with a transition you liked: planner agrees on {ok}/{total}"
          f"  (MATCH = same points and style, CLOSE = same points, different overlap length/volume)")
    print(f"pairs with only dislikes:         planner avoids the disliked pick on {ok_avoid}/{n_avoid}"
          f"  (weak test: avoiding a bad pick doesn't mean it found a good one)")
    if n_avoid:
        print("To make dislikes testable, build the transition you would have wanted in the UI and mark it Good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
