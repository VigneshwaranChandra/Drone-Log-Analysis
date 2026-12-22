"""Pro-level issue detectors. Each one adds Findings tagged with an issue id from knowledge.ISSUES.

All detectors are defensive: missing channels -> skip silently.
Thresholds were calibrated on simulated faults (tools/simulate_rlog.py) and the real sample log.
"""
from __future__ import annotations

import math

import numpy as np

from .core import G, LAYOUT_SIGNS, _runs, _smooth, _quat_R


def run(res):
    for det in (motor_pattern, collision, motor_failure, saturation, power_loss, hard_landing, esc_desync,
                gps_checks, wind_fit, wobble, hover_hold, battery_sag, log_gaps, pilot_vs_machine):
        try:
            det(res)
        except Exception as e:  # a broken detector must never kill the report
            res.add("Tool", "INFO", f"Detector {det.__name__} skipped", f"{type(e).__name__}: {e}", "high")


def _band(x, fs, lo, hi):
    """Crude band-pass with moving averages (no scipy needed): low-pass at hi, minus low-pass at lo."""
    a = _smooth(x, max(1, int(fs / hi)))
    b = _smooth(x, max(3, int(fs / lo)))
    return a - b


def _normal_mask(res, t):
    nw = res.motors.get("normal_window")
    if not nw:
        return np.zeros_like(t, bool)
    m = (t >= nw[0]) & (t <= nw[1])
    return m


# ------------------------------------------------------------------ motors
def motor_pattern(res):
    mo, cfg = res.motors, res.cfg
    if "mean_pwm" not in mo or len(mo["mean_pwm"]) != 4:
        return
    rng = cfg["airframe"]["pwm_max"] - cfg["airframe"]["pwm_min"]
    d = 100 * (np.array(mo["mean_pwm"]) - np.mean(mo["mean_pwm"])) / rng     # % of range
    lay = cfg["airframe"].get("motor_layout", {})
    names = mo["names"]
    pos = [lay.get(n, "?") for n in names]
    lab = [f"M{i + 1} ({p})" for i, p in enumerate(pos)]
    # 1) single motor standing out
    k = int(np.argmax(np.abs(d - np.median(d))))
    others = np.delete(d, k)
    stand = d[k] - others.mean()
    single = abs(stand) > 2.0 and np.std(others) < 0.35 * abs(stand)
    if single:
        sev = "BAD" if abs(stand) > 6 else "WARN"
        if stand > 0:
            res.add("Motors", sev, f"{lab[k]} works harder than the other three",
                    f"{lab[k]} mean command {stand:+.1f}% of range above the others (others agree within {np.std(others):.1f}%). "
                    "That motor/prop/ESC gives less thrust per command.", "medium", issue="weak_motor")
        elif abs(stand) > 3.0:
            res.add("Motors", "INFO", f"{lab[k]} works less than the other three",
                    f"{lab[k]} mean command {stand:+.1f}% vs others. Usually the OPPOSITE motor is weak or this "
                    "motor/prop gives more thrust (bigger/different prop).", "low", issue="weak_motor")
        if abs(stand) > 3.0 or stand > 0:
            return
    # 2) roll/pitch/yaw decomposition (needs layout)
    signs = [LAYOUT_SIGNS.get(p) for p in pos]
    if not all(signs):
        return
    rs = np.array([s[0] for s in signs], float); ps = np.array([s[1] for s in signs], float)
    ys = rs * ps          # diagonal pairs
    a_r, a_p, a_y = (rs @ d) / 2, (ps @ d) / 2, (ys @ d) / 2
    mo["pattern_pct"] = {"left_minus_right": a_r, "front_minus_rear": a_p, "diagonal": a_y}
    parts = []
    if abs(a_r) > 2.0:
        parts.append(f"{'left' if a_r > 0 else 'right'} side +{abs(a_r):.1f}%")
    if abs(a_p) > 2.0:
        parts.append(f"{'front' if a_p > 0 else 'rear'} +{abs(a_p):.1f}%")
    if parts:
        heavy = " and ".join(parts)
        res.add("Motors", "WARN" if max(abs(a_r), abs(a_p)) < 6 else "BAD", "Centre of gravity offset (or steady wind)",
                f"Motors on the {heavy} of range on average -> the model is heavy on that side. "
                f"Move battery/payload the other way. Mean PWM: " + ", ".join(f"{l} {m:.0f}" for l, m in zip(lab, mo['mean_pwm'])) + ".",
                "medium", issue="cg_offset")
    if abs(a_y) > 2.0:
        pair = [lab[i] for i in range(4) if ys[i] * a_y > 0]
        res.add("Motors", "WARN", "Yaw (diagonal) imbalance",
                f"Diagonal pair {' + '.join(pair)} works {abs(a_y):.1f}% harder to hold heading -> twisted arm / tilted motor "
                "or mismatched props.", "medium", issue="yaw_imbalance")
    if not parts and abs(a_y) <= 2.0:
        res.add("Motors", "OK", "Motor balance",
                "Mean PWM: " + ", ".join(f"{l} {m:.0f}" for l, m in zip(lab, mo["mean_pwm"])) +
                " - no CG, yaw or single-motor imbalance.")


def motor_failure(res):
    fd, cfg = res.fd, res.cfg
    names = fd.motor_names()
    if len(names) < 4:
        return
    t, _ = fd.get(names[0])
    M = np.vstack([np.interp(t, *fd.get(n)) for n in names])
    pmax = cfg["airframe"]["pwm_max"]
    air = np.interp(t, res.grid_t, res.grid["_air"]) > 0.5
    stop = (res.upset["t_upset"] + 0.3) if res.upset.get("t_upset") is not None else t[-1]
    if res.upset.get("t_contact") is not None:
        stop = min(stop, res.upset["t_contact"])   # after a collision, pinned motors are a consequence
    fs = 1 / np.median(np.diff(t))
    for k in range(len(names)):
        others = np.delete(M, k, axis=0)
        pinned = air & (M[k] >= pmax - 5) & (others.mean(0) < pmax - 120) & (t < stop)
        for a, b in _runs(pinned):
            if (b - a) / fs >= 0.4:
                t0 = float(t[a])
                pos = cfg["airframe"].get("motor_layout", {}).get(names[k], "")
                before = res.upset.get("t_start") is not None and t0 <= res.upset["t_upset"] + 0.3
                res.add("Crash" if before else "Motors", "BAD",
                        f"M{k + 1} ({pos}) pinned at max while the others were lower",
                        f"From t={t0:.2f}s for {(b - a) / fs:.1f}s M{k + 1} was at full command while the mean of the others was "
                        f"{others[:, a:b].mean():.0f} us. The controller asked that corner for more thrust and did not get it -> "
                        f"thrust loss on M{k + 1} (prop/motor/ESC)" + (" BEFORE the upset - likely crash cause." if before else "."),
                        "high" if before else "medium", t0, issue="motor_failure")
                if before:
                    res.upset["cause_motor"] = k + 1
                break
        if res.upset.get("cause_motor"):
            break


def saturation(res):
    fd, cfg, th = res.fd, res.cfg, res.cfg["thresholds"]
    names = fd.motor_names()
    if not names:
        return
    t, g = res.grid_t, res.grid
    M = np.vstack([g[n] for n in names])
    m = _normal_mask(res, t)
    if m.sum() < 50:
        return
    hi = np.nanmax(M[:, m], 0) >= cfg["airframe"]["pwm_max"] - 5
    lo = np.nanmin(M[:, m], 0) <= cfg["airframe"]["pwm_idle"] + 5
    ph = g.get("_phase")
    for arr, lab, issue in ((hi, "maximum", "saturation_high"), (lo, "idle (minimum)", "saturation_low")):
        pct = 100 * arr.mean()
        if pct > th["saturation_warn_pct"]:
            where = ""
            if ph is not None:
                phs = ph[m][arr]
                if phs.size:
                    vals, cnt = np.unique(phs, return_counts=True)
                    order = np.argsort(-cnt)[:3]
                    where = " Mostly during: " + ", ".join(f"{vals[i]} ({100 * cnt[i] / phs.size:.0f}%)" for i in order) + "."
            res.add("Motors", "BAD" if pct > th["saturation_bad_pct"] else "WARN", f"Motors at {lab}",
                    f"At least one motor at {lab} for {pct:.1f}% of normal flight.{where}", "high", issue=issue)
    thr = res.motors.get("avg_throttle_pct")
    if thr is not None and thr > th["hover_throttle_high_pct"]:
        res.add("Motors", "WARN" if thr < 75 else "BAD", "Low thrust reserve",
                f"Average motor output {thr:.0f}% of range (target 45-60%).", "high", issue="thrust_reserve")


# ------------------------------------------------------------------ crash types
def power_loss(res):
    fd = res.fd
    if not fd.has("alt_rel") or not fd.motor_names():
        return
    ta, alt = fd.get("alt_rel")
    t_end = min(ta[-1], min(fd.get(n)[0][-1] for n in fd.motor_names()))
    a_end = float(np.interp(t_end, ta, alt))
    mm = float(np.mean([np.interp(t_end, *fd.get(n)) for n in fd.motor_names()]))
    if a_end > 2.0 and mm > res.cfg["airframe"]["pwm_idle"] + 50 and not res.upset.get("t_impact"):
        v = ""
        if fd.has("volt"):
            tv, vv = fd.get("volt")
            v = f" Last battery voltage {vv[-1]:.2f} V (min {vv.min():.2f} V)."
        res.add("Crash", "BAD", "Log stopped while flying (power loss / autopilot reset)",
                f"The last record (t={t_end:.1f}s) is at {a_end:.1f} m altitude with motors at {mm:.0f} us.{v}",
                "high", float(t_end), issue="power_loss")


def collision(res):
    up = res.upset
    t, g = res.grid_t, res.grid
    tc = up.get("t_contact")
    if tc is not None:
        bits = [f"Until t={tc:.2f}s the attitude followed the command (tracking error < 5 deg).",
                f"Then a sudden yaw kick of {up['yaw_kick_dps']:.0f} deg/s (normal flight before: < {up['yaw_rate_before_p95']:.0f} deg/s)"]
        if up.get("accel_kick_ms2"):
            bits[-1] += f" and an acceleration spike of {up['accel_kick_ms2'] / G:.1f} g"
        bits[-1] += f", at {up.get('alt_at_start', 0):.1f} m above take-off."
        bits.append("A prop/arm striking an object (branch, wire, pole) gives exactly this: a yaw jerk, the struck side drops, "
                    "the controller saturates trying to recover, and the model flips. A motor failure would instead show one motor "
                    "going to max BEFORE the attitude is lost.")
        res.add("Crash", "BAD", "Mid-air collision with an object", " ".join(bits), "high", tc, issue="collision")
        return
    if not up.get("t_impact") or "_tilt" not in g:
        return
    ti = up["t_impact"]
    m = (t > ti - 1.0) & (t < ti - 0.05)
    if m.any() and np.nanmax(g["_tilt"][m]) < 30 and np.nanmean(g["alt_rel"][m]) > 1.0:
        res.add("Crash", "BAD", "Impact while flying level - collision",
                f"Tilt stayed below 30 deg in the second before the {up['peak_accel_ms2'] / G:.0f} g impact at "
                f"{np.nanmean(g['alt_rel'][m]):.1f} m altitude, speed {np.nanmean(g['_hspeed'][m]):.1f} m/s.",
                "medium", ti, issue="collision")


def hard_landing(res):
    t, g = res.grid_t, res.grid
    if "vel_u" not in g:
        return
    air = g["_air"] > 0.5
    for a, b in _runs(air):
        if b >= len(t) - 2 or (b - a) < 100:
            continue
        if res.upset.get("t_start") is not None and t[b] > res.upset["t_start"]:
            continue
        w = slice(max(a, b - 50), b)
        vz = -np.nanmin(g["vel_u"][w])
        if vz > 2.0:
            res.add("Landing", "BAD" if vz > 3.0 else "WARN", "Hard landing",
                    f"Descending at {vz:.1f} m/s just before touchdown at t={t[b]:.1f}s (safe: < 1 m/s).",
                    "high", float(t[b]), issue="hard_landing")
        else:
            res.add("Landing", "OK", "Landing", f"Touchdown at {vz:.1f} m/s (t={t[b]:.1f}s).", "high", float(t[b]))


def esc_desync(res):
    fd, cfg = res.fd, res.cfg
    if not (fd.has("p") and fd.has("q")) or len(fd.motor_names()) != 4:
        return
    tp, p = fd.get("p"); _, q = fd.get("q")
    fs = 1 / np.median(np.diff(tp))
    pd = np.gradient(_smooth(p, int(fs / 25) + 1), tp)
    qd = np.gradient(_smooth(q, int(fs / 25) + 1), tp)
    acc = np.hypot(pd, qd)
    nw = res.motors.get("normal_window")
    if not nw:
        return
    m = (tp > nw[0] + 2) & (tp < nw[1])
    if m.sum() < 400:
        return
    base = np.percentile(acc[m], 99)
    thr = max(1200.0, 4 * np.percentile(acc[m], 90))
    peaks = np.flatnonzero(m & (acc > thr))
    events = []
    last = -1e9
    for i in peaks:
        if tp[i] - last > 0.3:
            events.append(i)
            last = tp[i]
    if len(events) < 3:
        return
    lay = cfg["airframe"].get("motor_layout", {})
    names = fd.motor_names()
    pos = {"front-right": (1, 1), "front-left": (1, -1), "rear-left": (-1, -1), "rear-right": (-1, 1)}
    votes = np.zeros(4)
    for i in events:
        # a motor at (x,y) losing thrust -> roll accel ~ +y, pitch accel ~ -x
        v = np.array([pd[i], qd[i]])
        best = max(range(4), key=lambda k: v @ np.array([pos.get(lay.get(names[k]), (0, 0))[1],
                                                          -pos.get(lay.get(names[k]), (0, 0))[0]]))
        votes[best] += 1
    k = int(np.argmax(votes))
    share = votes[k] / votes.sum()
    if share >= 0.6:
        res.add("Motors", "WARN", f"Short thrust drop-outs on M{k + 1} ({lay.get(names[k], '')})",
                f"{len(events)} sudden rotation kicks (> {thr:.0f} deg/s^2) not asked for by the controller; "
                f"{share * 100:.0f}% of them point at M{k + 1}. Typical of ESC desync or a loose motor wire. "
                "(Motor attribution assumes the configured layout is right.)", "medium",
                float(tp[events[0]]), issue="esc_desync")


# ------------------------------------------------------------------ control quality
def wobble(res):
    fd, g, t = res.fd, res.grid, res.grid_t
    if not (fd.has("p") and fd.has("q")):
        return
    tp, _ = fd.get("p")
    fs = 1 / np.median(np.diff(tp))
    nw = res.motors.get("normal_window")
    if not nw:
        return
    ph = g.get("_phase")
    win, step = 2.0, 0.5
    rows = []
    for ax in ("p", "q", "r"):
        tt, x = fd.get(ax)
        fast = _band(x, fs, 2.0, 10.0)
        slow = _band(x, fs, 0.3, 1.5)
        for c in np.arange(nw[0] + 1 + win / 2, nw[1] - win / 2, step):
            m = (tt >= c - win / 2) & (tt < c + win / 2)
            if m.sum() < 20:
                continue
            phase = ph[np.argmin(np.abs(t - c))] if ph is not None else "-"
            rows.append((ax, c, phase, _osc_rms(fast[m]), float(np.sqrt(np.mean(slow[m] ** 2)))))
    if not rows:
        return
    out = {}
    for ax, nm in (("p", "roll"), ("q", "pitch"), ("r", "yaw")):
        R = [r for r in rows if r[0] == ax]
        steady = [r for r in R if r[2] in ("hover", "cruise", "turn", "yaw-turn", "climb", "descent")]
        trans = [r for r in R if r[2] in ("braking", "accelerating")]
        f_st = np.median([r[3] for r in steady]) if steady else np.nan
        f_tr = np.percentile([r[3] for r in trans], 75) if trans else np.nan
        s_st = np.median([r[4] for r in steady]) if steady else np.nan
        frac = np.mean([r[3] > (5.0 if nm != "yaw" else 6.0) for r in R])
        out[nm] = {"fast_steady": float(f_st), "fast_transition": float(f_tr), "slow_steady": float(s_st),
                   "fast_frac": float(frac)}
        # dominant frequency in 1-12 Hz over the normal window
        tt, x = fd.get(ax)
        m = (tt >= nw[0] + 1) & (tt <= nw[1])
        try:
            from scipy.signal import welch
            f, pxx = welch(_smooth(x[m], max(1, int(fs / 15))), fs=fs, nperseg=min(1024, m.sum()))
            mm = (f >= 1) & (f <= 12)
            out[nm]["peak_hz"] = float(f[mm][np.argmax(pxx[mm])])
        except Exception:
            out[nm]["peak_hz"] = float("nan")
    res.control["wobble"] = out
    for nm, o in out.items():
        lim = 5.0 if nm != "yaw" else 6.0
        if o["fast_steady"] > lim:
            res.add("Control", "BAD" if o["fast_steady"] > 2 * lim else "WARN", f"Fast wobble on {nm}",
                    f"{nm} rate wobble {o['fast_steady']:.1f} deg/s RMS (2-10 Hz) in steady flight, peak ~{o['peak_hz']:.1f} Hz, "
                    f"present {o['fast_frac'] * 100:.0f}% of the time -> controller too aggressive or mechanical play.",
                    "medium", issue="wobble_fast")
        elif np.isfinite(o["fast_transition"]) and o["fast_transition"] > lim and o["fast_steady"] < 0.5 * lim:
            res.add("Control", "WARN", f"Wobble on {nm} mainly when braking/accelerating",
                    f"{nm} wobble {o['fast_transition']:.1f} deg/s RMS during braking/accelerating vs {o['fast_steady']:.1f} in steady "
                    "flight -> check mechanics (arms, wires near props, autopilot mount) before tuning.",
                    "medium", issue="wobble_braking")
    # sluggish: no fast wobble anywhere, but the model overshoots after stopping
    over = _braking_overshoot(res)
    res.control["braking_overshoot_ms"] = over
    calm = all(o["fast_steady"] < 3.0 for k, o in out.items() if k != "yaw")
    disturbed = any(f.issue in ("gps_glitch", "wind", "motor_failure", "power_loss") for f in res.findings)
    if over is not None and over > 2.5 and calm and not disturbed:
        res.add("Control", "INFO", "Slow to stop - overshoot after braking",
                f"After braking the model overshot by up to {over:.1f} m/s in the opposite direction, with no fast wobble. "
                "Either the attitude control is soft (b0 high) or the position/brake settings in the GCS are soft. "
                "Confirm by feel before changing b0.", "low", issue="sluggish")


def _osc_rms(x, min_cycles=3):
    """RMS of a band-passed signal, but only if it really oscillates: at least `min_cycles`
    full cycles whose peaks reach 40% of the window's maximum. A single manoeuvre transient
    (one push) returns a heavily reduced value."""
    if x.size < 10:
        return 0.0
    rms = float(np.sqrt(np.mean(x ** 2)))
    amp = np.max(np.abs(x))
    if amp <= 0:
        return 0.0
    big = np.abs(x) > 0.4 * amp
    s = np.sign(x)
    # count sign changes between big excursions
    idx = np.flatnonzero(big)
    flips = np.count_nonzero(np.diff(s[idx]) != 0) if idx.size > 1 else 0
    cycles = flips / 2.0
    return rms if cycles >= min_cycles else rms * cycles / min_cycles * 0.5


def _braking_overshoot(res):
    t, g = res.grid_t, res.grid
    if "_hspeed" not in g:
        return None
    worst = 0.0
    found = False
    for s in res.segments:
        if s["phase"] != "braking" or s["speed"] < 3:
            continue
        a = np.searchsorted(t, s["t0"]); b = np.searchsorted(t, s["t1"])
        if b - a < 10:
            continue
        v0 = np.array([np.nanmean(g["vel_n"][a:a + 10]), np.nanmean(g["vel_e"][a:a + 10])])
        if np.linalg.norm(v0) < 2:
            continue
        u = v0 / np.linalg.norm(v0)
        w = slice(b, min(len(t), b + 150))
        along = g["vel_n"][w] * u[0] + g["vel_e"][w] * u[1]
        if along.size:
            found = True
            worst = max(worst, float(-np.nanmin(along)))
    return worst if found else None


# ------------------------------------------------------------------ navigation
def _flight_window(res):
    """Airborne span up to the crash departure (or the end)."""
    s = res.summary
    t0 = s.get("takeoff_t")
    if t0 is None:
        nw = res.motors.get("normal_window")
        return tuple(nw) if nw else None
    t1 = res.upset.get("t_contact") or res.upset.get("t_start") or s.get("land_t") or float(res.grid_t[-1])
    return float(t0), float(t1)


def _receivers(fd):
    out = []
    k = 1
    while fd.has(f"gps{k}_sats"):
        out.append((f"GPS{k}", f"gps{k}_"))
        k += 1
    if not out and fd.has("gps_sats"):
        out.append(("GPS", "gps_"))
    return out


def gps_checks(res):
    fd, t, g = res.fd, res.grid_t, res.grid
    win = _flight_window(res)
    if not win:
        return
    a, b = win
    res.control["gps"] = gi = {}
    alt = (lambda x: float(np.interp(x, t, np.nan_to_num(g["alt_rel"])))) if "alt_rel" in g else (lambda x: float("nan"))
    for name, pre in _receivers(fd):
        tt, sats = fd.get(pre + "sats")
        _, fix = fd.get(pre + "fix")
        ok = fd.get(pre + "healthy")[1] > 0.5 if fd.has(pre + "healthy") else (fix >= 3)
        m = (tt >= a) & (tt <= b)
        if m.sum() < 5:
            continue
        info = gi[name] = {}
        n_before = len(res.findings)
        # 1) receiver failure: unhealthy / no 3D fix for > 3 s while flying
        bad = m & (~ok | (fix < 3) | (sats < 4))
        runs = [(i0, i1) for i0, i1 in _runs(bad) if tt[i1 - 1] - tt[i0] > 3]
        if runs:
            i0, i1 = runs[0]
            t_fail = float(tt[i0])
            info["t_fail"] = t_fail
            recovered = not bad[i1:][m[i1:]].any() if i1 < len(bad) else True
            lost_pct = 100 * bad[m].mean()
            res.add("GPS", "BAD", f"{name} receiver failed in flight",
                    f"{name} lost its fix at t={t_fail:.1f}s (satellites {sats[i0]:.0f}, fix type {fix[i0]:.0f}) "
                    f"and was bad for {lost_pct:.0f}% of the rest of the flight"
                    + ("" if recovered else " - it never recovered") + ". Its position output after that is garbage. "
                    "The flight continued with no warning action in the log (no failsafe / RTL / land).",
                    "high", t_fail, issue="gps_receiver_failure")
        # 2) big satellite drop on a receiver that still claims to be healthy
        good = m & ok
        if good.sum() > 10:
            s_g = sats[good]
            t_g = tt[good]
            i_hi = int(np.argmax(s_g))
            later = np.arange(len(s_g)) > i_hi
            if later.any():
                i_lo = int(np.flatnonzero(later)[np.argmin(s_g[later])])
                hi, lo = float(s_g[i_hi]), float(s_g[i_lo])
                info.update(sats_max=hi, sats_min=lo, t_sats_min=float(t_g[i_lo]))
                if lo < 10 and lo <= 0.6 * hi:
                    # when did the drop start? last time it was still >= 80% of max before the minimum
                    pre_i = np.flatnonzero((np.arange(len(s_g)) < i_lo) & (s_g >= 0.8 * hi))
                    t_d0 = float(t_g[pre_i[-1]]) if pre_i.size else float(t_g[i_hi])
                    a0, a1 = alt(t_d0), alt(float(t_g[i_lo]))
                    info.update(t_drop_start=t_d0, alt_drop=(a0, a1))
                    why = ""
                    if np.isfinite(a0) and a0 - a1 > 3:
                        why = (f" The drop happened while the model came down from {a0:.0f} m to {a1:.0f} m: low down, "
                               "trees/buildings block part of the sky and reflect signals (multipath).")
                    res.add("GPS", "BAD" if lo < 8 else "WARN", f"{name} satellites collapsed in flight",
                            f"{name} satellites fell from {hi:.0f} to {lo:.0f} between t={t_d0:.1f}s and t={t_g[i_lo]:.1f}s "
                            f"while the receiver still reported a 3D fix.{why}", "high", t_d0, issue="gps_weak")
        # 3) receiver position vs. fused (IMU) position
        if fd.has(pre + "lat") and fd.has("pos_n"):
            tl, la = fd.get(pre + "lat")
            lo_ = fd.get(pre + "lon")[1]
            mm = good if good.sum() > 10 else m
            k0 = np.flatnonzero(mm)[0]
            R = 6371000.0
            gn = np.radians(la - la[k0]) * R
            ge = np.radians(lo_ - lo_[k0]) * R * np.cos(np.radians(la[k0]))
            pn = np.interp(tl, *fd.get("pos_n")); pe = np.interp(tl, *fd.get("pos_e"))
            dn, de = (gn - (pn - pn[k0])), (ge - (pe - pe[k0]))
            # compare only while this receiver is healthy; remove the slow offset (antenna offset, drift)
            sel = np.flatnonzero(mm)
            if sel.size > 20:
                d = np.hypot(dn[sel] - np.median(dn[sel][:max(5, sel.size // 3)]),
                             de[sel] - np.median(de[sel][:max(5, sel.size // 3)]))
                j = int(np.argmax(d))
                info.update(divergence_max_m=float(d[j]), t_divergence=float(tl[sel][j]))
                if d[j] > 5:
                    jj = np.flatnonzero(d > 2.5)
                    t_div0 = float(tl[sel][jj[0]]) if jj.size else float(tl[sel][j])
                    info["t_divergence_start"] = t_div0
                    res.add("GPS", "BAD" if d[j] > 10 else "WARN", f"{name} position jumped away from the IMU estimate",
                            f"From t={t_div0:.1f}s the {name} position moved up to {d[j]:.0f} m away from where the "
                            f"accelerometers/velocity say the model was (peak at t={tl[sel][j]:.1f}s). The receiver still "
                            "said 'healthy', so the autopilot may have trusted it - a GPS glitch that can drive the model sideways.",
                            "high", t_div0, issue="gps_glitch")
        if "t_fail" in info:
            # earlier symptoms of the same receiver become part of the failure finding
            mine = res.findings[n_before:]
            fail = [f for f in mine if f.issue == "gps_receiver_failure"]
            pre_sym = [f for f in mine if f.issue != "gps_receiver_failure" and f.t is not None and f.t <= info["t_fail"] + 1]
            if fail and pre_sym:
                fail[0].detail += " Before that it was already unstable: " + " ".join(
                    f.detail.split(" while")[0].split(" The receiver")[0].rstrip(".") + "." for f in pre_sym)
                fail[0].t = min([fail[0].t] + [f.t for f in pre_sym])
                for f in pre_sym:
                    res.findings.remove(f)
    # 4) fused position jumping faster than the fused velocity
    if not (fd.has("pos_n") and fd.has("vel_n")):
        return
    tt = np.arange(a, b, 0.05)
    if len(tt) < 40:
        return
    jumps = []
    for ax in ("n", "e"):
        p = np.interp(tt, *fd.get(f"pos_{ax}"))
        v = np.interp(tt, *fd.get(f"vel_{ax}"))
        dp = p[20:] - p[:-20]
        iv = np.convolve(v, np.ones(20) * 0.05, "valid")[1:]
        n = min(len(dp), len(iv))
        jumps.append(np.abs(dp[:n] - iv[:n]))
    j = np.hypot(*jumps)
    res.control["gps_jump_max_m"] = float(j.max())
    if j.max() > 3.0:
        i = int(np.argmax(j))
        res.add("GPS", "BAD" if j.max() > 6 else "WARN", "Position estimate jumped (GPS glitch)",
                f"The autopilot's own position moved {j.max():.1f} m more than its velocity allows within 1 s around t={tt[i]:.1f}s.",
                "high", float(tt[i]), issue="gps_glitch")


def hover_hold(res):
    t, g = res.grid_t, res.grid
    for s in res.segments:
        if s["phase"] != "hover" or s["t1"] - s["t0"] < 5:
            continue
        m = (t >= s["t0"] + 1) & (t <= s["t1"] - 0.5)
        thr = _stick_dev(res, "rc_throttle")
        if thr is not None:
            m &= np.abs(thr) < 5          # pilot not climbing/descending
        if m.sum() < 100 or "pos_n" not in g:
            continue
        pn, pe = g["pos_n"][m], g["pos_e"][m]
        spread = float(np.nanmax(np.hypot(pn - np.nanmean(pn), pe - np.nanmean(pe))))
        if spread > 1.5:
            res.add("Navigation", "WARN", "Position hold drift in hover",
                    f"Hover {s['t0']:.0f}-{s['t1']:.0f}s wandered up to {spread:.1f} m from its centre.", "medium",
                    s["t0"], issue="position_drift")
        if "alt_rel" in g:
            ar = 0.0
            for a, b in _runs(m):
                a2 = a + int(1.5 * 50)           # let it settle after a stick release
                if b - a2 > 100:
                    alt = g["alt_rel"][a2:b]
                    ar = max(ar, float(np.nanmax(alt) - np.nanmin(alt)))
            if ar > 1.0:
                res.add("Navigation", "WARN", "Altitude hold variation in hover",
                        f"Hover {s['t0']:.0f}-{s['t1']:.0f}s altitude varied by {ar:.1f} m.", "medium", s["t0"],
                        issue="altitude_hold")


def wind_fit(res):
    """Fit wind (N,E) and drag k from steady samples: a_meas - a_thrust = -k |v-w| (v-w)."""
    fd, t, g = res.fd, res.grid_t, res.grid
    if not (fd.has("qw") and fd.has("accw_n") and "_hspeed" in g):
        return
    m = _normal_mask(res, t) & (g["_air"] > 0.5) & (g["_tilt"] < 35)
    if m.sum() < 500:
        return
    tt = t[m]
    R = _quat_R(fd, tt)
    bz = -R[:, 2, :]
    an = _smooth(np.interp(tt, *fd.get("accw_n")), 25)
    ae = _smooth(np.interp(tt, *fd.get("accw_e")), 25)
    au = _smooth(np.interp(tt, *fd.get("accw_u")), 25)
    f = (G + au) / np.abs(bz[2])
    dn, de = an - f * bz[0], ae - f * bz[1]        # drag acceleration
    vn, ve = g["vel_n"][m], g["vel_e"][m]
    steady = np.hypot(an, ae) < 1.0
    if steady.sum() < 300:
        return
    vn, ve, dn, de = vn[steady], ve[steady], dn[steady], de[steady]
    course = np.degrees(np.arctan2(ve, vn))
    fast = np.hypot(vn, ve) > 2
    span = 0.0
    if fast.sum() > 50:
        h = np.histogram(course[fast] % 360, bins=12, range=(0, 360))[0]
        span = 30.0 * (h > fast.sum() * 0.03).sum()
    try:
        from scipy.optimize import least_squares
    except Exception:
        return
    def resid(x):
        wn, we, k = x
        an_, ae_ = vn - wn, ve - we
        sp = np.hypot(an_, ae_)
        return np.concatenate([dn + k * sp * an_, de + k * sp * ae_])
    if span >= 150:
        sol = least_squares(resid, [0.0, 0.0, 0.01], bounds=([-25, -25, 1e-4], [25, 25, 1.0]))
        wn, we, k = sol.x
        src = "drag fit over legs in different directions"
        conf = "medium"
    else:
        k = res.cfg["airframe"].get("cd_area_m2", 0.06) * 0.5 * 1.225 / res.cfg["airframe"].get("mass_kg", 2.0)
        hv = np.hypot(vn, ve) < 1.0
        if hv.sum() < 100:
            return
        sol = least_squares(lambda x: resid([x[0], x[1], k])[np.concatenate([hv, hv])], [0.0, 0.0])
        wn, we = sol.x
        src = "hover lean with assumed drag (mass/drag area from config)"
        conf = "low"
    spd = float(math.hypot(wn, we))
    frm = float((math.degrees(math.atan2(-we, -wn))) % 360)     # wind FROM direction
    res.wind.update({"speed_ms": spd, "from_deg": frm, "k_drag": float(k), "method": src})
    sev = "WARN" if spd > 6 else "INFO"
    res.add("Wind", sev, "Wind estimate",
            f"~{spd:.1f} m/s from {frm:.0f} deg ({_compass(frm)}) ({src}).",
            conf, issue="wind" if spd > 6 else None)


def _compass(d):
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((d + 22.5) % 360) // 45)]


# ------------------------------------------------------------------ power / data
def battery_sag(res):
    fd = res.fd
    if not fd.has("volt") or not fd.motor_names():
        return
    tv, v = fd.get("volt")
    nw = res.motors.get("normal_window")
    if not nw:
        return
    m = (tv >= nw[0]) & (tv <= nw[1])
    if m.sum() < 20:
        return
    names = fd.motor_names()
    rng = res.cfg["airframe"]["pwm_max"] - res.cfg["airframe"]["pwm_min"]
    thr = np.mean([np.interp(tv[m], *fd.get(n)) for n in names], axis=0)
    thr = 100 * (thr - res.cfg["airframe"]["pwm_min"]) / rng
    if np.ptp(thr) < 10:
        return
    X = np.c_[thr, tv[m] - tv[m][0], np.ones(m.sum())]      # remove slow discharge trend
    c = np.linalg.lstsq(X, v[m], rcond=None)[0]
    cells = res.power.get("cells", 6)
    sag = -c[0] * 10 / cells                                # V per cell per 10% throttle
    res.power["sag_v_per_cell_per_10pct"] = float(sag)
    if sag > 0.06:
        res.add("Power", "BAD" if sag > 0.10 else "WARN", "Battery sags strongly under load",
                f"Voltage drops {sag * 1000:.0f} mV per cell for every +10% motor output (healthy pack < ~40 mV). "
                "High internal resistance or a bad connector.", "medium", issue="battery_sag")


def log_gaps(res):
    fd = res.fd
    key = "roll" if fd.has("roll") else None
    if not key:
        return
    t, _ = fd.get(key)
    dt = np.diff(t)
    gaps = np.flatnonzero(dt > max(0.1, 10 * np.median(dt)))
    if gaps.size:
        res.add("Data", "WARN", "Gaps in the log",
                f"{gaps.size} gap(s) in attitude data, longest {dt[gaps].max():.2f}s at t={t[gaps[np.argmax(dt[gaps])]]:.1f}s.",
                "high", issue="log_gaps")


# ------------------------------------------------------------------ pilot vs machine
def _stick_dev(res, name):
    """Stick deflection in % of half-travel (-100..+100) on the analysis grid, sample-and-hold."""
    key = "_dev_" + name
    if key in res.grid:
        return res.grid[key]
    fd = res.fd
    if not fd.has(name):
        return None
    tt, v = fd.get(name)
    vals, cnt = np.unique(np.round(v, 1), return_counts=True)
    centre = float(vals[np.argmax(cnt)])
    i = np.clip(np.searchsorted(tt, res.grid_t, side="right") - 1, 0, len(tt) - 1)
    dev = np.clip((v[i] - centre) / 50.0 * 100.0, -100, 100)
    dev[res.grid_t < tt[0]] = 0
    res.grid[key] = dev
    res.control.setdefault("stick_centre", {})[name] = centre
    return dev


def _compass16(deg):
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int(((deg % 360) + 11.25) // 22.5) % 16]


def _causal_max(x, n):
    from scipy.ndimage import maximum_filter1d
    # window covering [i-n+1, i]
    return maximum_filter1d(x, size=n, origin=(n - 1) // 2)


def pilot_vs_machine(res):
    fd, t, g, up = res.fd, res.grid_t, res.grid, res.upset
    if not (fd.has("rc_pitch") and fd.has("rc_roll")):
        return
    dp, dr = _stick_dev(res, "rc_pitch"), _stick_dev(res, "rc_roll")
    dth, dy = _stick_dev(res, "rc_throttle"), _stick_dev(res, "rc_yaw")
    fs = 1.0 / np.median(np.diff(t))
    air = g["_air"] > 0.5
    te = up.get("t_contact") or up.get("t_start")
    crash = te is not None
    tend = te if crash else float(t[-1])
    yaw = np.radians(np.nan_to_num(g["yaw"])) if "yaw" in g else np.zeros_like(t)
    have_sp = "roll_sp" in g and "pitch_sp" in g
    R = _smooth(np.nan_to_num(g["roll_sp"] if have_sp else g["roll"]), int(fs * (0.5 if have_sp else 1.0)))
    P = _smooth(np.nan_to_num(g["pitch_sp"] if have_sp else g["pitch"]), int(fs * (0.5 if have_sp else 1.0)))
    af, ar = -np.tan(np.radians(P)), np.tan(np.radians(R))           # forward / right (pitch down = forward)
    aN, aE = af * np.cos(yaw) - ar * np.sin(yaw), af * np.sin(yaw) + ar * np.cos(yaw)
    cmd_tilt = np.degrees(np.arctan(np.hypot(aN, aE)))
    # remove the steady wind lean: median commanded tilt vector in calm flight
    calm = air & (t < tend - 5)
    if calm.sum() > fs * 5:
        aN0, aE0 = np.median(aN[calm]), np.median(aE[calm])
    else:
        aN0 = aE0 = 0.0
    move = np.degrees(np.arctan(np.hypot(aN - aN0, aE - aE0)))
    stick = (np.abs(dp) > 8) | (np.abs(dr) > 8)
    stick_recent = _causal_max(stick.astype(float), int(1.5 * fs)) > 0.5
    auto = air & (move > 6) & ~stick_recent & (t < tend)
    att = res.attribution = {"machine": [], "pilot": [], "environment": [], "timeline": [], "have_setpoint": have_sp}
    TL = att["timeline"]
    alt = g.get("alt_rel", np.zeros_like(t))

    def at(arr, x):
        return float(np.interp(x, t, np.nan_to_num(arr)))

    # ---- timeline: pilot actions
    if res.summary.get("takeoff_t") is not None:
        TL.append((res.summary["takeoff_t"], "Take-off"))
    for arr, lab_p, lab_n, thr in ((dth, "Pilot: throttle stick ABOVE centre", "Pilot: throttle stick BELOW centre", 15),
                                   (dy, "Pilot: yaw stick", "Pilot: yaw stick", 15)):
        for sgn, lab in ((1, lab_p), (-1, lab_n)):
            for a, b in _runs(air & (sgn * arr > thr)):
                if (b - a) / fs >= 0.6:
                    bb = min(b, len(t) - 1)
                    if arr is dth:
                        TL.append((float(t[a]), f"{lab} ({np.mean(arr[a:b]):+.0f}%) for {(b - a) / fs:.1f}s; "
                                                f"altitude {alt[a]:.0f} -> {alt[bb]:.0f} m"))
                    else:
                        hd = g.get("yaw")
                        turn = f"; heading {hd[a]:.0f} -> {hd[bb]:.0f} deg" if hd is not None else ""
                        TL.append((float(t[a]), f"{lab} ({np.mean(arr[a:b]):+.0f}%) for {(b - a) / fs:.1f}s{turn}"))
    for a, b in _runs(stick & air):
        if (b - a) / fs >= 0.15:
            TL.append((float(t[a]), f"Pilot: pitch/roll stick - pitch {_stick_word(dp[a], 'pitch')}, roll {_stick_word(dr[a], 'roll')}"))
            ch = np.flatnonzero((np.abs(np.diff(dp[a:b])) > 5) | (np.abs(np.diff(dr[a:b]))> 5))
            for c in ch[:4]:
                k = a + c + 1
                TL.append((float(t[k]), f"Pilot: stick changes to pitch {_stick_word(dp[k], 'pitch')}, roll {_stick_word(dr[k], 'roll')}"))
    gi = res.control.get("gps", {})
    for name, info in gi.items():
        if "t_fail" in info:
            TL.append((info["t_fail"], f"{name} receiver lost its fix (stays bad)"))
        if "t_drop_start" in info:
            TL.append((info["t_drop_start"], f"{name} satellites start to fall ({info['sats_max']:.0f} -> {info['sats_min']:.0f})"))
        if "t_divergence_start" in info:
            TL.append((info["t_divergence_start"], f"{name} position starts to jump (up to {info['divergence_max_m']:.0f} m off)"))

    # ---- 1) did the autopilot move the model on its own just before the crash?
    drift = None
    for a, b in _runs(auto):
        if (b - a) / fs >= 1.0 and (not crash or t[b - 1] >= tend - 3.0):
            drift = (a, b)
    react = None
    if drift:
        a, b = drift
        t0 = float(t[a])
        # extend to the contact if the tilt continued (pilot may have joined in)
        i_end = int(np.searchsorted(t, tend)) if crash else b
        seg = slice(a, i_end)
        dirn = float(np.degrees(np.arctan2(np.mean(aE[seg] - aE0), np.mean(aN[seg] - aN0))) % 360)
        peak = float(np.max(move[seg]))
        disp = None
        if "pos_n" in g:
            disp = float(np.hypot(g["pos_n"][i_end - 1] - g["pos_n"][a], g["pos_e"][i_end - 1] - g["pos_e"][a]))
        k = np.flatnonzero((t >= t0) & (t <= tend) & ((np.abs(dp) > 10) | (np.abs(dr) > 10)))
        t_react = float(t[k[0]]) if k.size else None
        drift_info = att["drift"] = {"t0": t0, "t_end": float(t[i_end - 1]), "dir_deg": dirn, "dir": _compass16(dirn),
                                     "peak_tilt": peak, "disp_fused_m": disp, "t_react": t_react}
        # what was the pilot doing meanwhile?
        w = (t >= t0) & (t < (t_react or tend))
        doing = []
        if (np.abs(dth[w]) > 15).mean() > 0.2:
            doing.append(f"throttle {'below' if np.mean(dth[w]) < 0 else 'above'} centre (altitude "
                         f"{at(alt, t0):.0f} -> {at(alt, t_react or tend):.0f} m)")
        if (np.abs(dy[w]) > 10).mean() > 0.1:
            doing.append("some yaw")
        drift_info["pilot_doing"] = doing
        txt = (f"From t={t0:.1f}s the AUTOPILOT tilted the model up to {peak:.0f} deg and drove it towards {_compass16(dirn)} "
               f"({dirn:.0f} deg) while the pilot's pitch/roll sticks were CENTRED"
               + (f" (pilot was only using: {', '.join(doing)})" if doing else "") + ". "
               + (f"The autopilot's own position moved {disp:.0f} m (true distance may be larger - the GPS was disturbed). " if disp else ""))
        res.add("Crash" if crash else "Navigation", "BAD", "Uncommanded movement - the autopilot moved the model, not the pilot",
                txt + ("Attitude setpoint reconstructed from the ADRC log." if have_sp else
                       "No setpoint channel: based on the actual tilt (medium confidence)."),
                "high" if have_sp else "medium", t0, issue="uncommanded_drift")
        att["machine"].append(f"Autopilot flew the model {_compass16(dirn)} on its own (tilt up to {peak:.0f} deg, sticks centred) "
                              f"from t={t0:.1f}s")
        TL.append((t0, f"AUTOPILOT starts moving the model {_compass16(dirn)} on its own (sticks centred)"))
        # GPS evidence around the drift
        gps_near = []
        for name, info in gi.items():
            for key, lab in (("t_divergence_start", "position jumped up to %.0f m" % info.get("divergence_max_m", 0)),
                             ("t_drop_start", "satellites %s -> %s" % (f"{info.get('sats_max', 0):.0f}", f"{info.get('sats_min', 0):.0f}"))):
                if key in info and t0 - 8 <= info[key] <= tend:
                    gps_near.append(f"{name} {lab} (from t={info[key]:.1f}s)")
            if "t_fail" in info and info["t_fail"] < tend:
                att["machine"].append(f"{name} receiver had already failed at t={info['t_fail']:.1f}s - the flight continued on one GPS")
        if gps_near:
            att["environment"].append("GPS was corrupted exactly when the drift started: " + "; ".join(gps_near))
            drift_info["gps_cause"] = True
        # pilot reaction
        if t_react is not None:
            react = t_react - t0
            drift_info["reaction_s"] = react
            kk = np.flatnonzero((t >= t_react) & (t <= tend))
            score = np.abs(dp[kk]) + np.abs(dr[kk])
            kf = kk[np.flatnonzero(score > 0.5 * score.max())[-1]] if kk.size else None
            sev = "WARN" if react > 1.5 else "INFO"
            words = f"The pilot's first pitch/roll correction came {react:.1f}s after the drift started (t={t_react:.1f}s)"
            if crash:
                words += f", {tend - t_react:.1f}s before the impact"
            words += "."
            if kf is not None:
                while kf > 0 and dp[kf - 1] == dp[kf] and dr[kf - 1] == dr[kf]:
                    kf -= 1
                fwd, right = -dp[kf], dr[kf]
                if np.hypot(fwd, right) > 30:
                    sdir = float((np.degrees(yaw[kf]) + np.degrees(np.arctan2(right, fwd))) % 360)
                    diff = abs((sdir - dirn + 180) % 360 - 180)
                    drift_info.update(final_input_t=float(t[kf]), final_input_dir=sdir, final_vs_drift_deg=diff,
                                      final_pitch_pct=float(dp[kf]), final_roll_pct=float(dr[kf]))
                    stick_txt = f"pitch {_stick_word(dp[kf], 'pitch')}, roll {_stick_word(dr[kf], 'roll')}"
                    if diff < 60:
                        words += (f" The last input (t={t[kf]:.2f}s: {stick_txt}) pointed towards {_compass16(sdir)} - the SAME "
                                  "direction the model was already drifting, i.e. towards the obstacle instead of away from it.")
                        att["pilot"].append(f"Final stick input at t={t[kf]:.2f}s ({stick_txt}) pushed the model further "
                                            f"{_compass16(sdir)}, the way it was already drifting")
                        sev = "WARN"
                    elif diff > 120:
                        words += f" The last input (t={t[kf]:.2f}s: {stick_txt}) was a correct brake (opposite to the drift)."
                    else:
                        words += f" The last input (t={t[kf]:.2f}s: {stick_txt}) was sideways to the drift."
            if react > 1.5:
                att["pilot"].append(f"Slow reaction: {react:.1f}s from drift start to the first pitch/roll correction")
            res.add("Pilot", sev, "Pilot reaction to the drift", words, "medium", t_react, issue="pilot_reaction")
            TL.append((t_react, f"Pilot first reacts on pitch/roll ({react:.1f}s after drift start)"))
        elif crash:
            att["pilot"].append("No pitch/roll correction at all before the impact")
    # ---- 2) upset commanded by a stick (no autopilot drift)
    if crash and not drift and up.get("t_upset") is not None:
        w = (t >= up["t_start"] - 1.5) & (t <= up["t_upset"])
        if w.any() and max(np.max(np.abs(dp[w])), np.max(np.abs(dr[w]))) >= 60:
            k = np.flatnonzero(w)[int(np.argmax(np.abs(dp[w]) + np.abs(dr[w])))]
            k0 = np.flatnonzero(w & ((np.abs(dp) > 20) | (np.abs(dr) > 20)))
            t_in = float(t[k0[0]]) if k0.size else float(t[k])
            res.add("Crash", "BAD", "The upset followed a full stick input",
                    f"At t={t_in:.2f}s the pilot moved the stick to pitch {_stick_word(dp[k], 'pitch')}, roll "
                    f"{_stick_word(dr[k], 'roll')}; the model followed it over to {up['tilt_peak']:.0f} deg. "
                    "The tilt was COMMANDED - not a motor or sensor failure.", "high", t_in, issue="pilot_input")
            att["pilot"].append(f"Full stick input at t={t_in:.2f}s started the upset")
            TL.append((t_in, "Pilot: full stick input -> model tips over"))
            # did the autopilot level the model once the stick was released?
            rel = np.flatnonzero((t > t[k]) & (np.abs(dp) < 5) & (np.abs(dr) < 5))
            if rel.size:
                tr = float(t[rel[0]])
                tilt = g.get("_tilt")
                w2 = (t >= tr + 0.3) & (t <= tr + 2.5)
                stuck = (tilt[w2] > 45).mean() if tilt is not None and w2.any() else 0
                if stuck > 0.8:
                    res.add("Crash", "BAD", "Autopilot did not level the model after the stick was released",
                            f"Stick back to centre at t={tr:.2f}s, but the model stayed beyond 45 deg for the next 2 s "
                            "(it should be level within ~0.5 s). In a self-levelling mode this is a firmware / mode / "
                            "tilt-limit problem: the vendor must explain it.", "high", tr, issue="no_recovery")
                    att["machine"].append(f"Autopilot did not recover the attitude after the stick was released (t={tr:.2f}s)")
                    TL.append((tr, "Stick released - but the autopilot does NOT level the model"))
    # ---- 3) contact / upset / end
    if up.get("t_contact"):
        TL.append((up["t_contact"], f"CONTACT with an object at {up.get('alt_at_start', 0):.1f} m (yaw kick "
                                    f"{up.get('yaw_kick_dps', 0):.0f} deg/s)"))
    if up.get("t_upset"):
        TL.append((up["t_upset"], f"Model past 60 deg - out of control (peak {up.get('tilt_peak', 0):.0f} deg)"))
    if up.get("t_impact"):
        TL.append((up["t_impact"], f"Impact {up.get('peak_accel_ms2', 0) / G:.0f} g at {up.get('alt_at_impact', 0):.1f} m"))
    if up.get("log_ended_falling"):
        vz, al = up["log_ended_falling"]
        TL.append((float(t[-1]), f"Log ends: still {al:.1f} m up, falling {-vz:.1f} m/s"))
    if up.get("cause_motor"):
        att["machine"].append(f"Motor M{up['cause_motor']} lost thrust before the upset")
    # operational factors
    if crash and up.get("alt_at_start") is not None and up["alt_at_start"] < 15 and any("t_fail" in i or "t_drop_start" in i
                                                                                          for i in gi.values()):
        att["pilot"].append(f"Flew low ({up['alt_at_start']:.0f} m) near obstacles while GPS was degraded "
                            "(position hold cannot be trusted there)")
    # ---- verdict
    if not crash:
        att["verdict"] = "No crash in this log."
        att["primary"] = "NONE"
    elif drift and att["environment"]:
        att["primary"] = "MACHINE / NAVIGATION (bad GPS data)"
        att["verdict"] = ("The drift was NOT caused by the pilot's pitch/roll sticks: the autopilot moved the model by itself while "
                          "its GPS data was corrupted. Pilot handling (late / wrong-direction correction, flying low near "
                          "obstacles with degraded GPS) contributed to the impact.")
    elif drift:
        att["primary"] = "MACHINE (autopilot moved the model on its own)"
        att["verdict"] = ("The autopilot moved the model without stick input; no GPS evidence was found, so the reason may be "
                          "wind, a mode/mission command, or a navigation fault.")
    elif any("Full stick" in p for p in att["pilot"]):
        att["primary"] = "PILOT INPUT" + (" + AUTOPILOT DID NOT RECOVER" if att["machine"] else "")
        att["verdict"] = ("The upset started with a full stick input from the pilot."
                          + (" The autopilot then failed to level the model when the stick was released, which turned a "
                             "manoeuvre into a crash." if att["machine"] else ""))
    elif up.get("cause_motor"):
        att["primary"] = "MACHINE (propulsion)"
        att["verdict"] = "A motor/prop/ESC lost thrust before the upset."
    elif up.get("t_contact"):
        att["primary"] = "PILOT / OPERATION (flew into an obstacle)"
        att["verdict"] = "The model flew into an object while the autopilot and pilot were in control; no technical fault found first."
    else:
        att["primary"] = "UNDETERMINED"
        att["verdict"] = "The log does not show a clear first cause."
    att["timeline"] = sorted(TL, key=lambda x: x[0])
    if crash:
        res.add("Crash", "INFO", f"Who caused it: {att['primary']}", att["verdict"], "medium" if drift else "high", te)


def _stick_word(dev, axis):
    a = abs(dev)
    amt = "full" if a > 80 else "large" if a > 40 else "small" if a > 8 else "centre"
    if amt == "centre":
        return "centre"
    if axis == "pitch":
        d = "FORWARD (nose down)" if dev < 0 else "BACK (nose up)"
    elif axis == "roll":
        d = "LEFT" if dev < 0 else "RIGHT"
    else:
        d = "low" if dev < 0 else "high"
    return f"{amt} {d} ({dev:+.0f}%)"
