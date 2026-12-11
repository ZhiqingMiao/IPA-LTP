"""Waypoint-driven synthetic trajectories with low/high maneuverability envelopes.

Motion follows bounded speed and turn commands with first-order response dynamics.
Optional duration intervention supports paired sustained-turn experiments.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.io as scio


CLASS_NAMES = ["large_aircraft", "small_aircraft"]
MODE_NAMES = ["CV", "CA", "CT", "BURST"]
# Local motion labels are assigned post hoc from the generated kinematics.
# They are dataset-diagnostic labels, not separate dynamic modes fed to a tracker.
CV_TURN_RATE_DEG_S = 0.08
CV_ACCEL_NORM_MPS2 = 0.35
CA_LONG_ACCEL_MPS2 = 0.35
CA_TURN_RATE_DEG_S = 0.50

ENVELOPES = {
    "large_aircraft": {
        "v_init": (180.0, 250.0),
        "v_min": 150.0,
        "v_max": 260.0,
        "v_target": (185.0, 245.0),
        "omega_max_deg": 2.0,
        "omega_work_frac": 0.70,
        "omega_noise_deg_s": 0.06,
        "a_cmd_max": 4.5,
        "cruise_accel_noise_mps2": 0.8,
        "speed_tau_s": (90.0, 180.0),
        "turn_tau_s": (22.0, 48.0),
        "switch_lead_time_s": 60.0,
        "max_heading_change_deg": 100.0,
        "waypoint_count": (4, 7),
        "profile_probs": (0.40, 0.45, 0.15),  # transit, patrol, maneuver
        "burst_prob": 0.0,
        "burst_count_range": (0, 0),
        "burst_duration_frames": (0, 0),
        "burst_omega_frac": 1.0,
        "burst_a_cmd_max": 4.5,
    },
    "small_aircraft": {
        "v_init": (230.0, 400.0),
        "v_min": 180.0,
        "v_max": 450.0,
        "v_target": (260.0, 360.0),
        "omega_max_deg": 18.0,
        "omega_work_frac": 0.42,
        "omega_noise_deg_s": 0.18,
        "a_cmd_max": 16.0,
        "cruise_accel_noise_mps2": 2.0,
        "speed_tau_s": (30.0, 80.0),
        "turn_tau_s": (10.0, 26.0),
        "switch_lead_time_s": 22.0,
        "max_heading_change_deg": 150.0,
        "waypoint_count": (5, 9),
        "profile_probs": (0.20, 0.45, 0.35),
        "burst_prob": 0.55,
        "burst_count_range": (1, 2),
        "burst_duration_frames": (1, 2),
        "burst_omega_frac": 0.95,
        "burst_a_cmd_max": 22.0,
    },
}

PROFILE_NAMES = ["transit", "patrol", "maneuver"]


def value_token(value: float) -> str:
    return ("%g" % float(value)).replace("-", "m").replace(".", "p")


def measurement_sigma_for_class(class_id: int, args: argparse.Namespace) -> float:
    if args.measurement_noise_mode == "global_xy":
        return float(args.sigma_z)
    if class_id == 0:
        return float(args.large_sigma_z)
    if class_id == 1:
        return float(args.small_sigma_z)
    raise ValueError(f"Unknown class_id: {class_id}")


def unit(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)


def wrap_pi(value: float) -> float:
    return (value + math.pi) % (2.0 * math.pi) - math.pi


def clip(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def integrate_ct_position(
    pos: np.ndarray,
    speed_prev: float,
    speed_next: float,
    heading_prev: float,
    omega: float,
    dt: float,
) -> np.ndarray:
    """Integrate one coordinated-turn step with a constant turn rate.

    Speed is allowed to change over the scan interval; the position update uses
    the trapezoidal speed average. For near-zero turn rates, the CT arc formula
    degenerates to a midpoint-heading straight segment.
    """
    speed_step = 0.5 * (speed_prev + speed_next)
    delta_heading = omega * dt
    if abs(omega) < 1e-8:
        mid_heading = heading_prev + 0.5 * delta_heading
        return pos + speed_step * dt * unit(mid_heading)

    heading_next = heading_prev + delta_heading
    delta = np.array(
        [
            math.sin(heading_next) - math.sin(heading_prev),
            math.cos(heading_prev) - math.cos(heading_next),
        ],
        dtype=np.float64,
    )
    return pos + (speed_step / omega) * delta


def sample_point(rng: np.random.Generator, limit_m: float) -> np.ndarray:
    return rng.uniform(-limit_m, limit_m, size=2)


def sample_waypoints(profile_id: int, env: dict, rng: np.random.Generator, args: argparse.Namespace) -> np.ndarray:
    lo, hi = env["waypoint_count"]
    if PROFILE_NAMES[profile_id] == "transit":
        count = int(rng.integers(max(3, lo - 1), max(4, lo + 2)))
    elif PROFILE_NAMES[profile_id] == "maneuver":
        count = int(rng.integers(max(lo + 1, 5), hi + 2))
    else:
        count = int(rng.integers(lo, hi + 1))

    limit = args.route_limit_m
    if PROFILE_NAMES[profile_id] == "transit":
        angle = rng.uniform(-math.pi, math.pi)
        offset = unit(angle + math.pi / 2.0) * rng.uniform(-0.35 * limit, 0.35 * limit)
        start = -unit(angle) * rng.uniform(0.55 * limit, 0.95 * limit) + offset
        end = unit(angle) * rng.uniform(0.55 * limit, 0.95 * limit) + offset
        mids = []
        for i in range(max(0, count - 2)):
            alpha = (i + 1) / max(1, count - 1)
            jitter = rng.normal(0.0, 0.10 * limit, size=2)
            mids.append((1 - alpha) * start + alpha * end + jitter)
        pts = [start, *mids, end]
    elif PROFILE_NAMES[profile_id] == "patrol":
        center = sample_point(rng, 0.35 * limit)
        radius = rng.uniform(0.18 * limit, 0.45 * limit)
        base = rng.uniform(-math.pi, math.pi)
        pts = []
        for i in range(count):
            angle = base + 2.0 * math.pi * i / count + rng.normal(0.0, 0.25)
            pts.append(center + radius * unit(angle) + rng.normal(0.0, 0.04 * limit, size=2))
    else:
        max_turn = math.radians(env.get("max_heading_change_deg", 180.0))
        pts = [sample_point(rng, 0.78 * limit)]
        prev_angle = None
        for _ in range(1, count):
            if prev_angle is None:
                step_angle = rng.uniform(-math.pi, math.pi)
            else:
                step_angle = wrap_pi(prev_angle + rng.uniform(-max_turn, max_turn))
            step_len = rng.uniform(0.20 * limit, 0.48 * limit)
            nxt = pts[-1] + step_len * unit(step_angle)
            if np.any(np.abs(nxt) > limit):
                nxt = sample_point(rng, 0.80 * limit)
                step_angle = math.atan2(nxt[1] - pts[-1][1], nxt[0] - pts[-1][0])
            pts.append(nxt)
            prev_angle = step_angle

    waypoints = np.asarray(pts, dtype=np.float64)
    return np.clip(waypoints, -limit, limit)


def classify_motion(omega_deg: float, accel_norm: float, long_accel: float, allow_burst_label: bool = False) -> int:
    turn_abs = abs(omega_deg)
    long_accel_abs = abs(long_accel)
    if turn_abs < CV_TURN_RATE_DEG_S and accel_norm < CV_ACCEL_NORM_MPS2:
        return 0  # CV
    if long_accel_abs >= CA_LONG_ACCEL_MPS2 and turn_abs <= CA_TURN_RATE_DEG_S:
        return 1  # CA: longitudinal acceleration with low-to-moderate turn rate
    if turn_abs >= CV_TURN_RATE_DEG_S:
        return 2  # CT
    if long_accel_abs >= CA_LONG_ACCEL_MPS2:
        return 1  # CA
    return 3 if allow_burst_label else 2  # coupled turn/acceleration


def quality_ok(x: np.ndarray, speed: np.ndarray, accel_norm: np.ndarray, omega: np.ndarray, class_id: int, args: argparse.Namespace) -> bool:
    class_name = CLASS_NAMES[class_id]
    env = ENVELOPES[class_name]
    pos = x[:, 0:2]
    max_abs_pos = np.max(np.abs(pos), axis=1)
    omega_deg = np.abs(np.rad2deg(omega))

    near_20km = float(np.mean(max_abs_pos >= args.area_half_m - 20000.0))
    near_10km = float(np.mean(max_abs_pos >= args.area_half_m - 10000.0))
    speed_near_ceiling = float(np.mean(speed >= 0.97 * env["v_max"]))
    speed_near_floor = float(np.mean(speed <= env["v_min"] + 2.0))
    turn_near_limit = float(np.mean(omega_deg >= 0.90 * env["omega_max_deg"]))
    straight_frac = float(np.mean((omega_deg < 0.05) & (accel_norm < 0.2)))

    if np.any(max_abs_pos > args.area_half_m - args.area_margin_m):
        return False
    if near_20km > args.max_near_20km_frac or near_10km > args.max_near_10km_frac:
        return False
    if speed_near_ceiling > args.max_speed_near_limit_frac or speed_near_floor > args.max_speed_near_limit_frac:
        return False
    if turn_near_limit > args.max_turn_near_limit_frac:
        return False
    if straight_frac > args.max_straight_frac_per_track:
        return False
    if np.max(accel_norm) > args.max_accel_guard_mps2[class_id]:
        return False
    return True


def simulate_one(frame_count: int, class_id: int, rng: np.random.Generator, args: argparse.Namespace):
    class_name = CLASS_NAMES[class_id]
    env = ENVELOPES[class_name]
    speed_floor = env["v_min"] + args.speed_margin_mps
    speed_ceiling = env["v_max"] - args.speed_margin_mps
    omega_work_max = math.radians(env["omega_max_deg"] * env["omega_work_frac"])

    profile_probs = np.asarray(env["profile_probs"], dtype=np.float64)
    for _ in range(args.max_attempts):
        profile_id = int(rng.choice(len(PROFILE_NAMES), p=profile_probs / profile_probs.sum()))
        waypoints = sample_waypoints(profile_id, env, rng, args)
        pos = waypoints[0] + rng.normal(0.0, 2500.0, size=2)
        wp_idx = 1 if len(waypoints) > 1 else 0
        heading = math.atan2(waypoints[wp_idx, 1] - pos[1], waypoints[wp_idx, 0] - pos[0])
        heading += rng.normal(0.0, 0.18)
        spd = float(rng.uniform(*env["v_init"]))
        spd = clip(spd, speed_floor, speed_ceiling)
        target_speed = clip(float(rng.uniform(*env["v_target"])), speed_floor, speed_ceiling)
        speed_tau = float(rng.uniform(*env["speed_tau_s"]))
        turn_tau = float(rng.uniform(*env["turn_tau_s"]))
        omega_state = 0.0
        duration_event = None
        accel_state = 0.0

        burst_intervals = []
        if (
            args.enable_burst
            and PROFILE_NAMES[profile_id] == "maneuver"
            and env.get("burst_prob", 0.0) > 0.0
            and rng.random() < env["burst_prob"]
        ):
            n_burst = int(rng.integers(env["burst_count_range"][0], env["burst_count_range"][1] + 1))
            cursor = 6
            for _ in range(n_burst):
                dur = int(rng.integers(env["burst_duration_frames"][0], env["burst_duration_frames"][1] + 1))
                latest_start = frame_count - dur - 6
                if cursor >= latest_start:
                    break
                start = int(rng.integers(cursor, latest_start))
                burst_intervals.append((start, start + dur))
                cursor = start + dur + 3
        burst_sign_by_start = {}

        x = np.zeros((frame_count, 6), dtype=np.float64)
        speed = np.zeros(frame_count, dtype=np.float64)
        accel_norm = np.zeros(frame_count, dtype=np.float64)
        omega_actual = np.zeros(frame_count, dtype=np.float64)
        burst_flag = np.zeros(frame_count, dtype=np.int8)
        mode_step = np.zeros(frame_count - 1, dtype=np.int16)
        profile_step = np.full(frame_count - 1, profile_id, dtype=np.int16)

        vel = spd * unit(heading)
        x[0, 0:2] = pos
        x[0, 2:4] = vel
        speed[0] = spd
        valid = True

        for t in range(1, frame_count):
            target = waypoints[wp_idx]
            to_target = target - pos
            dist = float(np.linalg.norm(to_target))
            switch_radius = max(1500.0, env["switch_lead_time_s"] * spd)
            if dist < switch_radius:
                if wp_idx >= len(waypoints) - 1:
                    max_turn = math.radians(env.get("max_heading_change_deg", 180.0))
                    extend_angle = wrap_pi(heading + rng.uniform(-max_turn, max_turn))
                    extend_len = rng.uniform(0.20, 0.48) * args.route_limit_m
                    extension = pos + extend_len * unit(extend_angle)
                    extension = np.clip(extension, -args.route_limit_m, args.route_limit_m)
                    waypoints = np.vstack([waypoints, extension])
                wp_idx += 1
                target = waypoints[wp_idx]
                to_target = target - pos
                target_speed = clip(float(rng.uniform(*env["v_target"])), speed_floor, speed_ceiling)
                speed_tau = float(rng.uniform(*env["speed_tau_s"]))
                turn_tau = float(rng.uniform(*env["turn_tau_s"]))

            prev_vel = vel.copy()
            prev_heading = heading
            desired_heading = math.atan2(to_target[1], to_target[0])
            heading_err = wrap_pi(desired_heading - heading)
            omega_noise = math.radians(env["omega_noise_deg_s"]) * rng.normal()
            active_interval = None
            for s, e in burst_intervals:
                if s <= t < e:
                    active_interval = (s, e)
                    break
            in_burst = active_interval is not None

            if in_burst:
                # Optional pressure-test maneuver. Disabled in the main Synthetic
                # dataset and enabled only when --enable_burst is passed.
                # turn_sign is locked across the whole interval to avoid
                # one-frame overshoot and opposite-direction correction.
                s_key = active_interval[0]
                if s_key not in burst_sign_by_start:
                    burst_sign_by_start[s_key] = 1.0 if heading_err >= 0.0 else -1.0
                turn_sign = burst_sign_by_start[s_key]
                omega_limit = math.radians(env["omega_max_deg"] * env["burst_omega_frac"])
                omega_cmd = turn_sign * omega_limit * float(rng.uniform(0.85, 1.0))
                omega_state = omega_cmd
                accel_target = -float(env.get("burst_a_cmd_max", env["a_cmd_max"]))
                accel_state = accel_target
                burst_flag[t] = 1
            else:
                omega_target = clip(heading_err / max(turn_tau, 1.0), -omega_work_max, omega_work_max)
                # Optionally retain the naturally triggered turn command.
                if getattr(args, 'record_duration_event', False):
                    if duration_event is None and 60 <= t <= 120 and abs(math.degrees(omega_state)) >= 0.5 and abs(math.degrees(omega_target)) >= args.trigger_min_rate and omega_state * omega_target > 0:
                        duration_event = dict(start=t, stop=t+args.hold_frames, command_rad_s=omega_target)
                    if getattr(args, 'duration_enabled', False) and duration_event is not None and t < duration_event['stop']:
                        omega_target = duration_event['command_rad_s']
                rho = float(getattr(args, 'turn_response_rho', 0.88))
                omega_state = rho * omega_state + (1.0 - rho) * omega_target + 0.025 * omega_noise
                omega_cmd = clip(omega_state, -omega_work_max, omega_work_max)
                accel_target = clip((target_speed - spd) / max(speed_tau, 1.0), -env["a_cmd_max"], env["a_cmd_max"])
                accel_target += rng.normal(0.0, env["cruise_accel_noise_mps2"])
                accel_target = clip(accel_target, -env["a_cmd_max"], env["a_cmd_max"])
                accel_state = 0.55 * accel_state + 0.45 * accel_target

            prev_spd = spd
            spd = clip(spd + accel_state * args.dt, speed_floor, speed_ceiling)
            pos = integrate_ct_position(pos, prev_spd, spd, prev_heading, omega_cmd, args.dt)
            heading = wrap_pi(prev_heading + omega_cmd * args.dt)
            vel = spd * unit(heading)

            if np.any(np.abs(pos) > args.area_half_m - args.area_margin_m):
                valid = False
                break

            acc_vec = (vel - prev_vel) / args.dt
            x[t, 0:2] = pos
            x[t, 2:4] = vel
            x[t, 4:6] = acc_vec
            speed[t] = spd
            accel_norm[t] = float(np.linalg.norm(acc_vec))
            omega_actual[t] = wrap_pi(heading - prev_heading) / args.dt
            mode_step[t - 1] = classify_motion(
                np.rad2deg(omega_actual[t]),
                accel_norm[t],
                accel_state,
                allow_burst_label=bool(args.enable_burst and in_burst),
            )

        if valid and quality_ok(x, speed, accel_norm, omega_actual, class_id, args):
            if burst_intervals:
                durations = [e - s for s, e in burst_intervals]
                burst_info = (int(burst_intervals[0][0]), int(durations[0]), int(len(burst_intervals)), int(max(durations)))
            else:
                burst_info = (-1, 0, 0, 0)
            if getattr(args, 'record_duration_event', False):
                args.duration_event = duration_event
            return x, speed, accel_norm, omega_actual, mode_step, profile_step, burst_info

    raise RuntimeError(f"Failed to generate a valid {class_name} trajectory after {args.max_attempts} attempts")


def make_class_ids(track_count: int, rng: np.random.Generator, args: argparse.Namespace) -> np.ndarray:
    if args.strict_class_balance:
        n_large = int(round(track_count * args.class_balance))
        n_large = max(0, min(track_count, n_large))
        class_ids = np.array([0] * n_large + [1] * (track_count - n_large), dtype=np.int16)
        rng.shuffle(class_ids)
        return class_ids
    return (rng.random(track_count) >= args.class_balance).astype(np.int16)


def generate_tracks(track_count: int, frame_count: int, rng: np.random.Generator, args: argparse.Namespace) -> dict:
    x = np.zeros((track_count, frame_count, 6), dtype=np.float32)
    z = np.zeros((track_count, frame_count, 2), dtype=np.float32)
    target_class = np.zeros(track_count, dtype=np.int16)
    speed = np.zeros((track_count, frame_count), dtype=np.float32)
    accel_norm = np.zeros((track_count, frame_count), dtype=np.float32)
    omega = np.zeros((track_count, frame_count), dtype=np.float32)
    mode_step = np.zeros((track_count, frame_count - 1), dtype=np.int16)
    profile_step = np.zeros((track_count, frame_count - 1), dtype=np.int16)
    burst_start = np.full(track_count, -1, dtype=np.int16)
    burst_len = np.zeros(track_count, dtype=np.int16)
    burst_count = np.zeros(track_count, dtype=np.int16)
    primary_burst_len = np.zeros(track_count, dtype=np.int16)
    track_sigma_z = np.zeros(track_count, dtype=np.float32)

    class_ids = make_class_ids(track_count, rng, args)
    for i in range(track_count):
        class_id = int(class_ids[i])
        xi, vi, ai, oi, mi, pi, bi = simulate_one(frame_count, class_id, rng, args)
        sigma_i = measurement_sigma_for_class(class_id, args)
        zi = xi[:, 0:2] + rng.normal(0.0, sigma_i, size=(frame_count, 2))
        x[i] = xi.astype(np.float32)
        z[i] = zi.astype(np.float32)
        target_class[i] = class_id
        track_sigma_z[i] = sigma_i
        speed[i] = vi.astype(np.float32)
        accel_norm[i] = ai.astype(np.float32)
        omega[i] = oi.astype(np.float32)
        mode_step[i] = mi
        profile_step[i] = pi
        burst_start[i], burst_len[i], burst_count[i], primary_burst_len[i] = bi
        if (i + 1) % max(1, track_count // 10) == 0:
            print(f"  {i + 1}/{track_count} tracks")

    detected = np.ones((track_count, frame_count), dtype=np.uint8)
    missing = np.zeros((track_count, frame_count), dtype=np.uint8)
    return {
        "X": x,
        "Z_Cart": z,
        "Z_Target": z.copy(),
        "target_class": target_class.reshape(-1, 1),
        "speed": speed,
        "accel_norm": accel_norm,
        "omega": omega,
        "motion_mode_step": mode_step,
        "profile_step": profile_step,
        "target_detected": detected,
        "missing_mask": missing,
        "burst_start": burst_start.reshape(-1, 1),
        "burst_len": burst_len.reshape(-1, 1),
        "burst_count": burst_count.reshape(-1, 1),
        "primary_burst_len": primary_burst_len.reshape(-1, 1),
        "track_sigma_z": track_sigma_z.reshape(-1, 1),
        "timestamp": (np.arange(frame_count, dtype=np.float32) * float(args.dt)).reshape(1, -1),
    }


def preprocess(raw: dict, scale: float):
    x = raw["X"]
    z = raw["Z_Cart"]
    m, n, _ = x.shape
    inp = np.zeros((m, n, 2), dtype=np.float32)
    true = np.zeros((m, n, 2), dtype=np.float32)
    pred = np.zeros((m, n, 2), dtype=np.float32)
    for t in range(1, n):
        inp[:, t, :] = z[:, t, :] - z[:, t - 1, :]
        true[:, t, :] = x[:, t, 0:2] - z[:, t - 1, :]
        pred[:, t, :] = x[:, t, 0:2] - x[:, t - 1, 0:2]
    return inp[:, 1:, :] / scale, true[:, 1:, :] / scale, pred[:, 1:, :] / scale


def save_split(output_root: Path, split: str, raw: dict, args: argparse.Namespace) -> None:
    inp, true, pred = preprocess(raw, args.position_scale)
    payload = dict(raw)
    payload.update(
        {
            "Input_data": inp.astype(np.float32),
            "True_data": true.astype(np.float32),
            "Pred_data": pred.astype(np.float32),
            "position_scale": np.array([[args.position_scale]], dtype=np.float32),
            "dt": np.array([[args.dt]], dtype=np.float32),
            "sigma_z": np.array([[args.sigma_z]], dtype=np.float32),
            "large_sigma_z": np.array([[args.large_sigma_z]], dtype=np.float32),
            "small_sigma_z": np.array([[args.small_sigma_z]], dtype=np.float32),
            "measurement_noise_mode": args.measurement_noise_mode,
        }
    )
    if split == "track":
        scio.savemat(output_root / "my_data_track.mat", payload, do_compression=True)
        scio.savemat(output_root / "online_track_data.mat", payload, do_compression=True)
    else:
        scio.savemat(output_root / f"my_data_{split}.mat", payload, do_compression=True)
        scio.savemat(output_root / f"raw_{split}.mat", payload, do_compression=True)


def split_quality_stats(raw: dict, args: argparse.Namespace) -> dict:
    x = raw["X"].astype(np.float64)
    z = raw["Z_Cart"].astype(np.float64)
    noise = z - x[:, :, 0:2]
    dist2 = np.sum(noise * noise, axis=-1)
    classes = raw["target_class"].reshape(-1).astype(int)
    speed = raw["speed"].astype(np.float64)
    omega_deg = np.abs(np.rad2deg(raw["omega"].astype(np.float64)))
    accel = raw["accel_norm"].astype(np.float64)
    max_abs_pos = np.max(np.abs(x[:, :, 0:2]), axis=2)

    speed_near = np.zeros_like(speed, dtype=bool)
    turn_near = np.zeros_like(omega_deg, dtype=bool)
    for class_id, class_name in enumerate(CLASS_NAMES):
        env = ENVELOPES[class_name]
        mask = classes == class_id
        speed_near[mask] = speed[mask] >= 0.97 * env["v_max"]
        turn_near[mask] = omega_deg[mask] >= 0.90 * env["omega_max_deg"]

    profile_step = raw.get("profile_step")
    profile_counts = {}
    if profile_step is not None:
        prof = np.asarray(profile_step).reshape(-1)
        profile_counts = {name: int(np.sum(prof == i)) for i, name in enumerate(PROFILE_NAMES)}

    mode_step = np.asarray(raw["motion_mode_step"]).reshape(-1)
    per_class_noise = {}
    for class_id, class_name in enumerate(CLASS_NAMES):
        mask = classes == class_id
        if not np.any(mask):
            continue
        class_noise = noise[mask]
        class_dist2 = np.sum(class_noise * class_noise, axis=-1)
        per_class_noise[class_name] = {
            "configured_sigma_z": float(measurement_sigma_for_class(class_id, args)),
            "noise_std_x": float(np.std(class_noise[:, :, 0])),
            "noise_std_y": float(np.std(class_noise[:, :, 1])),
            "noise_mean_euclidean": float(np.mean(np.sqrt(class_dist2))),
            "noise_strict_rmse": float(np.sqrt(np.mean(class_dist2))),
        }
    return {
        "track_count": int(x.shape[0]),
        "frame_count": int(x.shape[1]),
        "noise_std_x": float(np.std(noise[:, :, 0])),
        "noise_std_y": float(np.std(noise[:, :, 1])),
        "noise_mean_euclidean": float(np.mean(np.sqrt(dist2))),
        "noise_strict_rmse": float(np.sqrt(np.mean(dist2))),
        "missing_rate": float(np.mean(raw["missing_mask"])),
        "class_counts": {name: int(np.sum(classes == i)) for i, name in enumerate(CLASS_NAMES)},
        "speed_mean": float(np.mean(speed)),
        "speed_p50": float(np.percentile(speed, 50)),
        "speed_p95": float(np.percentile(speed, 95)),
        "speed_max": float(np.max(speed)),
        "turn_abs_p50_deg_s": float(np.percentile(omega_deg, 50)),
        "turn_abs_p95_deg_s": float(np.percentile(omega_deg, 95)),
        "turn_abs_max_deg_s": float(np.max(omega_deg)),
        "accel_p95": float(np.percentile(accel, 95)),
        "accel_max": float(np.max(accel)),
        "near_20km_frame_frac": float(np.mean(max_abs_pos >= args.area_half_m - 20000.0)),
        "near_10km_frame_frac": float(np.mean(max_abs_pos >= args.area_half_m - 10000.0)),
        "speed_near_limit_frame_frac": float(np.mean(speed_near)),
        "turn_near_limit_frame_frac": float(np.mean(turn_near)),
        "straight_frame_frac": float(np.mean((omega_deg < 0.05) & (accel < 0.2))),
        "mode_counts": {name: int(np.sum(mode_step == i)) for i, name in enumerate(MODE_NAMES)},
        "profile_counts": profile_counts,
        "per_class_noise": per_class_noise,
    }


def write_sanity(output_root: Path, args: argparse.Namespace, all_stats: dict) -> None:
    payload = {
        "config": {
            key: value
            for key, value in vars(args).items()
            if key != "max_accel_guard_mps2"
        },
        "max_accel_guard_mps2": list(args.max_accel_guard_mps2),
        "class_names": CLASS_NAMES,
        "mode_names": MODE_NAMES,
        "profile_names": PROFILE_NAMES,
        "envelopes": ENVELOPES,
        "splits": all_stats,
    }
    with open(output_root / "data_sanity.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# Synthetic E0 No-Gap Data Sanity",
        "",
        f"- dataset_id: `{args.dataset_id}`",
        f"- generated_at: `{datetime.now(timezone.utc).isoformat()}`",
        f"- purpose: upgraded clean AWACS-like dataset without boundary reflection and with low saturation artifacts",
        f"- dt: `{args.dt}` s",
        f"- frame_count: `{args.frame_count}`",
        f"- duration: `{args.dt * args.frame_count / 60.0:.1f}` min",
        f"- area_size_m: `{args.area_size_m}`",
        f"- measurement_noise_mode: `{args.measurement_noise_mode}`",
        f"- sigma_z_global_xy: `{args.sigma_z}` m",
        f"- large_sigma_z: `{args.large_sigma_z}` m",
        f"- small_sigma_z: `{args.small_sigma_z}` m",
        f"- position_scale: `{args.position_scale}`",
        "",
        "## Key Quality Controls",
        "",
        "- Route/waypoint generation replaces boundary-reflection guidance.",
        "- Target speeds are sampled away from envelope limits; exact speed clipping to aircraft maximum is avoided by a margin.",
        "- Turn-rate commands use a working fraction of the aircraft envelope, leaving extreme maneuvers for stress tests.",
        "- Each generated track is rejected if it has too much near-boundary occupancy, near-limit speed/turn-rate occupancy, or excessive straight-only frames.",
        "",
        "## Split Summary",
        "",
        "| Split | Tracks | Frames | noise std x | noise std y | raw strict RMSE | speed near limit | turn near limit | straight frac | near 20km | near 10km | speed p95 | turn p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in all_stats.keys():
        st = all_stats[split]
        lines.append(
            "| {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.2f} | {:.2f} |".format(
                split,
                st["track_count"],
                st["frame_count"],
                st["noise_std_x"],
                st["noise_std_y"],
                st["noise_strict_rmse"],
                st["speed_near_limit_frame_frac"],
                st["turn_near_limit_frame_frac"],
                st["straight_frame_frac"],
                st["near_20km_frame_frac"],
                st["near_10km_frame_frac"],
                st["speed_p95"],
                st["turn_abs_p95_deg_s"],
            )
        )
    lines.extend(["", "## Class Counts", ""])
    for split in all_stats.keys():
        lines.append(f"- `{split}`: `{all_stats[split]['class_counts']}`")
    lines.extend(["", "## Motion/Profile Counts", ""])
    for split in all_stats.keys():
        lines.append(f"- `{split}` modes: `{all_stats[split]['mode_counts']}`")
        lines.append(f"- `{split}` profiles: `{all_stats[split]['profile_counts']}`")
    lines.extend(["", "## Measurement Noise By Class", ""])
    lines.append("| Split | Class | configured sigma | noise std x | noise std y | mean Euclidean | strict RMSE |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for split in all_stats.keys():
        for class_name, st in all_stats[split]["per_class_noise"].items():
            lines.append(
                "| {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
                    split,
                    class_name,
                    st["configured_sigma_z"],
                    st["noise_std_x"],
                    st["noise_std_y"],
                    st["noise_mean_euclidean"],
                    st["noise_strict_rmse"],
                )
            )
    with open(output_root / "data_sanity.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Synthetic no-gap AWACS-like data with route-level quality controls.")
    p.add_argument("--preset", choices=["pilot", "full"], default="pilot")
    p.add_argument("--output_root", type=str, default=None)
    p.add_argument("--dataset_id", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_tracks", type=int, default=None)
    p.add_argument("--val_tracks", type=int, default=None)
    p.add_argument("--test_tracks", type=int, default=None)
    p.add_argument("--online_tracks", type=int, default=None)
    p.add_argument("--frame_count", type=int, default=300)
    p.add_argument("--dt", type=float, default=6.0)
    p.add_argument("--area_size_m", type=float, default=400000.0)
    p.add_argument("--route_limit_m", type=float, default=165000.0)
    p.add_argument("--area_margin_m", type=float, default=2500.0)
    p.add_argument("--measurement_noise_mode", choices=["global_xy", "class_xy"], default="class_xy")
    p.add_argument("--sigma_z", type=float, default=800.0)
    p.add_argument("--large_sigma_z", type=float, default=400.0)
    p.add_argument("--small_sigma_z", type=float, default=1200.0)
    p.add_argument("--position_scale", type=float, default=2700.0)
    p.add_argument("--class_balance", type=float, default=0.5)
    p.add_argument("--strict_class_balance", action="store_true")
    p.add_argument("--enable_burst", action="store_true")
    p.add_argument("--speed_margin_mps", type=float, default=8.0)
    p.add_argument("--max_attempts", type=int, default=2500)
    p.add_argument("--max_near_20km_frac", type=float, default=0.10)
    p.add_argument("--max_near_10km_frac", type=float, default=0.02)
    p.add_argument("--max_speed_near_limit_frac", type=float, default=0.04)
    p.add_argument("--max_turn_near_limit_frac", type=float, default=0.04)
    p.add_argument("--max_straight_frac_per_track", type=float, default=0.40)
    args = p.parse_args()

    args.area_half_m = args.area_size_m / 2.0
    args.max_accel_guard_mps2 = (16.0, 88.0)
    if args.measurement_noise_mode == "class_xy":
        noise_token = f"classnoise{value_token(args.large_sigma_z)}_{value_token(args.small_sigma_z)}"
    else:
        noise_token = f"sigma{value_token(args.sigma_z)}"
    if args.preset == "pilot":
        defaults = (
            200,
            50,
            50,
            0,
            f"data/synthetic/E0_no_gap_{noise_token}_pilot_seed0",
            f"synthetic_E0_no_gap_{noise_token}_pilot_seed0",
        )
    else:
        defaults = (
            4800,
            600,
            600,
            0,
            f"data/synthetic/E0_no_gap_{noise_token}_6000_seed0",
            f"synthetic_E0_no_gap_{noise_token}_6000_seed0",
        )
    args.train_tracks = defaults[0] if args.train_tracks is None else args.train_tracks
    args.val_tracks = defaults[1] if args.val_tracks is None else args.val_tracks
    args.test_tracks = defaults[2] if args.test_tracks is None else args.test_tracks
    args.online_tracks = defaults[3] if args.online_tracks is None else args.online_tracks
    args.output_root = args.output_root or defaults[4]
    args.dataset_id = args.dataset_id or defaults[5]
    return args


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    counts = {
        "train": args.train_tracks,
        "val": args.val_tracks,
        "test": args.test_tracks,
    }
    if args.online_tracks > 0:
        counts["track"] = args.online_tracks
    all_stats = {}
    for split, count in counts.items():
        print(f"Generating {split}: {count} tracks")
        raw = generate_tracks(count, args.frame_count, rng, args)
        save_split(output_root, split, raw, args)
        all_stats[split] = split_quality_stats(raw, args)

    config = {
        "class_names": CLASS_NAMES,
        "mode_names": MODE_NAMES,
        "profile_names": PROFILE_NAMES,
        "envelopes": ENVELOPES,
        "generator": "synthetic_route_filtered_no_gap",
        "notes": [
            "Synthetic uses route/waypoint generation and post-generation quality filtering.",
            "No missed detections or clutter are included in E0_no_gap.",
        ],
        **{
            key: value
            for key, value in vars(args).items()
            if key != "max_accel_guard_mps2"
        },
        "max_accel_guard_mps2": list(args.max_accel_guard_mps2),
    }
    with open(output_root / "dataset_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    write_sanity(output_root, args, all_stats)
    print(f"Wrote {output_root}")


if __name__ == "__main__":
    main()
