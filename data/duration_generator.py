"""Sustained-turn variant of the shared synthetic trajectory generator.

Pass hold_frames, trigger_min_rate andduration_enabled in args. Setting
duration_enabled=False records the same trigger for the paired control.
"""
try:
    from .synthetic_generator import simulate_one as _simulate_one
except ImportError:
    from synthetic_generator import simulate_one as _simulate_one


def simulate_one(frame_count, class_id, rng, args):
    args.record_duration_event = True
    return _simulate_one(frame_count, class_id, rng, args)
