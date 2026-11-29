from .base import SnapshotEnv


def make_env(cfg: dict) -> SnapshotEnv:
    """Build an environment from the ``env`` section of a config."""
    name = cfg["name"].lower()
    kwargs = {k: v for k, v in cfg.items() if k != "name"}
    if name == "pusht":
        from .pusht import PushTEnv

        return PushTEnv(**kwargs)
    if name in ("atari", "breakout"):
        from .atari import AtariEnv

        return AtariEnv(**kwargs)
    if name == "toy":
        from .toy import ToyPushEnv

        return ToyPushEnv(**kwargs)
    raise ValueError(f"Unknown env {cfg['name']!r} (expected 'pusht', 'atari' or 'toy')")


__all__ = ["SnapshotEnv", "make_env"]
