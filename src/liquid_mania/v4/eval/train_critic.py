"""Thin CLI shim forwarding ``python -m liquid_mania.v4.eval.train_critic`` to ``critic.main``."""

from __future__ import annotations

from liquid_mania.v4.eval.critic import main

if __name__ == "__main__":
    main()
