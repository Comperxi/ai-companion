"""Runtime fix for qwen-tts-hf 0.1.1.post1 on Transformers 5.x.

qwen_tts registers its own "default" RoPE initializer in transformers' ROPE_INIT_FUNCTIONS.
That initializer reads ``config.rope_theta``, but MimiConfig (used by the 12 Hz speech
tokenizer) only has ``config.rope_parameters["rope_theta"]``. Because transformers'
``_init_weights`` merges ROPE_INIT_FUNCTIONS over the module's own default, loading any
Qwen3-TTS model fails with ``'MimiConfig' object has no attribute 'rope_theta'``.

Call ``apply()`` once before loading a model. Also see workers/tts/pyproject.toml:
transformers is pinned below 5.21 because 5.21 made ``MimiModel.upsample`` a read-only
property, which qwen_tts' tokenizer encoder assigns to.
"""
from __future__ import annotations


def apply() -> None:
    import qwen_tts  # noqa: F401  (registers its "default" initializer on import)
    from qwen_tts import _transformers_compat as compat
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    original = compat._default_rope_parameters

    def default_rope(config, device=None, seq_len=None, layer_type=None):
        if not hasattr(config, "rope_theta"):
            params = getattr(config, "rope_parameters", None) or {}
            if "rope_theta" in params:
                # Same formula as qwen_tts, reading the base from rope_parameters.
                return original(_WithTheta(config, params["rope_theta"]), device, seq_len, layer_type)
        return original(config, device, seq_len, layer_type)

    compat._default_rope_parameters = default_rope
    if ROPE_INIT_FUNCTIONS.get("default") is original:
        ROPE_INIT_FUNCTIONS["default"] = default_rope


class _WithTheta:
    """Read-only view of a config that adds a ``rope_theta`` attribute."""

    def __init__(self, config, rope_theta: float) -> None:
        self._config = config
        self.rope_theta = rope_theta

    def __getattr__(self, name):
        return getattr(self._config, name)
