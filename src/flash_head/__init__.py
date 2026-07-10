# Copyright (C) 2026 Embedl AB

"""FlashHead: fast approximate language model head as a vLLM plugin.

FlashHead replaces the standard lm_head (final vocabulary projection layer)
with a clustering-based approximation that only evaluates logits for tokens
in the top-k most similar clusters, delivering significant speedups on
edge devices.

This package integrates FlashHead into vLLM via the official plugin system
(vllm.general_plugins entry point), eliminating the need for source patches
or custom Docker images.
"""

import logging
import os

from flash_head._version import __version__

logger = logging.getLogger(__name__)

_patches_applied = False


def register():
    """vLLM plugin entry point. Called in every process before model init."""
    global _patches_applied
    if _patches_applied:
        return
    _patches_applied = True

    _register_architectures()

    if os.environ.get("FLASHHEAD_ENABLED", "1") == "0":
        logger.info("[FlashHead] Disabled via FLASHHEAD_ENABLED=0")
        return

    from flash_head.patches import apply_all

    apply_all()
    logger.info("[FlashHead] Plugin registered")


FLASHHEAD_ARCH_PREFIX = "FlashHead"


def _strip_flashhead_prefix(architectures):
    """Map any 'FlashHead<Base>' architecture to its base '<Base>' name.

    Returns ``(architectures, changed)`` where ``changed`` is True if at
    least one name was rewritten. Names without the prefix - and the bare
    prefix itself - pass through untouched.
    """
    stripped = []
    changed = False
    for arch in architectures:
        if (
            isinstance(arch, str)
            and arch.startswith(FLASHHEAD_ARCH_PREFIX)
            and len(arch) > len(FLASHHEAD_ARCH_PREFIX)
        ):
            stripped.append(arch[len(FLASHHEAD_ARCH_PREFIX):])
            changed = True
        else:
            stripped.append(arch)
    return stripped, changed


def _register_architectures():
    """Let vLLM load any 'FlashHead<Base>' model by stripping the prefix.

    The 'FlashHead' prefix on a published model's architecture is a safety
    trip, not a distinct model class: stock vLLM (without this plugin) does
    not recognize 'FlashHead<Base>' and refuses to load, so users can never
    silently fall back to the slow dense lm_head. Once THIS plugin is
    installed the prefix has served its purpose, so we transparently strip it
    and let vLLM resolve the standard '<Base>' architecture with its own
    (lazy) model class.

    FlashHead activation is driven entirely by 'flash_head_cache_dir' in the
    model config -- independent of the architecture name -- so this works for
    ANY base architecture vLLM supports, with no hand-maintained allow-list.
    """
    try:
        from vllm import ModelRegistry
    except Exception as e:  # vLLM not importable -- nothing to wrap
        logger.debug("[FlashHead] Architecture shim skipped: %s", e)
        return

    def _wrap(method_name):
        original = getattr(ModelRegistry, method_name, None)
        if original is None or getattr(original, "_flashhead_wrapped", False):
            return

        def _patched(architectures, *args, **kwargs):
            archs = (
                [architectures]
                if isinstance(architectures, str)
                else list(architectures)
            )
            stripped, changed = _strip_flashhead_prefix(archs)
            if changed:
                logger.info(
                    "[FlashHead] Loading %s as base architecture %s",
                    archs, stripped,
                )
                return original(stripped, *args, **kwargs)
            return original(archs, *args, **kwargs)

        setattr(_patched, "_flashhead_wrapped", True)
        setattr(ModelRegistry, method_name, _patched)

    for _name in ("inspect_model_cls", "resolve_model_cls"):
        _wrap(_name)
