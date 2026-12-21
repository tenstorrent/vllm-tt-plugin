# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""vLLM-Omni plugin entry points: the TT Omni platform and the TT pipelines.

``pyproject.toml`` declares both under vLLM-Omni's entry-point groups, which only
vLLM-Omni loads, and declares ``vllm_general_plugin`` under vLLM's general
plugins so the pipelines exist before ``vllm serve --omni`` reads a deploy
config. Like the core plugin's entry points, all gate on ``import ttnn``.
"""

from vllm_tt_plugin.logger import init_tt_logger

logger = init_tt_logger(__name__)


def omni_platform_plugin() -> str | None:
    """Return the TT Omni platform class when TT runtime libraries are present.

    Returns
    -------
    str or None
        The qualified name of ``TTOmniPlatform``, or ``None`` when ``ttnn`` does
        not import, so vLLM-Omni goes on detecting other platforms.
    """
    try:
        import ttnn  # noqa: F401
    except Exception as exc:
        logger.debug("TT Omni platform is not available because: %s", exc)
        return None
    return "vllm_tt_plugin.omni.platform.TTOmniPlatform"


def vllm_general_plugin() -> None:
    """Run ``register`` from vLLM's general plugins when vLLM-Omni is installed.

    ``vllm serve --omni`` resolves a deploy config's ``pipeline:`` in the API
    server before vLLM-Omni loads its general plugins there, but after vLLM
    loads its own while building the CLI parser. Registering from vLLM's group
    makes ``pipeline: tt_llm`` resolvable at that point. Without vLLM-Omni it
    does nothing, so plain ``vllm serve`` is unaffected.
    """
    try:
        import vllm_omni  # noqa: F401
    except ImportError:
        return
    register()


def register() -> None:
    """Register the TT models and pipelines with vLLM-Omni.

    vLLM-Omni loads this general plugin in every process, after vLLM's general
    plugins; ``vllm_general_plugin`` also calls it from those. Repeat calls
    change nothing. Without ``ttnn`` it does nothing.

    Notes
    -----
    vLLM-Omni resolves a stage's architecture through its own
    ``OmniModelRegistry``, which it builds from vLLM's static model table, so the
    architectures the core plugin registered with vLLM's ``ModelRegistry`` at
    run time (the TT built-ins, ``EXTRA_MODELS_DIR`` bundles, and
    ``TT_MODEL_CLASS_OVERRIDES``) are absent from it. This copies every such
    entry across. An architecture vLLM-Omni already registers keeps its entry.
    """
    try:
        import ttnn  # noqa: F401
    except Exception:
        return
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm_omni.model_executor.models.registry import OmniModelRegistry

    from vllm_tt_plugin.omni.pipelines import register_tt_pipelines

    added = mirror_model_registry(ModelRegistry.models, OmniModelRegistry.models)
    if added:
        logger.info("Registered %d vLLM architectures with vLLM-Omni", len(added))
    register_tt_pipelines()
    register_image_inputs()


IMAGE_INPUTS_ENV = "TT_OMNI_IMAGE_INPUTS"


def parse_image_inputs(value: str) -> dict[str, int]:
    """Parse ``TT_OMNI_IMAGE_INPUTS``: comma-separated ``PipelineClass=N``.

    Examples
    --------
    >>> parse_image_inputs("Ideogram46Pipeline=10, Foo=1")
    {'Ideogram46Pipeline': 10, 'Foo': 1}
    >>> parse_image_inputs("")
    {}
    """
    out = {}
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, count = item.partition("=")
        if not sep or not name.strip() or not count.strip().isdigit() or int(count) < 1:
            raise ValueError(
                f"{IMAGE_INPUTS_ENV}: expected PipelineClass=N with N >= 1, "
                f"got {item!r}"
            )
        out[name.strip()] = int(count)
    return out


def register_image_inputs(
    table: dict | None = None, env: str | None = None
) -> list[str]:
    """Accept reference images for diffusion pipelines vLLM-Omni has no entry for.

    vLLM-Omni's ``/v1/images/edits`` admits at most one image for a pipeline class
    missing from its capability table (``vllm_omni.diffusion.model_metadata``),
    and the API server reads that table without loading the stage's model code.
    A TT bundle whose pipeline takes several references names its class in
    ``TT_OMNI_IMAGE_INPUTS`` (``PipelineClass=N``, the diffusers ``_class_name``
    of the served model); this adds an image-output entry for it. A class
    vLLM-Omni already describes keeps its own entry.

    Returns
    -------
    list[str]
        The classes added.
    """
    import os

    wanted = parse_image_inputs(
        os.environ.get(IMAGE_INPUTS_ENV, "") if env is None else env
    )
    if not wanted:
        return []
    from vllm_omni.diffusion import model_metadata as mm

    table = mm._DIFFUSION_MODEL_METADATA if table is None else table
    added = []
    for name, count in wanted.items():
        if name in table:
            continue
        table[name] = mm.DiffusionModelMetadata(
            supports_multimodal_inputs=True,
            max_multimodal_image_inputs=count,
            final_output_type="image",
        )
        added.append(name)
    if added:
        logger.info(
            "Pipelines that take reference images (%s): %s",
            IMAGE_INPUTS_ENV,
            ", ".join(added),
        )
    return added


def mirror_model_registry(source: dict, target: dict) -> list[str]:
    """Copy the entries of ``source`` that ``target`` lacks into ``target``.

    Parameters
    ----------
    source : dict[str, _BaseRegisteredModel]
        vLLM's ``ModelRegistry.models``: architecture to registered model.
        Not modified; its entry objects are shared with ``target``.
    target : dict[str, _BaseRegisteredModel]
        vLLM-Omni's ``OmniModelRegistry.models``. Mutated in place.

    Returns
    -------
    list[str]
        The architectures added, in ``source`` order. Empty when ``target``
        already holds them, so a repeated call adds nothing.

    Examples
    --------
    >>> target = {"A": "omni-a"}
    >>> mirror_model_registry({"A": "vllm-a", "TTB": "tt-b"}, target)
    ['TTB']
    >>> target
    {'A': 'omni-a', 'TTB': 'tt-b'}
    """
    added = [arch for arch in source if arch not in target]
    for arch in added:
        target[arch] = source[arch]
    return added
