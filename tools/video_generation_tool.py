#!/usr/bin/env python3
"""``video_generate``: one tool dispatching to a plugin-registered :class:`VideoGenProvider`
(``agent/video_gen_provider.py`` ABC, ``agent/video_gen_registry.py``, ``plugins/video_gen/<name>/``).

Ships **no in-tree provider**: enable a plugin and select it in ``hermes tools`` → Video
Generation. The tool layer only does lightweight validation; each provider clamps/ignores
unsupported params inside ``generate``. Video edit/extend are deliberately not exposed here.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from agent.video_gen_provider import (
    COMMON_ASPECT_RATIOS,
    COMMON_RESOLUTIONS,
    DEFAULT_ASPECT_RATIO,
    DEFAULT_RESOLUTION,
    error_response)
from tools.registry import registry, tool_error

logger = logging.getLogger(__name__)


VIDEO_GENERATE_SCHEMA: dict[str, Any] = {
    "name": "video_generate",
    # Placeholder: description AND params are rebuilt at get_tool_definitions() time by
    # _build_dynamic_video_schema() from capabilities() + the model's catalog entry. Optional
    # args are advertised ONLY when honored; the handler accepts them regardless (replay compat).
    "description": "(rebuilt at get_definitions() time — see _build_dynamic_video_schema)",
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "Text instruction describing the desired video, motion, "
                    "subject, style, camera movement, etc."
                ),
            },
            "duration": {
                "type": "integer",
                "description": (
                    "Desired video duration in seconds. Providers clamp to "
                    "their supported range. Omit for the provider default."
                ),
            },
            "aspect_ratio": {
                "type": "string",
                "enum": list(COMMON_ASPECT_RATIOS),
                "description": "Output aspect ratio.",
                "default": DEFAULT_ASPECT_RATIO,
            },
            "resolution": {
                "type": "string",
                "enum": list(COMMON_RESOLUTIONS),
                "description": "Output resolution.",
                "default": DEFAULT_RESOLUTION,
            },
            # No ``model`` here: the backend/model is user configuration (``video_gen.model``), never an
            # agent choice (#83080 ruling). Capability-gated args are added by _build_dynamic_video_schema; never statically.
        },
        # NOTE (schema diet, #95681): image_url / reference_image_urls / negative_prompt / audio / seed /
        # upscale are added per-capability by _build_dynamic_video_schema.
        "required": ["prompt"],
    },
}


def _read_video_gen_key(key: str) -> Optional[str]:
    """Return the stripped ``video_gen.<key>`` string from config.yaml, or None."""
    try:
        from hermes_cli.config import cfg_get, load_config
        value = cfg_get(load_config(), "video_gen", key)
    except Exception as exc:
        logger.debug("Could not read video_gen config: %s", exc)
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _read_configured_video_provider() -> Optional[str]:
    return _read_video_gen_key("provider")


def _read_configured_video_model() -> Optional[str]:
    return _read_video_gen_key("model")


def _discovered_registry():
    """Import the provider registry after (idempotent) plugin discovery so user-installed plugins are visible."""
    from agent import video_gen_registry
    from hermes_cli.plugins import _ensure_plugins_discovered
    _ensure_plugins_discovered()
    return video_gen_registry, _ensure_plugins_discovered


def check_video_generation_requirements() -> bool:
    """True when at least one registered provider reports available."""
    registry_mod, _ = _discovered_registry()
    return any(_provider_call(p, "is_available", False) for p in registry_mod.list_providers())


def _resolve_active_provider():
    """Active provider or None; a miss forces a discovery refresh (sessions older than the plugin install)."""
    try:
        registry_mod, ensure_discovered = _discovered_registry()
        provider = registry_mod.get_active_provider()
        if provider is None:
            ensure_discovered(force=True)
            provider = registry_mod.get_active_provider()
        return provider
    except Exception as exc:
        logger.debug("video_gen provider resolution failed: %s", exc)
        return None


def _missing_provider_error(configured: Optional[str]) -> str:
    if configured:
        return json.dumps(error_response(
            error=(f"video_gen.provider='{configured}' is set but no plugin registered that name. "
                   f"Run `hermes plugins list` to see installed video gen backends, or "
                   f"`hermes tools` → Video Generation to pick one."),
            error_type="provider_not_registered", provider=configured))
    return json.dumps(error_response(
        error=("No video generation backend is configured. Run `hermes tools` → "
               "Video Generation to enable one (xAI, FAL, OpenRouter, or DeepInfra)."),
        error_type="no_provider_configured"))


_BOOL_WORDS = {"true": True, "1": True, "yes": True, "on": True,
               "false": False, "0": False, "no": False, "off": False}


def _coerce_int(value: Any) -> Optional[int]:
    try:
        return None if value is None or value == "" else int(value)
    except (TypeError, ValueError):
        return None


def _coerce_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    return _BOOL_WORDS.get(value.strip().lower()) if isinstance(value, str) else None


def _str_arg(value: Any) -> Optional[str]:
    return value.strip() or None if isinstance(value, str) else None


def _normalize_reference_images(value: Any) -> Optional[list[str]]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return None
    return [item.strip() for item in value if isinstance(item, str) and item.strip()] or None


# Reference lists the tool accepts, keyed by the capabilities() count that advertises each one.
_REFERENCE_ARGS = (("reference_image_urls", "max_reference_images", "image"),
                   ("reference_video_urls", "max_reference_videos", "video"),
                   ("reference_audio_urls", "max_reference_audios", "audio"))


def _unsupported_input(caps: dict[str, Any], media: dict[str, Any], camera_motion: Optional[str]) -> Optional[str]:
    """Why the configured model cannot take these inputs exactly as given (None when it can). Refused, never dropped:
    a dropped reference, end frame or camera move would bill a job that ignores the caller's choice."""
    for key, cap, _kind in _REFERENCE_ARGS:
        allowed = int(caps.get(cap) or 0)
        if media.get(key) and len(media[key]) > allowed:
            return (f"{key} takes at most {allowed} items with the configured video model; got {len(media[key])}." if allowed
                    else f"The configured video model does not take {key}.")
    if media.get("end_image_url") and not caps.get("supports_end_image"):
        return "The configured video model does not take an end frame (end_image_url)."
    motions = caps.get("camera_motions") or []
    if camera_motion and camera_motion not in motions:
        return (f"camera_motion '{camera_motion}' is not one of the configured model's: {', '.join(motions)}." if motions
                else "The configured video model has no camera controls (camera_motion).")
    return None


def _confine_reference_media(media: dict[str, Any], task_id: Optional[str]) -> Optional[str]:
    """Sandbox confinement for reference videos/audio, in place; returns an error JSON or None. Videos resolve through the
    same guarded reader as images; audio has no sandbox reader, so a local audio path is refused off the local backend."""
    from tools.image_generation_tool import _confine_source_images  # health: allow PLC0415 -- same lazy chokepoint import as _handle_video_generate
    from tools.image_source import _is_local_terminal_backend  # health: allow PLC0415 -- same lazy chokepoint import as _handle_video_generate
    if media.get("reference_video_urls"):
        _, media["reference_video_urls"], error = _confine_source_images(
            None, media["reference_video_urls"], task_id, permitted=("video",))
        if error is not None:
            return error
    local_audio = [a for a in media.get("reference_audio_urls") or [] if not a.startswith(("http://", "https://", "data:"))]
    if local_audio and not _is_local_terminal_backend():
        return tool_error("reference_audio_urls must be public HTTPS URLs or data: URLs under a sandboxed terminal backend.")
    return None


def _handle_video_generate(args: dict[str, Any], **_kw: Any) -> str:
    prompt = (args.get("prompt") or "").strip()
    image_url = (args.get("image_url") or "").strip() or None
    media: dict[str, Any] = {key: _normalize_reference_images(args.get(key)) for key, _cap, _kind in _REFERENCE_ARGS}
    media["end_image_url"] = _str_arg(args.get("end_image_url"))
    camera_motion = _str_arg(args.get("camera_motion"))
    task_id = _kw.get("task_id")

    # Confinement chokepoint (mirrors image_generate): non-local backends hand providers data: URLs.
    # The end frame rides with the reference images and is split back out afterwards.
    from tools.image_generation_tool import _confine_source_images
    end_image = [media["end_image_url"]] if media["end_image_url"] else []
    image_url, images, confine_error = _confine_source_images(
        image_url, (media["reference_image_urls"] or []) + end_image, task_id)
    if confine_error is None:
        confine_error = _confine_reference_media(media, task_id)
    if confine_error is not None:
        return confine_error
    images = list(images or [])
    media["reference_image_urls"], media["end_image_url"] = (images[:-1] or None, images[-1]) if end_image else (images or None, None)
    # No video API reads our disk, so local paths become data: URLs (guarded read), unless the
    # provider resolves local files itself (FAL uploads them on the managed route); only a
    # provider declaring an inline body budget gets its sources downscaled.
    sources = ([image_url] if image_url else []) + (media["reference_image_urls"] or []) + (
        [media["end_image_url"]] if media["end_image_url"] else [])
    provider = _resolve_active_provider()
    caps = _provider_call(provider, "capabilities", {}) if provider is not None else {}
    if sources and not caps.get("accepts_local_image_paths"):
        from tools.fal_media_inputs import _fit_inline_budget, _inline_local_sources
        try:
            inlined = _inline_local_sources(sources)
        except ValueError as exc:
            return tool_error(str(exc))
        budget = caps.get("max_inline_image_chars")
        if budget:
            inlined = _fit_inline_budget(inlined, int(budget))
        if image_url:
            image_url, inlined = inlined[0], inlined[1:]
        if media["end_image_url"]:
            inlined, media["end_image_url"] = inlined[:-1], inlined[-1]
        media["reference_image_urls"] = inlined or None
    # Coerced BEFORE validation (ordering parity: a bad value raises before a missing prompt).
    optional = {
        "duration": _coerce_int(args.get("duration")),
        "aspect_ratio": (args.get("aspect_ratio") or DEFAULT_ASPECT_RATIO).strip() or DEFAULT_ASPECT_RATIO,
        "resolution": (args.get("resolution") or DEFAULT_RESOLUTION).strip() or DEFAULT_RESOLUTION,
        "negative_prompt": (args.get("negative_prompt") or "").strip() or None,
        "audio": _coerce_bool(args.get("audio")),
        "seed": _coerce_int(args.get("seed")),
        "upscale": _coerce_bool(args.get("upscale"))}

    # Soft validation — providers do their own; our surface never accepts image-only.
    if not prompt:
        return tool_error("prompt is required for video generation")
    if "operation" in args or "video_url" in args:
        return tool_error(
            "video_generate only supports text-to-video, image-to-video, and "
            "reference-to-video; use a provider-specific tool for video edit/extend")
    configured = _read_configured_video_provider()
    if provider is None:
        return _missing_provider_error(configured)
    unsupported = _unsupported_input(caps, media, camera_motion)
    if unsupported:
        return tool_error(unsupported)

    # Config, then provider default; a ``model`` in args is ignored (models do not choose models).
    model = _read_configured_video_model() or provider.default_model()
    kwargs: dict[str, Any] = {
        "model": model, "image_url": image_url, **media, "camera_motion": camera_motion, **optional}
    # Drop None entries so providers see clean defaults.
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    pname = getattr(provider, "name", "?")

    def _err(error: str, error_type: str) -> str:
        return json.dumps(error_response(
            error=error, error_type=error_type,
            provider=getattr(provider, "name", ""), model=model or "", prompt=prompt))
    try:
        result = provider.generate(prompt=prompt, **kwargs)
    except TypeError as exc:
        # An un-widened provider signature is a plugin bug, not a caller error.
        logger.warning("video_gen provider '%s' rejected kwargs (signature too narrow): %s", pname, exc)
        return _err(
            f"Provider '{pname}' signature is out of date with the video_generate schema. "
            f"Report this to the plugin author.",
            "provider_contract")
    except Exception as exc:
        logger.warning("video_gen provider '%s' raised: %s", pname, exc)
        return _err(f"Provider '{pname}' error: {exc}", "provider_exception")
    if not isinstance(result, dict):
        return _err("Provider returned a non-dict result", "provider_contract")
    return json.dumps(result)


# Dynamic schema — reflects the active backend's actual capabilities so the model usually gets
# the call right first try. tools.schemas.get_tool_definitions() keys its cache on config.yaml
# mtime, so the schema rebuilds on provider/model change. Optional params below are advertised
# only when the provider's capabilities() sets the flag (order = schema property order).
_CAPABILITY_PARAMS = (
    ("supports_negative_prompt", "negative_prompt", {
        "type": "string",
        "description": "Content to avoid in the output.",
    }),
    ("supports_audio", "audio", {
        "type": "boolean",
        "description": "Enable native audio generation (affects pricing tier).",
    }),
    ("supports_seed", "seed", {
        "type": "integer",
        "description": "Seed for reproducible outputs.",
    }),
    ("supports_upscale", "upscale", {
        "type": "boolean",
        "description": (
            "High-resolution pass via the backend's video upscaler "
            "(~2x, extra cost/latency). Omit for native resolution."
        ),
    }),
)

_GENERIC_DESCRIPTION = (
    "Generate video from text, a still image or reference images (configured model). "
    "Pass `image_url` to animate an image or `reference_image_urls` for "
    "reference-to-video. Video edit/extend workflows are not part of this "
    "unified surface; use a dedicated provider-specific tool when one is "
    "available. The backend and model family are user-configured via "
    "`hermes tools` → Video Generation; the agent does not pick them. "
    "Long-running generations may take 30 seconds to several minutes — "
    "the call blocks until the video is ready. Returns the result in the "
    "`video` field — either an HTTP URL or an absolute file path; reference "
    "it in your response using the current platform's file-delivery convention."
)


def _schema(description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": ["prompt"]}}


def _provider_call(provider: Any, method: str, default: Any) -> Any:
    """``provider.<method>()`` or ``default`` when it raises or returns a falsy value."""
    try:
        return getattr(provider, method)() or default
    except Exception:
        return default


_REFERENCE_DESCRIPTIONS = {
    "image": "Reference images (subjects, characters, style)",
    "video": "Reference video clips (motion, camera, appearance)",
    "audio": "Reference audio clips (voice, music, rhythm)"}


def _reference_properties(caps: dict[str, Any]) -> dict[str, Any]:
    """reference_{image,video,audio}_urls for the kinds the model takes, bounded by its counts. Any reference switches
    the job to reference-to-video, which cannot be combined with image_url / end_image_url / camera_motion."""
    props: dict[str, Any] = {}
    for key, cap, kind in _REFERENCE_ARGS:
        limit = int(caps.get(cap) or 0)
        if limit <= 0:
            continue
        param: dict[str, Any] = {"type": "array", "items": {"type": "string"}, "maxItems": limit, "description": (
            f"{_REFERENCE_DESCRIPTIONS[kind]}: HTTPS URLs or local file paths. Reference-to-video; "
            "not combinable with image_url.")}
        if kind == "image" and int(caps.get("min_reference_images") or 0) > 0:
            param["minItems"] = int(caps["min_reference_images"])
        props[key] = param
    return props


def _build_dynamic_video_schema() -> dict[str, Any]:
    """Description AND params from capabilities() + the model's catalog entry; enums and duration
    bounds tighten to the active model. Unadvertised args are still accepted (replay compat)."""
    static_props = VIDEO_GENERATE_SCHEMA["parameters"]["properties"]
    parts: list[str] = [_GENERIC_DESCRIPTION]
    configured_model = _read_configured_video_model()
    provider = _resolve_active_provider()
    if provider is None:
        parts.append(
            "\nNo video backend is available. Calls will return an error "
            "until the user picks one via `hermes tools` → Video Generation.")
        return _schema("\n".join(parts), {"prompt": static_props["prompt"]})
    caps = _provider_call(provider, "capabilities", {})
    models = _provider_call(provider, "list_models", [])
    active_model = configured_model or provider.default_model()
    model_meta = next((m for m in models if isinstance(m, dict) and m.get("id") == active_model), {})

    # Model caveats surface only what differs from the backend's overall capabilities.
    # FAL's plugin uses the singular ``modality`` key for single-modality entries.
    model_modalities = set(model_meta.get("modalities") or [])
    modality = model_meta.get("modality")
    if modality:
        model_modalities.add(modality)
    if "image" in model_modalities and "text" not in model_modalities:
        parts.append(
            "- this model is image-to-video only — image_url is REQUIRED; "
            "text-only calls will be rejected")
    elif "text" in model_modalities and "image" not in model_modalities:
        parts.append("- this model is text-to-video only — image_url is not supported")
    effective_modalities = model_modalities or set(caps.get("modalities") or [])
    can_i2v = "image" in effective_modalities
    t2v = "text" in effective_modalities
    if can_i2v and not t2v:
        parts.append("- image-to-video only: image_url is REQUIRED")
    elif not can_i2v:
        parts.append("- text-to-video only (no image input)")
    parts.extend(f"- {note}" for note in caps.get("description_notes") or ())
    properties: dict[str, Any] = {"prompt": static_props["prompt"]}
    if can_i2v:
        properties["image_url"] = {
            "type": "string",
            "description": (
                "Still image to animate (image-to-video): a public HTTPS URL "
                "or a local file path. Omit for text-to-video.")}
        if caps.get("supports_end_image"):
            properties["end_image_url"] = {
                "type": "string",
                "description": "Last frame of an image-to-video job (needs image_url): HTTPS URL or local file path."}
    properties.update(_reference_properties(caps))
    if caps.get("camera_motions"):
        properties["camera_motion"] = {
            "type": "string", "enum": list(caps["camera_motions"]), "description": "Camera move preset."}
    min_duration = model_meta.get("min_duration", caps.get("min_duration"))
    max_duration = model_meta.get("max_duration", caps.get("max_duration"))
    duration_param = dict(static_props["duration"])
    if min_duration and max_duration:
        duration_param["minimum"] = int(min_duration)
        duration_param["maximum"] = int(max_duration)
        duration_param["description"] = "Video duration in seconds. Omit for the provider default."
    properties["duration"] = duration_param

    # Tighten enums to the active backend's actual sets when declared.
    for key, caps_key in (("aspect_ratio", "aspect_ratios"), ("resolution", "resolutions")):
        param = dict(static_props[key])
        if caps.get(caps_key):
            param["enum"] = list(caps[caps_key])
        properties[key] = param
    for flag, key, param in _CAPABILITY_PARAMS:
        if caps.get(flag):
            properties[key] = param
    if caps.get("audio_always_on") and not caps.get("supports_audio"):
        parts.append(
            "- audio: native stereo audio is generated with every video "
            "(always on; no toggle) — describe the desired sound in the "
            "prompt")
    return _schema("\n".join(parts), properties)


registry.register(
    name="video_generate",
    toolset="video_gen",
    schema=VIDEO_GENERATE_SCHEMA,
    handler=_handle_video_generate,
    check_fn=check_video_generation_requirements,
    requires_env=[],
    is_async=False,
    emoji="🎬",
    dynamic_schema_overrides=_build_dynamic_video_schema,
    # ``operation``/``video_url`` are refused by the handler (edit/extend unsupported); the
    # rest are advertised only for backends that support them.
    compat_args=("operation", "video_url", "image_url", "reference_image_urls", "reference_video_urls",
                 "reference_audio_urls", "end_image_url", "camera_motion", "negative_prompt", "audio", "seed",
                 "upscale"))
