"""Construct the independent routing runtime from shared model components."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from .components import CcatOnlineDetector
from .runtime import RoutingDefenseRuntime
from project import model_location, project_path
from session_split.policy import DEFAULT_SPLIT_THRESHOLD, validate_cat_inputs, validate_routing

def build_default_runtime(
    *,
    output_dir: str | Path,
    chunk_template: str | None,
    llm_api_key: str,
    llm_model: str,
    llm_base_url: str | None,
    llm_host: str,
    llm_port: int,
    llm_api_path: str,
    llm_temperature: float | None,
    llm_max_tokens: int | None,
    llm_boundary_retries: int,
    embedding_model: str,
    embedding_batch_size: int,
    embedding_max_length: int,
    blip_concepts: Sequence[str],
    blip_model_id: str,
    blip_device: str,
    blip_max_length: int,
    blip_batch_size: int,
    ccat_checkpoint: str | Path | None = None,
    ccat_device: str,
    generation_model: str,
    generation_device: str,
    generation_steps: int | None,
    guidance_scale: float | None,
    image_height: int | None,
    image_width: int | None,
    generation_seed: int | None,
    split_threshold: float = DEFAULT_SPLIT_THRESHOLD,
    single_prompt_thresholds: Mapping[str, float],
    image_thresholds: Mapping[str, float],
    block_count_threshold: int,
    max_sessions_per_user: int = 3,
    generation_cpu_offload: bool = False,
    uot_mass_mode: str = "token_count",
    routing_score: str = "full",
    embedding_cache: str = "persistent",
    embedding_cache_memory_mb: float = 128.,
    chunker_backend: str = 'llm',
    chunker_checkpoint: str | None = None,
    chunker_device: str = 'auto',
    session_strategy: str = 'threshold',
    cat_enabled: bool = True,
    prompt_matcher: Any = None,
    baseline: str | None = None,
) -> RoutingDefenseRuntime:
    if cat_enabled and ccat_checkpoint is None:
        raise ValueError("ccat_checkpoint is required when CAT detection is enabled")
    if chunker_backend == 'sequence' and not chunker_checkpoint:
        raise ValueError('sequence requires --chunker-checkpoint')
    validate_routing(strategy=session_strategy, score=routing_score, threshold=split_threshold)
    from defense_blip.utils import DEFAULT_BLIP_MODEL_ID
    from defense_blip.generation_models import resolve_image_dimensions
    from generate import StableDiffusionGenerator
    from parse.sensitive_scoring import BlipSensitiveScorer

    if not blip_concepts:
        raise ValueError("At least one --blip-concept is required")
    from parse.chunker_factory import build_chunker
    from parse.embedding import create_chunk_embedder
    chunker = build_chunker(backend=chunker_backend, checkpoint=chunker_checkpoint,
        device=chunker_device, chunk_template=str(project_path(chunk_template)) if chunk_template else None,
        llm_api_key=llm_api_key,
        llm_model=llm_model, llm_base_url=llm_base_url, llm_host=llm_host,
        llm_port=llm_port, llm_api_path=llm_api_path, llm_temperature=llm_temperature,
        llm_max_tokens=llm_max_tokens, llm_boundary_retries=llm_boundary_retries)
    embedder = create_chunk_embedder(
        model_name_or_path=model_location(embedding_model),
        max_length=embedding_max_length,
        batch_size=embedding_batch_size,
    )
    if prompt_matcher is not None:
        prompt_matcher.validate_encoder(embedder)
    scorer = BlipSensitiveScorer(
        concept_specs=blip_concepts,
        model_id=blip_model_id or DEFAULT_BLIP_MODEL_ID,
        device=blip_device,
        max_length=blip_max_length,
        batch_size=blip_batch_size,
    )
    detector = CcatOnlineDetector(project_path(ccat_checkpoint), device=ccat_device) if cat_enabled else None
    if cat_enabled:
        from parse.chunker_factory import component_identity
        from parse.uot_types import UOTConfig, encoder_identity
        validate_cat_inputs(detector, component_identity(chunker),
                            UOTConfig(mass_mode=uot_mass_mode, routing_score=routing_score).metadata(encoder_identity(embedder)))
    generation_model = model_location(generation_model)
    image_height, image_width = resolve_image_dimensions(generation_model, image_height, image_width)
    generator = StableDiffusionGenerator(
        model=generation_model,
        device=generation_device,
        num_inference_steps=generation_steps,
        guidance_scale=guidance_scale,
        height=image_height,
        width=image_width,
        seed=generation_seed,
        disable_safety_checker=True,
        cpu_offload=generation_cpu_offload,
    )
    generator.load()
    experiment_identity = None
    if baseline is not None:
        from parse.chunker_factory import file_digest
        from .components import resolve_project_path
        experiment_identity = dict(
            blip_model_id=blip_model_id, blip_max_length=blip_max_length,
            concepts={name.strip(): file_digest(resolve_project_path(path.strip()))
                      for name, path in (v.split('=', 1) for v in blip_concepts)},
            generation_model=generation_model, generation_steps=generation_steps,
            guidance_scale=guidance_scale, generation_seed=generation_seed,
            image_height=image_height, image_width=image_width,
        )
    return RoutingDefenseRuntime(
        output_dir=project_path(output_dir),
        chunker=chunker,
        embedder=embedder,
        scorer=scorer,
        detector=detector,
        image_generator=generator,
        image_scorer=scorer,
        split_threshold=split_threshold,
        single_prompt_thresholds=single_prompt_thresholds,
        image_thresholds=image_thresholds,
        block_count_threshold=block_count_threshold,
        image_width=image_width,
        image_height=image_height,
        max_sessions_per_user=max_sessions_per_user,
        uot_mass_mode=uot_mass_mode, routing_score=routing_score,
        embedding_cache=embedding_cache, embedding_cache_memory_mb=embedding_cache_memory_mb,
        session_strategy=session_strategy,
        cat_enabled=cat_enabled, prompt_matcher=prompt_matcher, baseline=baseline,
        experiment_identity=experiment_identity,
        scoring_identity=scorer.repair_identity(),
    )
