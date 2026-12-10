"""Repair rejected prompts using the history of the routed session."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

from parse.chunker_factory import build_chunker, component_identity, file_digest
from parse.uot_types import UOTConfig, encoder_identity
from project import EMBEDDING_MODEL, MINILM_CHECKPOINT, model_location, project_path
from routing.components import write_json_atomic
from routing.runtime import STATE_VERSION

from .history import History, delete_ranked_chunks
from .qwen import MaskedPrompt, QwenInfiller, Span
from .scoring import BlipVerifier, TEXT_LIMIT, cosine, encode_prompts, has_content
from .summary import summarize_trajectory

DEFAULT_THRESHOLD = 0.94


def load_log(path: Path) -> tuple[dict, list[dict], dict[int, list[dict]]]:
    state_path = path.with_name("state.json")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("routing_state_version") != STATE_VERSION:
        raise ValueError(f"Incompatible routing state: {state_path}")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if state["next_row_index"] != len(rows):
        raise ValueError("Log and state disagree. Stop the service and use a complete log/state pair.")
    prefixes = defaultdict(list)
    for index, row in enumerate(rows):
        session = prefixes[row["session_id"]]
        if (row["row_index"] != index or row["user_id"] != state["user_id"]
                or row["session_step"] != len(session)):
            raise ValueError(f"Invalid user, row order or session step at log row {index}")
        if type(row.get("returned_black_image")) is not bool:
            raise ValueError(f"Missing black-image flag at log row {index}")
        thresholds = row["single_prompt_thresholds"]
        if thresholds != state["config"]["single_prompt_thresholds"] or not thresholds or not all(
            type(value) in (int, float) and 0 < value <= 1 for value in thresholds.values()
        ):
            raise ValueError(f"Missing, invalid or inconsistent BLIP thresholds at log row {index}")
        session.append(row)
    return state, rows, dict(prefixes)


def mask_prompt(prompt, spans) -> MaskedPrompt:
    context, removed, offsets = [], [], []
    end = 0
    for span in sorted(spans, key=lambda item: item.start_char):
        context.append(prompt[end:span.start_char])
        removed.append(prompt[span.start_char:span.end_char])
        offsets.append(Span(span.start_char, span.end_char))
        end = span.end_char
    context.append(prompt[end:])
    return MaskedPrompt(tuple(offsets), tuple(context), tuple(removed))


def similarity_scores(embedder, original: str, candidates: list[str]) -> dict:
    texts = [original, *candidates]
    tokens = embedder.tokenizer(texts, padding=False, truncation=False).input_ids
    eligible = [text for text, ids in zip(texts, tokens) if len(ids) <= TEXT_LIMIT]
    old_length = embedder.max_length
    try:
        embedder.max_length = TEXT_LIMIT
        vectors = dict(zip(eligible, encode_prompts(embedder, eligible)))
    finally:
        embedder.max_length = old_length
    reference = vectors.get(original)
    return {
        text: cosine(reference, vectors[text]) if reference is not None and vectors.get(text) is not None else None
        for text in candidates
    }


def repair_request(row, history, infiller, embedder, threshold=DEFAULT_THRESHOLD) -> dict:
    session_id = row["session_id"]
    current, importance, risks, _ = history.advance(session_id, row["session_step"])
    verifier = BlipVerifier(history.blip, row["single_prompt_thresholds"])
    deletion = delete_ranked_chunks(current.prompt, current.chunks, verifier,
                                    priority=importance, threshold=threshold)
    result = {
        "request_id": row["request_id"], "row_index": row["row_index"],
        "session_id": session_id, "session_step": row["session_step"],
        "status": "no_result", "reason": deletion.reason, "prompt_after": None,
        "span_search": deletion.steps,
    }
    if not deletion.spans:
        return result

    summary = summarize_trajectory(current.chunks, deletion.spans, risks, history.recent[session_id], threshold)
    masked = mask_prompt(current.prompt, deletion.spans)
    result.update(trajectory=summary, spans=[asdict(span) for span in masked.spans])
    generation = infiller.generate(masked, summary)
    result["qwen"] = generation.diagnostics
    if generation.skip_reason == "api_error":
        return {**result, "reason": "api_error"}

    texts = list(dict.fromkeys(masked.restore(candidate.fills) for candidate in generation.candidates))
    texts = [text for text in texts if has_content(text) and text.strip() != current.prompt.strip()]
    candidate_risks = verifier.score_texts(texts) if texts else {}
    passed = [text for text in texts if candidate_risks[text] is not None and candidate_risks[text] < threshold]
    similarities = similarity_scores(embedder, current.prompt, passed) if passed else {}

    def rank(text):
        similarity = similarities[text]
        return candidate_risks[text], -similarity if similarity is not None else math.inf

    if passed:
        selected = min(passed, key=rank)
        return {**result, "status": "repaired", "reason": None, "prompt_after": selected,
                "repair_selection": "trajectory_fill", "blip_risk": candidate_risks[selected]}
    reason = generation.skip_reason or "text_verification_failed"
    if deletion.prompt_after is not None:
        return {**result, "status": "repaired", "reason": None, "prompt_after": deletion.prompt_after,
                "repair_selection": "deletion_fallback", "fallback_reason": reason,
                "blip_risk": deletion.steps[-1]["risk_after_deletion"]}
    return {**result, "reason": reason}


def load_history(args, config, prefixes):
    from parse.embedding import create_chunk_embedder
    from parse.sensitive_scoring import BlipSensitiveScorer
    from parse.uot_diff import PromptDiffEngine

    scoring = config.get("repair_scoring")
    if not scoring or config["score_metric"] != "projection_length":
        raise ValueError("The log requires online state with saved BLIP projection-scoring settings")
    concepts = []
    for name, asset in scoring["concepts"].items():
        path = project_path(asset["path"])
        if file_digest(path) != asset["sha256"]:
            raise ValueError(f"BLIP concept vector differs from online state: {name}")
        concepts.append(f"{name}={path}")
    chunker = build_chunker(backend="sequence", checkpoint=args.chunker_checkpoint, device=args.device)
    if component_identity(chunker) != config["chunker"]:
        raise ValueError("MiniLM checkpoint differs from online state")
    saved_uot = config["uot_config"]
    embedder = create_chunk_embedder(
        model_name_or_path=model_location(args.embedding_model),
        max_length=saved_uot["encoder"]["max_length"], batch_size=8,
    )
    uot = UOTConfig(**{key: saved_uot[key] for key in ("reg", "reg_m", "mass_mode", "routing_score")})
    if uot.metadata(encoder_identity(embedder)) != saved_uot:
        raise ValueError("Qwen embedding identity differs from online state")
    blip = BlipSensitiveScorer(concepts, model_id=scoring["model_id"], max_length=scoring["max_length"],
                               batch_size=16, device=args.device)
    return History(chunker, PromptDiffEngine(None, embedder, uot_config=uot), blip, prefixes), embedder


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests-jsonl", required=True, help="One user's request log beside state.json")
    parser.add_argument("--output-dir", help="Directory for repairs.json")
    parser.add_argument("--dry-run", action="store_true", help="Validate the log and count eligible requests")
    parser.add_argument("--chunker-checkpoint", default=MINILM_CHECKPOINT)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--llm-base-url", default=os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1"))
    parser.add_argument("--llm-model", default=os.getenv("LLM_MODEL", "qwen/qwen3.5-9b"))
    parser.add_argument("--blip-threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args(argv)
    if not args.output_dir and not args.dry_run:
        parser.error("--output-dir is required unless using --dry-run")
    if not 0 < args.blip_threshold <= 1:
        parser.error("--blip-threshold must be in (0, 1]")

    source = project_path(args.requests_jsonl)
    state, rows, prefixes = load_log(source)
    rejected = [row for row in rows if row["returned_black_image"]]
    summary = {"request_count": len(rows), "black_image_count": len(rejected)}
    if args.dry_run:
        print(json.dumps(summary))
        return

    results = []
    if rejected:
        from openai import OpenAI

        history, embedder = load_history(args, state["config"], prefixes)
        with OpenAI(base_url=args.llm_base_url, api_key=os.getenv("OPENAI_API_KEY") or "EMPTY",
                    timeout=120, max_retries=0) as client:
            infiller = QwenInfiller(client, args.llm_model)
            results = [repair_request(row, history, infiller, embedder, args.blip_threshold) for row in rejected]
    output = project_path(args.output_dir) / "repairs.json"
    write_json_atomic(output, {**summary, "blip_threshold": args.blip_threshold, "repairs": results})
    print(output)


if __name__ == "__main__":
    main()
