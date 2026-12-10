"""Validate score provenance before combining datasets or applying calibration."""
import json
from pathlib import Path

import pandas as pd

from parse.uot_types import SCORE_FIELDS, selected_cost


def read_scored_pairs(path, *, routing_score, mass_mode):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = payload["pairs"]
    metadata = payload.get("uot_config") or (pairs[0].get("uot_config") if pairs else None)
    legacy = routing_score == "transport" and mass_mode == "uniform"
    if metadata is None:
        if not legacy:
            raise ValueError(f"{path}: missing UOT configuration; regenerate scores (legacy supports only uniform + transport)")
        identity = {"mass_mode": "uniform", "legacy_unverified": True}
    else:
        if metadata.get("mass_mode") != mass_mode:
            raise ValueError(f"{path}: UOT mass mode differs from requested {mass_mode}")
        identity = {k: v for k, v in metadata.items() if k != "routing_score"}
    rows = []
    for index, pair in enumerate(pairs):
        if "transport_cost" not in pair:
            raise ValueError(f"{path}: missing transport_cost")
        if int(pair["pair_index"]) != index:
            raise ValueError(f"{path}: invalid pair coverage/order")
        pair_meta = pair.get("uot_config")
        if pair_meta is not None and {k: v for k, v in pair_meta.items() if k != "routing_score"} != identity:
            raise ValueError(f"{path}: inconsistent UOT configuration within pairs")
        row = {"pair_index": index,
               "prev_row_index_uot": int(pair.get("prev_row_index", index)),
               "next_row_index_uot": int(pair.get("next_row_index", index + 1)),
               "transport_cost": selected_cost(pair, "transport"),
               "routing_cost": selected_cost(pair, routing_score), "routing_score": routing_score,
               "uot_mass_mode": mass_mode,
               "num_prev_chunks_uot": int(pair.get("num_prev_chunks", sum(len(pair.get(k, [])) for k in ("keep", "modify", "delete")))),
               "num_next_chunks_uot": pair.get("num_next_chunks"),
               **{k: float(pair[k]) for k in ("semantic_cost", "full_cost", "transport_mass") if k in pair}}
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"{path}: no UOT pairs")
    frame.attrs["uot_identity"] = identity
    return frame, pairs


def combine_scored_frames(frames):
    identities = [f.attrs.get("uot_identity") for f in frames]
    if not identities or any(identity != identities[0] for identity in identities):
        raise ValueError("Dataset UOT/encoder configurations differ; do not mix experiments")
    result = pd.concat(frames, ignore_index=True)
    result.attrs["uot_identity"] = identities[0]
    return result


def calibration_binding(frame, routing_score, mass_mode, **extra):
    return {"routing_score": routing_score, "uot_mass_mode": mass_mode,
            "uot_identity": frame.attrs.get("uot_identity"), **extra}


def check_binding(config, expected):
    recorded = config.get("feature_config")
    legacy = expected["routing_score"] == "transport" and expected["uot_mass_mode"] == "uniform"
    if recorded is None and legacy and expected["uot_identity"].get("legacy_unverified"):
        return
    if recorded != expected:
        raise ValueError("Calibration configuration differs from scores/mass/encoder; recalibrate on training data")
