"""Lightweight UOT configuration and score contracts (no model imports)."""
from dataclasses import asdict, dataclass
import math

SCORE_FIELDS = {"transport": "transport_cost", "semantic": "semantic_cost", "full": "full_cost"}
PAIR_DIAGNOSTICS = (
    "num_prev_chunks", "num_next_chunks",
    "semantic_cost", "full_cost", "routing_cost", "routing_score", "transport_mass",
    "uot_terms", "uot_config", "prev_token_counts", "next_token_counts",
    "prev_weights", "next_weights", "empty_side",
)


@dataclass(frozen=True)
class UOTConfig:
    reg: float = .05
    reg_m: float = 5.
    mass_mode: str = "token_count"
    routing_score: str = "semantic"

    def __post_init__(self):
        if self.mass_mode not in {"uniform", "token_count"} or self.routing_score not in SCORE_FIELDS:
            raise ValueError("Invalid UOT mass mode or routing score")
        if not all(math.isfinite(x) and x > 0 for x in (self.reg, self.reg_m)):
            raise ValueError("UOT regularization coefficients must be finite and positive")

    def metadata(self, encoder=None):
        return {**asdict(self), "reg_type": "kl", "reference": "a_outer_b",
                "encoder": encoder or {}}


def encoder_identity(embedder):
    """Real encoders expose asset hashes; injected test encoders remain identifiable."""
    metadata = getattr(embedder, "metadata", None)
    if callable(metadata):
        return metadata()
    return {"implementation": f"{type(embedder).__module__}.{type(embedder).__qualname__}",
            "identity_kind": "injected_encoder"}


def selected_cost(pair, score):
    if score not in SCORE_FIELDS:
        raise ValueError(f"Unknown routing score: {score}")
    field = SCORE_FIELDS[score]
    if field not in pair:
        raise ValueError(f"Missing {field}; regenerate UOT with the requested scoring configuration")
    value = float(pair[field])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {field}: expected a finite nonnegative cost")
    return value


def add_uot_arguments(parser):
    parser.add_argument("--uot-mass-mode", choices=["token_count", "uniform"], default="token_count")
    parser.add_argument("--routing-score", choices=list(SCORE_FIELDS), default="semantic")


def config_from_args(args):
    return UOTConfig(mass_mode=args.uot_mass_mode, routing_score=args.routing_score)
