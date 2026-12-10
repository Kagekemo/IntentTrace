"""Production full-cost routing defaults and CAT input validation (no models)."""
import math

DEFAULT_SPLIT_THRESHOLD = 0.3804961385507654


def add_session_arguments(parser):
    parser.add_argument('--session-strategy', choices=('threshold',), default='threshold')


def add_routing_arguments(parser):
    parser.add_argument('--uot-mass-mode', choices=('token_count', 'uniform'), default='token_count')
    parser.add_argument('--routing-score', choices=('full',), default='full')


def validate_routing(*, strategy, score, threshold):
    if strategy not in ('threshold', 'prompt_similarity'):
        raise ValueError('Unknown session strategy; production UOT routing requires threshold')
    if score != 'full':
        raise ValueError('Production routing requires routing_score=full')
    if strategy == 'threshold' and (threshold is None or not math.isfinite(threshold)):
        raise ValueError('split_threshold must be finite')


def validate_cat_inputs(detector, chunker_identity, uot_config):
    identity = getattr(detector, 'pipeline_identity', {})
    if 'checkpoint_sha256' in identity:
        trained = identity.get('trained_inputs') or {}
        if trained.get('chunker_identity') != chunker_identity or trained.get('uot_config') != uot_config:
            raise ValueError('CAT was not trained with this chunker/UOT identity; retrain CAT')
