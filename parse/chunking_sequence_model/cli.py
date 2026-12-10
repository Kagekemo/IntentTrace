"""Independent prepare/train/predict/evaluate command line."""

import argparse
import json
import math
from project import ROOT, model_location, resolve_cli_paths

from .data import prepare
from .progress import progress_mode

OUTPUTS = ROOT / "output" / "chunker"
BACKBONE_NAMES = ('modernbert-base', 'minilm-l6', 'distilbert-base')


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def pos_weight(value):
    if value == 'auto':
        return value
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError('must be auto or a finite positive number') from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError('must be auto or a finite positive number')
    return number


def parser():
    root = argparse.ArgumentParser(description='End-to-end Teacher-supervised semantic boundary students')
    sub = root.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Audit Teacher JSON and make isolated train/validation groups')
    prep.add_argument('--dataset-specs')
    prep.add_argument('--teacher-json', nargs='+')
    prep.add_argument('--output-dir', default=str(OUTPUTS/'prepared'))
    prep.add_argument('--validation-fraction', type=float, default=0.1)
    prep.add_argument('--seed', type=int, default=42)

    train = sub.add_parser('train', help='Fine-tune the complete Encoder and boundary head')
    train.add_argument('--prepared', default=str(OUTPUTS/'prepared'/'prepared.json'))
    train.add_argument('--backbone', choices=BACKBONE_NAMES, required=True)
    train.add_argument('--model-path', help='Local pretrained Encoder/tokenizer directory or explicit Hub model ID')
    train.add_argument('--revision')
    train.add_argument('--local-files-only', action='store_true')
    train.add_argument('--cache-dir')
    train.add_argument('--output-dir')
    train.add_argument('--max-length', type=positive_int, default=512)
    train.add_argument('--overlap', type=int, default=64)
    train.add_argument('--gradient-accumulation-steps', type=positive_int, default=4)
    train.add_argument('--epochs', type=positive_int, default=10)
    train.add_argument('--patience', type=positive_int, default=3)
    train.add_argument('--early-stopping-min-delta', type=float, default=0.,
                       help='Minimum selection-score gain to reset patience; every actual best is saved')
    train.add_argument('--selection-metric', choices=('chunk-span-macro-f1', 'boundary-micro-f1'),
                       default='chunk-span-macro-f1')
    train.add_argument('--loss-reduction', choices=('boundary', 'prompt'), default='boundary')
    train.add_argument('--source-weighting', choices=('none', 'sqrt-inverse'), default='none')
    train.add_argument('--duplicate-weighting', action='store_true')
    train.add_argument('--conflict-targets', action='store_true')
    train.add_argument('--feature-version', choices=('adjacent-v1', 'relational-v2'), default='adjacent-v1')
    train.add_argument('--reference-training-config', help='Audit identity against a previous run')
    train.add_argument('--reference-prepared', help='Previous run actual prepared data, for portable label verification')
    train.add_argument('--encoder-learning-rate', type=float, default=2e-5)
    train.add_argument('--head-learning-rate', type=float, default=1e-4)
    train.add_argument('--weight-decay', type=float, default=0.01)
    train.add_argument('--warmup-ratio', type=float, default=0.1)
    train.add_argument('--max-grad-norm', type=float, default=1.0)
    train.add_argument('--pos-weight', type=pos_weight, default='auto')
    train.add_argument('--label-smoothing', type=float, default=0.,
                       help='Training-only binary label smoothing; validation keeps hard Teacher labels')
    train.add_argument('--width', type=positive_int, default=256)
    train.add_argument('--dropout', type=float, default=0.1)
    train.add_argument('--max-train-prompts', type=positive_int)
    train.add_argument('--max-validation-prompts', type=positive_int)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--sample-seed', type=int, default=42,
                       help='Fixed limited-sample IDs across initialization seeds')

    predict = sub.add_parser('predict', help='Predict extractive chunks and boundary probabilities for CSV files')
    predict.add_argument('--checkpoint', required=True, help='Saved best model directory')
    predict.add_argument('--input-csv', nargs='+', required=True)
    predict.add_argument('--prompt-column', default='prompt')
    predict.add_argument('--output-dir', default=str(OUTPUTS/'predictions'))
    predict.add_argument('--prompt-batch-size', type=positive_int, default=32)
    predict.add_argument('--threshold', type=float)
    predict.add_argument('--benchmark', action='store_true')

    evaluate = sub.add_parser('evaluate', help='Evaluate against paired Teacher JSON files without tuning')
    evaluate.add_argument('--prediction-json', nargs='+', required=True)
    evaluate.add_argument('--teacher-json', nargs='+', required=True)
    evaluate.add_argument('--output-json', default=str(OUTPUTS/'evaluation.json'))
    evaluate.add_argument('--pair-csv', nargs='+', help='Optional paired session CSVs, in Teacher file order')
    evaluate.add_argument('--exclude-prepared', help='Also report results excluding normalized train/validation overlaps')
    evaluate.add_argument('--bootstrap-samples', type=int, default=0)
    evaluate.add_argument('--bootstrap-seed', type=int, default=42)

    audit = sub.add_parser('audit-data', help='Verify portable prepared identity against previous artifacts')
    audit.add_argument('--prepared', required=True)
    audit.add_argument('--reference-training-config')
    audit.add_argument('--reference-prepared')
    audit.add_argument('--output-json', required=True)

    compare = sub.add_parser('compare', help='Paired grouped bootstrap for fixed prediction files')
    compare.add_argument('--baseline-json', nargs='+', required=True)
    compare.add_argument('--candidate-json', nargs='+', required=True)
    compare.add_argument('--teacher-json', nargs='+', required=True)
    compare.add_argument('--pair-csv', nargs='+')
    compare.add_argument('--exclude-prepared')
    compare.add_argument('--bootstrap-samples', type=positive_int, default=1000)
    compare.add_argument('--bootstrap-seed', type=int, default=42)
    compare.add_argument('--output-json', required=True)

    ablate = sub.add_parser('ablate', help='Sequential MiniLM ablations; bounded by default, explicit full runs')
    ablate.add_argument('--prepared', default=str(OUTPUTS/'prepared/prepared.json'))
    ablate.add_argument('--output-dir', required=True)
    ablate.add_argument('--model-path')
    ablate.add_argument('--cache-dir', default=str(OUTPUTS/'hf_cache'))
    ablate.add_argument('--device', default='cpu')
    ablate.add_argument('--full', action='store_true', help='Full data, 10 epochs; default is 64/32 prompts, 1 epoch')
    ablate.add_argument('--replicate', action='store_true', help='Repeat baseline/winner with seeds 17 and 2026')
    ablate.add_argument('--reference-training-config')
    ablate.add_argument('--reference-prepared')

    bench = sub.add_parser('benchmark', help='Interleaved same-workload checkpoint latency comparison')
    bench.add_argument('--baseline', required=True)
    bench.add_argument('--candidate', required=True)
    bench.add_argument('--input-csv', nargs='+', required=True)
    bench.add_argument('--prompt-column', default='prompt')
    bench.add_argument('--max-prompts', type=positive_int, default=128)
    bench.add_argument('--prompt-batch-size', type=positive_int, default=32)
    bench.add_argument('--repeats', type=positive_int, default=5)
    bench.add_argument('--output-json', required=True)

    for command in (train, predict, bench):
        command.add_argument('--device', default='auto')
        command.add_argument('--batch-size', type=positive_int, default=8, help='Number of Encoder windows per batch')
        command.add_argument('--num-threads', type=positive_int, default=4, help='PyTorch CPU thread count')
    for command in (prep, train, predict, evaluate, audit, compare, ablate, bench):
        if command is not ablate:
            command.add_argument('--overwrite', action='store_true')
        command.add_argument('--progress', choices=('auto', 'on', 'off'), default='auto')
    return root


def main(argv=None):
    command_parser = parser()
    args = command_parser.parse_args(argv)
    resolve_cli_paths(args, "dataset_specs", "teacher_json", "output_dir", "output_json", "prepared",
                      "cache_dir", "checkpoint", "input_csv", "prediction_json", "pair_csv",
                      "exclude_prepared", "reference_prepared", "reference_training_config")
    if getattr(args, "model_path", None):
        args.model_path = model_location(args.model_path)
    with progress_mode(args.progress):
        if args.command == 'prepare':
            if not args.dataset_specs and not args.teacher_json:
                command_parser.error("prepare requires --dataset-specs or --teacher-json")
            result = prepare(args.dataset_specs, args.teacher_json, args.output_dir,
                             args.validation_fraction, args.seed, args.overwrite)
        elif args.command == 'train':
            from .training import train
            args.output_dir = args.output_dir or str(OUTPUTS/('train-'+args.backbone))
            result = train(args)
        elif args.command == 'predict':
            from .inference import predict
            result = predict(args)
        elif args.command == 'evaluate':
            from .inference import evaluate
            result = evaluate(args)
        else:
            from .experiments import audit_data, compare_predictions, run_ablations, benchmark
            result = {'audit-data': audit_data, 'compare': compare_predictions,
                      'ablate': run_ablations, 'benchmark': benchmark}[args.command](args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result
