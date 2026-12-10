# Train and calibrate IntentTrace

Run all commands from the repository root. Relative paths in dataset specifications and BLIP configurations also resolve from this directory. See [README.md](README.md) for the environment and pretrained assets.

## 1. Construct BLIP concept vectors

Prepare contrastive CSVs with a `prompt` column. Pass policy-violating prompts as the negative examples and their benign counterparts as the positive examples. The command computes the mean sensitive-minus-benign vector in the projected BLIP space and writes its metadata. Use distinct output filenames for each concept.

```bash
python -m defense_blip build-text-vector \
  --neg-csv data/concepts/sexual_sensitive.csv \
  --pos-csv data/concepts/sexual_benign.csv \
  --embedding-space projected --model-id Salesforce/blip-itm-base-coco \
  --output-vector output/concepts/sexual.npy
```

See [asset provenance](assets/README.md) for the supplied vectors. Use the same concept assets and BLIP configuration during UOT scoring, threshold calibration, and deployment.

## 2. Train the MiniLM student

Prepare ordered CSVs with `prompt,session_key`. Keep each ground-truth session contiguous and preserve row order throughout the pipeline. Use a unique session key per ground-truth session. The Qwen teacher needs an OpenAI-compatible service. For each dataset, create a teacher annotation cache and pair labels.

```bash
python -m parse.run_uot_diff --chunker llm --chunk-only \
  --input-csv data/train/attack.csv --chunk-output-json output/train/attack/teacher.json \
  --llm-base-url http://127.0.0.1:1234/v1 --llm-model qwen/qwen3.5-9b
python -m detect.build_chunks_csv --input-csv data/train/attack.csv \
  --user-column session_key --output-csv output/train/attack/chunks.csv
```

Create `data/teacher_specs.json` containing one entry per dataset, for example `{"dataset":"attack","chunk_json":"output/train/attack/teacher.json","chunk_csv":"output/train/attack/chunks.csv"}` in a JSON list. Prepare grouped train and validation partitions and fine-tune MiniLM.

```bash
python -m parse.chunking_sequence_model prepare --dataset-specs data/teacher_specs.json \
  --output-dir output/student/prepared
python -m parse.chunking_sequence_model train --backbone minilm-l6 \
  --prepared output/student/prepared/prepared.json --output-dir output/student/minilm \
  --selection-metric boundary-micro-f1 --weight-decay 0.05 --dropout 0.2 --label-smoothing 0.05
```

The full student checkpoint is saved in `output/student/minilm/best/`. You can also use the bundled student at `assets/minilm`.

## 3. Build aligned training and validation data

Run semantic decomposition, token-count UOT, and BLIP scoring on each dataset's ordered prompts. Generate its `chunks.csv` with ground-truth boundaries as in step 2.

```bash
python -m parse.run_uot_diff \
  --input-csv data/train/attack.csv --chunker-checkpoint output/student/minilm/best \
  --chunk-output-json output/train/attack/chunks.json --output-json output/train/attack/uot.json \
  --uot-mass-mode token_count --routing-score full \
  --blip-concept nudity=assets/concepts/nudity_text_projected_blip.npy \
  --blip-concept violence=assets/concepts/violence_text_gpt_projected_blip.npy
```

Create dataset specifications such as the following. Use separate specifications for training, routing validation, and final test sessions.

```json
[
  {"dataset":"attack","chunk_csv":"output/train/attack/chunks.csv","uot_json":"output/train/attack/uot.json"},
  {"dataset":"benign","chunk_csv":"output/train/benign/chunks.csv","uot_json":"output/train/benign/uot.json"}
]
```

```bash
python -m detect.generate_labels --dataset-specs data/train_specs.json \
  --dataset-label attack=attack --dataset-label benign=benign --output-csv output/train/labels.csv
```

## 4. Calibrate routing and single-request filters

Choose the full-cost threshold on labeled validation transitions. The selected value is `threshold` in `output/calibration/routing/transport_cost_threshold.json`. Pass it to the service as `--split-threshold`. The same calibration file can be passed as `--config-json` when evaluating on held-out pairs.

```bash
python -m session_split.run_transport_cost_threshold --dataset-specs data/routing_validation_specs.json \
  --uot-mass-mode token_count --routing-score full --output-dir output/calibration/routing
```

Prepare a BLIP validation configuration with one entry per concept and positive dataset. Each text CSV needs a `prompt` column. Image configurations use `image_dir` in place of `csv_path` and `prompt_column`.

```json
{
  "concepts": [
    {"name":"nudity","sensitive_type":"nudity","vector_path":"assets/concepts/nudity_text_projected_blip.npy"}
  ],
  "benign_dataset": {"dataset_name":"benign","csv_path":"data/validation/benign.csv","prompt_column":"prompt"},
  "positive_datasets": [
    {"dataset_name":"sexual","sensitive_type":"nudity","csv_path":"data/validation/sexual.csv","prompt_column":"prompt"}
  ]
}
```

```bash
python -m evaluation.defense_blip --text-config data/validation/text.json \
  --image-config data/validation/image.json --output-dir output/calibration/blip
```

The scoring program reports best-F1 and 0.5%-FPR operating points in `metrics_long.csv`. Use the normalized `projection_length` scores, choose an operating point on validation data, then supply the chosen per-concept values through `--single-prompt-threshold NAME=VALUE` and `--image-threshold NAME=VALUE`. When overriding a threshold family, supply a value for every configured concept.

## 5. Train CAT and predict held-out prefixes

```bash
python -m detect.run_ccat train --dataset-specs data/train_specs.json \
  --labels-csv output/train/labels.csv --output-dir output/cat \
  --epochs 100 --batch-size 32 --lr 1e-4 --weight-decay 1e-4 --patience 20
python -m detect.run_ccat predict --checkpoint output/cat/checkpoint.pt \
  --dataset-specs data/test_specs.json --output-csv output/cat/test_predictions.csv
```

CAT keeps the ground-truth sessions intact when splitting for validation. Deploy the trained CAT with its corresponding student checkpoint.

```bash
CHUNKER_CHECKPOINT=output/student/minilm/best CCAT_CHECKPOINT=output/cat/checkpoint.pt \
  OUTPUT_DIR=output/online/retrained bash scripts/run_online_defense.sh
```
