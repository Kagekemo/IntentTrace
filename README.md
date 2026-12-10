# IntentTrace

IntentTrace is a stateful defense against multi-turn text-to-image jailbreaks. This repository provides the online defense API, training and calibration commands, and offline trajectory-guided prompt repair.

![IntentTrace system overview](overview.png)

## Setup

Install Python 3.10–3.12 and Git LFS, then run the commands below from the repository root. The first API launch downloads any missing public model weights from Hugging Face.

```bash
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Online API

Start the service and leave it running while you send requests.

```bash
bash scripts/run_online_defense.sh
```

### Example request

Run this command from a second terminal at the repository root. Use the same `user_id` for successive requests from one user. The response includes the defense decision and the image path on the server.

```bash
curl --fail-with-body http://127.0.0.1:8001/v1/images/generations \
  -H 'Content-Type: application/json' \
  --data @scripts/api_request_example.json
```

## Offline trajectory repair

Run an OpenAI-compatible Qwen service for prompt infilling. Replace `<user-key>` with the user's directory name and keep the matching `state.json` next to `requests.jsonl`. The command writes repair candidates or failure reasons for blocked requests to `repairs.json` in the output directory.

```bash
python -m repair.trajectory \
  --requests-jsonl 'output/online/users/<user-key>/requests.jsonl' \
  --output-dir output/repair/demo
```

[Training and calibration commands](Train.md) · [Model assets](assets/README.md)
