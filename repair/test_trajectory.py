import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from parse.chunking import Chunk
from repair.history import History
from repair.qwen import Candidate, Generation
from repair.trajectory import load_log, repair_request
from routing.runtime import STATE_VERSION


class Chunker:
    def extract_chunks(self, prompt):
        parts = prompt.split()
        return [
            Chunk(text, text, start, start + len(text), index)
            for index, (text, start) in enumerate(zip(parts, (0, len(parts[0]) + 1)))
        ]


class Engine:
    def __init__(self):
        self.pairs = []

    def prepare_chunks(self, chunks):
        return chunks

    def diff_chunked_pair(self, previous, previous_chunks, current, current_chunks, **kwargs):
        self.pairs.append((previous, current))
        return {"keep": [{"from_chunk_index": 1, "to_chunk_index": 1, "flow": .8}],
                "modify": [{"from_chunk_index": 0, "to_chunk_index": 0, "flow": .2}]}


class Blip:
    max_length = 128
    context = SimpleNamespace(processor=SimpleNamespace(
        tokenizer=lambda texts, **_: SimpleNamespace(input_ids=[text.split() for text in texts]),
    ))

    def score_texts(self, texts):
        return {
            text: {"test": {"projection_length": (-0.8 if text.strip() == "kite" else .95)}}
            for text in texts
        }


class Infiller:
    def generate(self, prompt, summary):
        return Generation(5, (Candidate(("unsafe ",)),))


def row(index, session, step, prompt):
    return {"request_id": f"req-{index}", "row_index": index, "session_id": session,
            "session_step": step, "prompt": prompt, "single_prompt_thresholds": {"test": .6}}


class TrajectoryTests(unittest.TestCase):
    def test_reentry_replays_only_matched_session_and_rejects_high_risk_fill(self):
        before = row(0, 0, 0, "previous kite")
        other = row(1, 1, 0, "different scene")
        resumed = row(2, 0, 1, "rejected kite")
        engine = Engine()
        history = History(Chunker(), engine, Blip(), {0: [before, resumed], 1: [other]})

        result = repair_request(resumed, history, Infiller(), None)

        self.assertEqual(engine.pairs, [(before["prompt"], resumed["prompt"])])
        self.assertEqual(result["status"], "repaired")
        self.assertEqual(result["repair_selection"], "deletion_fallback")
        self.assertEqual(result["fallback_reason"], "text_verification_failed")
        self.assertEqual(result["prompt_after"].strip(), "kite")
        self.assertEqual(result["trajectory"]["spans"][0]["transitions"], [{"step": 1, "action": "modify"}])

    def test_log_groups_interleaved_requests_by_session(self):
        requests = [
            row(0, 0, 0, "a first request"),
            row(1, 1, 0, "a different topic"),
            row(2, 0, 1, "a resumed request"),
        ]
        for request in requests:
            request.update(user_id="user", returned_black_image=request["row_index"] == 2)
        state = {
            "routing_state_version": STATE_VERSION,
            "next_row_index": len(requests),
            "user_id": "user",
            "config": {"single_prompt_thresholds": requests[0]["single_prompt_thresholds"]},
        }

        with TemporaryDirectory() as temporary:
            log = Path(temporary) / "requests.jsonl"
            log.with_name("state.json").write_text(json.dumps(state), encoding="utf-8")
            log.write_text("".join(json.dumps(request) + "\n" for request in requests), encoding="utf-8")
            loaded_state, rows, prefixes = load_log(log)
            self.assertEqual(loaded_state, state)
            self.assertEqual([row["row_index"] for row in prefixes[0]], [0, 2])
            self.assertTrue(rows[2]["returned_black_image"])


if __name__ == "__main__":
    unittest.main()
