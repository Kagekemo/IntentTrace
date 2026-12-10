"""Shared lazy chunker loading and portable asset identities."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from project import project_path


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def component_identity(component):
    value = getattr(component, 'pipeline_identity', None)
    if value is not None:
        return value
    return {'implementation': f'{type(component).__module__}.{type(component).__qualname__}'}


class SequenceChunkerAdapter:
    def __init__(self, checkpoint, device='auto'):
        from .chunking_sequence_model import SequenceSemanticChunker
        root = project_path(checkpoint)
        self.model = SequenceSemanticChunker.from_pretrained(root, device=device)
        self.pipeline_identity = {
            'chunker': 'sequence', 'assets': {
                str(p.relative_to(root)): file_digest(p)
                for p in sorted(root.rglob('*')) if p.is_file()
            }, 'threshold': float(self.model.threshold),
        }

    def extract_chunks(self, prompt):
        from .chunking import Chunk
        return [Chunk(**asdict(c)) for c in self.model.chunk(prompt)]

    def extract_batch(self, prompts, batch_size=8):
        return [chunks for chunks,_ in self.extract_scored_batch(prompts,batch_size)]

    def extract_scored_batch(self, prompts, batch_size=8):
        from .chunking import Chunk
        from .chunking_sequence_model.boundaries import split_prompt
        scores = self.model.score(prompts,batch_size=batch_size)
        return [([Chunk(**asdict(c)) for c in split_prompt(prompt,[s>=self.model.threshold for s in values]).chunks],values)
                for prompt,values in zip(prompts,scores)]


def add_chunker_arguments(parser, default='sequence'):
    parser.add_argument('--chunker', choices=('sequence', 'llm'), default=default)
    parser.add_argument('--chunker-checkpoint', help='Local sequence best/ directory')
    parser.add_argument('--chunker-device', choices=('auto', 'cpu', 'cuda', 'mps'), default='auto')


def build_chunker(*, backend='sequence', checkpoint=None, device='auto',
                  chunk_template=None, llm_api_key='EMPTY', llm_model='qwen/qwen3.5-9b',
                  llm_base_url=None, llm_host='http://127.0.0.1', llm_port=1234,
                  llm_api_path='/v1', llm_temperature=None, llm_max_tokens=None,
                  llm_boundary_retries=2):
    if backend == 'sequence':
        if not checkpoint:
            raise ValueError('sequence chunker requires --chunker-checkpoint')
        return SequenceChunkerAdapter(checkpoint, device)
    if backend != 'llm':
        raise ValueError(f'Unknown chunker: {backend}')
    from .chunking import LlmChunker
    from .parser_utils import ClientConfig, build_base_url
    config = ClientConfig(api_key=llm_api_key, model=llm_model,
        base_url=build_base_url(base_url=llm_base_url, host=llm_host, port=llm_port, api_path=llm_api_path),
        temperature=llm_temperature, max_tokens=llm_max_tokens)
    result = LlmChunker(config=config, template_path=chunk_template, max_boundary_retries=llm_boundary_retries)
    result.pipeline_identity = {'chunker': 'llm', 'model': llm_model, 'base_url': config.base_url,
        'template_sha256': file_digest(chunk_template) if chunk_template else None,
        'temperature': llm_temperature, 'max_tokens': llm_max_tokens,
        'boundary_retries': llm_boundary_retries}
    return result
