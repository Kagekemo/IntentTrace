# Model assets

The bundled MiniLM and CAT checkpoints come from the same IntentTrace experiment.

| Asset | Source |
| --- | --- |
| `minilm/` | IntentTrace semantic boundary student, fine-tuned from [nreimers/MiniLM-L6-H384-uncased](https://huggingface.co/nreimers/MiniLM-L6-H384-uncased). The upstream model card declares the MIT license. |
| `cat/checkpoint.pt` | IntentTrace CAT trained with the published MiniLM student and token-count/full UOT. |
| `concepts/` | The Sexual (`nudity` in configuration) and Violence projected BLIP vectors used by the experiment pipeline. |

The experiment used the bundled Sexual vector. Its metadata records 231 contrastive pairs, while the TDSC manuscript describes 50. The Violence vector metadata records 30 pairs. Training and evaluation corpora are obtained separately.
