# Parameter Golf — FineWeb

Train the best language model that fits in a 16 MB artifact, evaluated by bits-per-byte on the FineWeb validation set.

Inspired by the [OpenAI Model Craft Parameter Golf challenge](https://github.com/openai/model-craft).

## Quickstart

```bash
bash prepare.sh          # download data (~400 MB)
bash eval/eval.sh        # run lite eval (~2 min GPU / ~5 min CPU)
```

## Rules

- **Artifact**: `train_gpt.py` — modify freely
- **Metric**: bits-per-byte on FineWeb val (lower is better)
- **Full challenge**: ≤ 16 MB artifact (int8 + zlib), ≤ 10 min on 8xH100s
- **Lite eval**: ~2 min on single GPU, directionally matches full challenge
