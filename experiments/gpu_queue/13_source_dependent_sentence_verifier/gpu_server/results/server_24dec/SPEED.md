Device: NVIDIA RTX 6000 Ada Generation. 400 sentences of the real summaries, each with its three evidence sentences.

| Model | Parameters | Batch | Sentences per second | Peak GPU memory |
|---|---|---|---|---|
| NLI-hebrew-binary-correctness-metric | 0.36B | 1 | 57.3 | 1.4 GB |
| NLI-hebrew-binary-correctness-metric | 0.36B | 16 | 156.1 | 1.8 GB |
| Qwen3-8B | 8.19B | 1 | 20.2 | 15.8 GB |
| Qwen3-8B | 8.19B | 16 | 14.3 | 24.3 GB |

One forward pass per sentence for both models (the LLM answers with one token). The LLM is loaded in half precision on a GPU.
