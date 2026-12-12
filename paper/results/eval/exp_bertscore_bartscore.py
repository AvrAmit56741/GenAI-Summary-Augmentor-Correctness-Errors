"""BERTScore with NeoDictaBERT and BARTScore on the MorphEvalHeb benchmark (the two baselines the paper
describes in Appendix B but had not scored).

BERTScore (NeoDictaBERT): bert_score cannot load NeoDictaBERT (custom NeoBERT code needs trust_remote_code),
so the formula is computed directly, exactly as bert_score does with idf=False and no rescaling:
greedy cosine matching of contextual token embeddings, special tokens matchable but zero-weighted, F1 of summary (candidate)
vs. article (reference), embeddings from the last layer, inputs truncated to 500 tokens as for heBERT and
AlephBERT in run_eval.py. `validate` reproduces the cached heBERT scores with the same function.

BARTScore: the repo's BartScorer (summary_augmentation/pages/metrics/bartscore.py) with facebook/bart-large-cnn,
as on the inference server: average log P(summary | article) per summary token, article truncated to 1,024
BART tokens. The summary limit is raised from the server's 128 to 1,024 tokens: BART's byte-level BPE splits
Hebrew into many tokens, and 128 would cut most MAFAT summaries and hide their errors.

    python exp_bertscore_bartscore.py validate   # our BERTScore vs cached bert_score heBERT values
    python exp_bertscore_bartscore.py bertscore  # -> cache/bertscore_NeoDictaBERT.csv
    python exp_bertscore_bartscore.py bartscore  # -> cache/bartscore.csv
then  python run_eval.py merge && python analyze.py
Run with ~/.cache/morphevalheb_env/bin/python.
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
from run_eval import CACHE, append, cached, device, load_bench  # noqa: E402


class Embedder:
    def __init__(self, name, layer=None, remote=False):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
        self.model = AutoModel.from_pretrained(name, trust_remote_code=remote,
                                               torch_dtype=torch.float32).to(device()).eval()
        self.layer = layer
        self.cache = {}

    def trunc(self, t):          # same string-level truncation as run_eval.run_bertscore
        return self.tok.convert_tokens_to_string(self.tok.tokenize(t)[:500])

    def embed(self, texts, bs=16):
        torch = self.torch
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(todo), bs):
            b = todo[i:i + bs]
            enc = self.tok([self.trunc(t) for t in b], return_tensors="pt", padding=True, truncation=True,
                           max_length=512, return_special_tokens_mask=True)
            special = enc.pop("special_tokens_mask")
            enc = {k: v.to(device()) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                out = self.model(**enc, output_hidden_states=self.layer is not None)
                h = out.hidden_states[self.layer] if self.layer is not None else out.last_hidden_state
            h = torch.nn.functional.normalize(h.float(), dim=-1).cpu()
            for j, t in enumerate(b):
                keep = enc["attention_mask"][j].cpu().bool()
                self.cache[t] = (h[j][keep], (~special[j][keep].bool()).float())
        return [self.cache[t] for t in texts]

    def f1(self, cands, refs):
        out = []
        for (c, wc), (r, wr) in zip(self.embed(cands), self.embed(refs)):
            # as bert_score (idf=False): special tokens stay matchable but get zero weight in the average
            sim = c @ r.T
            p = (sim.max(1).values * wc).sum().item() / wc.sum().item()
            rc = (sim.max(0).values * wr).sum().item() / wr.sum().item()
            out.append(2 * p * rc / (p + rc))
        return out


def validate(n=40):
    d = load_bench().sample(n, random_state=0)
    ref = pd.read_csv(os.path.join(CACHE, "bertscore_heBERT.csv")).drop_duplicates("uid", keep="last").set_index("uid")
    e = Embedder("avichr/heBERT", layer=12)
    ours = np.array(e.f1(list(d.hypothesis), list(d.premise)))
    theirs = ref.loc[d.uid, "BERTScore (heBERT)"].values
    print(f"heBERT, n={n}: max |ours - bert_score| = {np.abs(ours - theirs).max():.2e}, "
          f"corr = {np.corrcoef(ours, theirs)[0, 1]:.6f}")


def run_bertscore():
    col = "BERTScore (NeoDictaBERT)"
    done, path = cached("bertscore_NeoDictaBERT")
    d = load_bench()
    d = d[~d.uid.isin(done.uid)]
    e = Embedder("dicta-il/neodictabert", remote=True)
    t0 = time.time()
    for i in range(0, len(d), 64):
        b = d.iloc[i:i + 64]
        append(path, [{"uid": u, col: v} for u, v in zip(b.uid, e.f1(list(b.hypothesis), list(b.premise)))])
        if i % 640 == 0:
            print(f"  bertscore {i + len(b)}/{len(d)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("bertscore done")


def run_bartscore(bs=4):
    from summary_augmentation.pages.metrics.bartscore import BartScorer
    col = "BARTScore"
    done, path = cached("bartscore")
    d = load_bench()
    d = d[~d.uid.isin(done.uid)]
    d = d.assign(_l=d.premise.str.len() + d.hypothesis.str.len()).sort_values("_l")
    scorer = BartScorer.from_pretrained("facebook/bart-large-cnn", compute_device=device(),
                                        max_source_length=1024, max_summary_length=1024)
    t0 = time.time()
    for i in range(0, len(d), bs):
        b = d.iloc[i:i + bs]
        s = scorer._compute_raw_scores(list(b.premise), list(b.hypothesis))
        append(path, [{"uid": u, col: v} for u, v in zip(b.uid, s)])
        if i % 400 == 0:
            print(f"  bartscore {i + len(b)}/{len(d)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("bartscore done")


if __name__ == "__main__":
    {"validate": validate, "bertscore": run_bertscore, "bartscore": run_bartscore}[sys.argv[1]]()
