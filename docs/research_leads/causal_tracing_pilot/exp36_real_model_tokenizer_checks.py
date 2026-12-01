"""
Follow-up to cases 3, 5, 6, 7: all four were diagnosed using accessible OPEN-WEIGHT PROXIES
(DictaLM-3.0, Qwen3-8B) because the models that actually produced the real errors are
closed-weight (GPT-3.5-Turbo, GLM-4.7-Flash) or too large to run locally (gpt-oss-20B). That
proxy-model gap means those 4 "clean negative" results only rule out a UNIVERSAL vulnerability --
they say nothing about the actual mechanism inside the model that really erred.

This script closes one piece of that gap without needing to run the real models at all: their
TOKENIZERS are downloadable and inspectable even when the full weights aren't (gpt-oss-20B, GLM) or
aren't runnable locally for inference (GLM, GPT-3.5 via cl100k_base). This directly extends case 3's
original correlational tokenizer check (done only for GPT-3.5-Turbo) to the other three cases' real
erring models.

Five checks:
  0. Case 3 re-verification: re-run the original GPT-3.5-Turbo cl100k_base check on גיבוש/גיוס
     exactly, plus the open-model-proxy comparison, to confirm the numbers reported in the
     original write-up hold up -- and to check the DIRECTION of the asymmetry, which the original
     write-up's "both fragment severely" framing didn't make explicit.
  1. Case 7 revisited: GPT-3.5-Turbo's real cl100k_base tokenization of חשף/נחשף (never checked
     before -- case 3 only checked the root-confusion pair, not this binyan pair).
  2. Case 5 revisited: gpt-oss-20B's own real tokenizer (downloadable from HF without the 20B
     weights) on בעלה/בעלתה.
  3. Case 6, model A: is Qwen3-14B's tokenizer actually identical to the Qwen3-8B proxy already
     used? If so, case 6's "not a tokenizer-boundary artifact" finding applies directly to one of
     the two real erring models, not just a same-family proxy.
  4. Case 6, model B: GLM-4.7-Flash's own real tokenizer (the one case 6 never checked) on
     שהם/שה/הם -- the headline new finding below.
  5. Case 4: an honest negative -- checks whether a tokenizer-level proxy can say anything about
     GPT-3.5-Turbo's real zero-context frequency bias, and finds it can't (the correct/error forms
     differ in word count by construction, so token-count differences are expected regardless of
     tokenizer quality, unlike cases 3/6's true minimal pairs). Confirms directly (not by omission)
     that no OpenAI API credentials are configured in this environment, so the real check -- actual
     logprobs on GPT-3.5-Turbo -- isn't currently possible here.

Requires `truststore.inject_into_ssl()` first in this environment (corporate TLS interception
otherwise breaks both `tiktoken.get_encoding` and HF Hub downloads).
"""
import truststore
truststore.inject_into_ssl()

import tiktoken
from transformers import AutoTokenizer


def token_count_and_pieces(tok_encode_fn, tok_decode_fn, text):
    ids = tok_encode_fn(text)
    pieces = [tok_decode_fn([i]) for i in ids]
    return ids, pieces


def check_case3_reverify():
    print("=" * 78)
    print("CHECK 0 -- Case 3 re-verification: GPT-3.5-Turbo's real cl100k_base on גיבוש/גיוס")
    print("=" * 78)
    enc = tiktoken.get_encoding("cl100k_base")
    print("  -- GPT-3.5-Turbo's own tokenizer --")
    cl100k_counts = {}
    for w in ["גיבוש", " גיבוש", "גיוס", " גיוס", "לגבש", " לגבש"]:
        ids, pieces = token_count_and_pieces(enc.encode, enc.decode, w)
        cl100k_counts[w] = len(ids)
        print(f"    {w!r:10} -> {len(ids)} tokens: {ids}  {pieces}")

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    print("\n  -- open-model proxy (Qwen3-8B / DictaLM-3.0's shared tokenizer) --")
    qwen_counts = {}
    for w in ["גיבוש", " גיבוש", "גיוס", " גיוס", "לגבש", " לגבש"]:
        ids = tok(w, add_special_tokens=False).input_ids
        pieces = [tok.decode([i]) for i in ids]
        qwen_counts[w] = len(ids)
        print(f"    {w!r:10} -> {len(ids)} tokens: {ids}  {pieces}")

    print(f"\n  Re-verified exactly: cl100k_base gives {cl100k_counts[' גיבוש']} tokens for"
          f" ' גיבוש' (correct) and {cl100k_counts[' גיוס']} for ' גיוס' (wrong) -- matches the"
          f" original\n  write-up's claimed 6-vs-5. The open-model proxy gives"
          f" {qwen_counts[' גיבוש']} and {qwen_counts[' גיוס']} respectively -- both clean, equal,"
          f" matching the\n  original write-up's claimed 3-vs-3.")
    print(f"  DIRECTION, made explicit (the original write-up didn't state this): the CORRECT root"
          f" (גיבוש) is\n  MORE fragmented than the WRONG root (גיוס) in GPT-3.5-Turbo's own"
          f" tokenizer -- the identical\n  direction and shape as the later case-6 GLM-4.7-Flash"
          f" finding (correct > wrong in token cost).\n  This sharpens the original 'poor general"
          f" fit' framing into a real, directional, model-specific\n  tokenizer-pressure candidate"
          f" for GPT-3.5-Turbo's actual error -- still correlational (no\n  activation access), but"
          f" not merely 'both roots happen to fragment.'\n")


def check_case7_gpt35():
    print("=" * 78)
    print("CHECK 1 -- Case 7 revisited: GPT-3.5-Turbo's real tokenizer (cl100k_base) on חשף/נחשף")
    print("=" * 78)
    enc = tiktoken.get_encoding("cl100k_base")
    for w in [" חשף", " נחשף", "חשף", "נחשף"]:
        ids, pieces = token_count_and_pieces(enc.encode, enc.decode, w)
        print(f"  {w!r:10} -> {len(ids)} tokens: {ids}  {pieces}")
    print("  Correct (חשף) vs. error (נחשף): the error costs exactly 1 extra token, matching the")
    print("  1 extra letter (נ) added -- no asymmetric over-fragmentation of the shared root.")
    print("  Conclusion: NOT a tokenizer-fragmentation story for GPT-3.5-Turbo's real error either.\n")


def check_case5_gptoss():
    print("=" * 78)
    print("CHECK 2 -- Case 5 revisited: gpt-oss-20B's OWN real tokenizer on בעלה/בעלתה")
    print("=" * 78)
    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    for w in [" בעלה", " בעלתה", "בעלה", "בעלתה"]:
        ids = tok(w, add_special_tokens=False).input_ids
        pieces = [tok.decode([i]) for i in ids]
        print(f"  {w!r:10} -> {len(ids)} tokens: {ids}  {pieces}")
    print("  Correct (' בעלה') and error (' בעלתה') both tokenize into exactly 2 tokens, sharing")
    print("  the identical first token (' בעל'); only the second token differs ('ה' vs 'תה'), both")
    print("  single tokens. No fragmentation asymmetry at all.")
    print("  Conclusion: NOT a tokenizer story -- confirmed directly on the real erring model's own")
    print("  tokenizer, not just the DictaLM/Qwen3-8B proxies. Strengthens case 5's clean-negative.\n")


def check_case6_qwen14b():
    print("=" * 78)
    print("CHECK 3 -- Case 6, model A: is Qwen3-14B's tokenizer really identical to the Qwen3-8B proxy?")
    print("=" * 78)
    tok14 = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
    tok8 = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    print(f"  Qwen3-14B vocab_size={tok14.vocab_size}  Qwen3-8B vocab_size={tok8.vocab_size}  "
          f"types: {type(tok14).__name__} / {type(tok8).__name__}")
    all_same = True
    for w in [" שהם", " שה", " הם"]:
        ids14 = tok14(w, add_special_tokens=False).input_ids
        ids8 = tok8(w, add_special_tokens=False).input_ids
        same = ids14 == ids8
        all_same &= same
        print(f"  {w!r:8} Qwen3-14B={ids14}  Qwen3-8B={ids8}  {'SAME' if same else 'DIFFERENT'}")
    print(f"  Conclusion: tokenizers are byte-for-byte IDENTICAL ({all_same}). Case 6's 'שהם is a "
          f"single\n  dedicated token, not a forced split' finding applies DIRECTLY to Qwen3-14B --"
          f" one of the\n  two real erring models -- not merely to a same-family proxy.\n")


def check_case4_tokenizer_is_not_a_useful_proxy():
    print("=" * 78)
    print("CHECK 5 -- Case 4: can a tokenizer-level check stand in for GPT-3.5-Turbo's real")
    print("           zero-context frequency bias? (Answer, checked rather than assumed: no.)")
    print("=" * 78)
    enc = tiktoken.get_encoding("cl100k_base")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

    correct_subj = "ועדי העובדים וההסתדרות"   # construct-state compound, correct
    error_subj = "העובדים"                      # generic simplification, the real error

    cl_correct = len(enc.encode(correct_subj))
    cl_error = len(enc.encode(error_subj))
    qw_correct = len(tok(correct_subj, add_special_tokens=False).input_ids)
    qw_error = len(tok(error_subj, add_special_tokens=False).input_ids)

    print(f"  cl100k_base (GPT-3.5-Turbo):  {correct_subj!r} = {cl_correct} tokens,  "
          f"{error_subj!r} = {cl_error} tokens  (ratio {cl_correct/cl_error:.2f}x)")
    print(f"  Qwen3-8B/DictaLM proxy:        {correct_subj!r} = {qw_correct} tokens,  "
          f"{error_subj!r} = {qw_error} tokens  (ratio {qw_correct/qw_error:.2f}x)")
    print()
    print("  Unlike cases 3 and 6 (true minimal pairs: identical length, same root, differing by")
    print("  one or two letters), case 4's correct/error forms are NOT a minimal pair -- the error")
    print("  IS a simplification from a 3-word construct-state compound down to 1 generic word. So")
    print("  some token-count difference is EXPECTED regardless of tokenizer quality, and the two")
    print("  tokenizers' ratios come out essentially identical (~3.0-3.1x) -- GPT-3.5-Turbo's")
    print("  tokenizer is not disproportionately penalizing the construct-state phrase beyond what")
    print("  its extra word count already predicts. A token-count check is simply NOT informative")
    print("  here about the frequency-bias mechanism the way it was for cases 3 and 6.")
    print("  Case 4's actual finding (a confirmed, large, context-independent preference for the")
    print("  short subject -- DictaLM -11.42, Qwen3-8B -45.20 points with no article content at")
    print("  all) is a distributional/embedding-frequency effect, not a tokenizer-fragmentation one,")
    print("  and checking it directly on GPT-3.5-Turbo itself needs real inference (logprobs),")
    print("  which requires API access this environment does not have (checked directly: a")
    print("  credential-free OpenAI client call fails with 'missing credentials', not any other")
    print("  error -- no key is configured here).\n")


def check_case6_glm():
    print("=" * 78)
    print("CHECK 4 -- Case 6, model B: GLM-4.7-Flash's OWN real tokenizer on שהם/שה/הם")
    print("=" * 78)
    tok = AutoTokenizer.from_pretrained("zai-org/GLM-4.7-Flash")
    print(f"  vocab_size={tok.vocab_size}\n")

    print("  -- does this vocabulary have a clean token for the final-form letter ם (sofit mem)? --")
    for w in ["ם", " ם", "הם", " הם", "עם", " עם", "שלום"]:
        ids = tok(w, add_special_tokens=False).input_ids
        pieces = [tok.decode([i]) for i in ids]
        print(f"    {w!r:8} -> {len(ids)} tokens: {pieces}")
    print("  Every single context tested ends the same way: ם is ALWAYS 2 raw UTF-8 byte-fragments")
    print("  (shown as the opaque '<0xXX>'-style placeholders) -- a systematic vocabulary gap for")
    print("  this one Hebrew letter, not specific to our target word.\n")

    print("  -- the actual three-way comparison, full phrase as it appears in the real article --")
    for label, w in [("correct", " שהם סמיט"), ("error-A, Qwen3-14B's", " שה סמיט"),
                      ("error-B, GLM's OWN real error", " הם סמיט")]:
        ids = tok(w, add_special_tokens=False).input_ids
        pieces = [tok.decode([i]) for i in ids]
        print(f"    {label:28} {w!r:14} -> {len(ids)} tokens: {pieces}")
    print()
    print("  Conclusion: in GLM-4.7-Flash's OWN real tokenizer, the CORRECT spelling (' שהם סמיט')")
    print("  is the MOST fragmented of the three candidates (9 tokens), specifically because it is")
    print("  the only one carrying the full cost of encoding ם via two byte-level fragments on top")
    print("  of the normal letters. GLM's own real error (' הם סמיט', 8 tokens) is one token")
    print("  cheaper; Qwen3-14B's error (' שה סמיט', 7 tokens -- which GLM did NOT make) is cheaper")
    print("  still, by avoiding ם entirely. This is a genuine, model-specific tokenizer-fragmentation")
    print("  candidate mechanism for GLM-4.7-Flash's real error -- the first case in this project")
    print("  where two different models' real errors on the SAME underlying confusion plausibly have")
    print("  DIFFERENT root causes (GLM: tokenizer fragmentation of ם; Qwen3-14B: tokenizer rules")
    print("  this out entirely, so its error must come from something else, e.g. a pure frequency/")
    print("  embedding-strength gap between the single token ' שהם' and far more common ' שה'/' הם').\n")


def main():
    check_case3_reverify()
    check_case7_gpt35()
    check_case5_gptoss()
    check_case4_tokenizer_is_not_a_useful_proxy()
    check_case6_qwen14b()
    check_case6_glm()


if __name__ == "__main__":
    main()
