# Calibrating the correctness gates with controls

The gates decide whether a candidate's tokens agree with the reference (docs/design.md, correctness; `[gates]` in
docs/task.md). Their defaults were chosen to accept the near-ties of a correct engine and reject a wrong one, but how
far apart correct and wrong engines fall under the judge depends on the model: on a near-tie MoE model the reference
judged against itself can already sit at the per-stream limit
([#20](https://github.com/EngineSmith/enginesmith/issues/20)), and on a small dense model some structurally
wrong engines pass. `scripts/gate_calibration.py` measures this for your model before you trust a run. It is
optional, runs outside the harness and changes nothing in how a candidate is judged.

## The procedure

1. **Positive controls**: implementations that are correct and must pass. The reference run again is always one; add legitimate variants that compute the same thing another way (another attention kernel, chunked
   prefill, another thread count).
2. **Negative controls**: implementations that are wrong on purpose and must fail, ideally graded from obvious (a
   zeroed last layer) to subtle (one layer's output lost, RoPE positions off by one in decode).
3. **The distributions**: run every control on the same streams and look at what the judge reports for each: the
   mismatching steps per stream and overall, the worst rank, and the margins (the reference's top log-prob minus that
   of the engine's token) that the judge returns with every mismatch.
4. **Gates**: check that the task's gates pass every positive control and fail every negative one. The script also
   prints candidate gates fitted to the positive controls (their worst observations times `--factor`, default 2) and
   which negative controls they would still accept. Candidate gates are a starting point, not a recommendation.
5. **Held-out check**: collect the controls again on other prompts (`--split heldout` uses nonce windows that never
   overlap the calibration split's) and check the gates there, so that they were not fitted to the streams they are
   judged on.

If no setting of the three limits separates the controls, the count-and-rank rule cannot tell those engines apart on
this model; on Qwen3-0.6B the margins still could (below), which is worth reporting in an issue (template: "Change to the judging
rules").

## Collecting controls

Through the engine protocol, with any reference that answers `judge` (standard library only). Every stream is
generated as a timed case is, `generate(P, 1)` and then the rest as a continuation, and every stream that differs from
the reference's is teacher-forced through the reference. Unlike an evaluation there are no warmup requests and no
timing, and the control lengths are generated split, on nonce prompts, like timed cases. Engines start in their own
scratch directory with the harness's clean environment (`--inherit-env` keeps your shell's): the script looks the
program up on your PATH and makes arguments that name existing relative paths absolute.

```
python scripts/gate_calibration.py protocol --reference "python -m enginesmith.references.mlx_lm --model models/M" \
    --model models/M --lengths 1,64,129,512,4096 \
    --control "positive:threads-4:path/to/engine --model models/M --threads 4" \
    --control "negative:no-rope-in-decode:path/to/broken-engine --model models/M" --out cal.json
```

In-process from a Hugging Face transformers model, with a built-in library of controls (needs `torch` and
`transformers`, which the harness does not install): the reference again, eager attention, prefill in chunks of 128
tokens (positive); the middle layer's MLP `down_proj` zeroed, its attention `o_proj` zeroed, the last layer's MLP and
attention outputs zeroed, decode tokens given RoPE position p + 1 (negative); every Linear weight times (1 + 1% or 5%
Gaussian noise) (perturbed, reported but not classified):

```
python scripts/gate_calibration.py hf --model Qwen/Qwen3-0.6B --device cpu --out cal.json
python scripts/gate_calibration.py hf --model Qwen/Qwen3-0.6B --device cpu --split heldout --out heldout.json
```

The default plan is 17 streams of 65 tokens: 8 x 512, 4 x 4096 and the control lengths 1, 64, 129, 2049 and 4097.
`--lengths` and `--tokens` set the task's own. A model of 0.6B parameters takes about 35 minutes per split on 4 CPU
cores; `--lengths 1,64,129,512 --tokens 33` is a smoke test of a few minutes. CPU numerics differ from an
accelerator's, so the positive controls' numbers move with the device.

## Reading the result

```
python scripts/gate_calibration.py analyze cal.json --heldout heldout.json --task tasks/NAME/task.toml
```

prints one row per control with its observations and the verdict of the task's gates (`--gates 20/10/100`, repeatable,
for others), marks in bold, in the first gates column, a positive control that fails or a negative control that passes, then per observation the
worst positive control against the best negative one, and the candidate gates on both splits. Keep the output with
the task's plan.

The rule it applies is the harness's (`Evaluator._gate` and `_finish` in `src/enginesmith/evaluate.py`): a stream
passes with at most `output_tokens * case_mismatch_percent // 100` mismatching steps, each within the reference's top
`mismatch_rank` choices; the evaluation with at most `total_steps * total_mismatch_percent // 100` mismatching steps.

## An example: Qwen3-0.6B on CPU

Qwen3-0.6B in bf16, transformers 4.57.0 (sdpa) as the reference, PyTorch 2.9, 4 CPU cores, the default plan (1,105 judged steps per control). bf16 CPU kernels differ between processors, so
other machines will give somewhat different numbers:

| control | kind | worst stream (of 65) | all steps | worst rank | largest margin (nats) | 20/10/100 |
|---|---|---|---|---|---|---|
| reference again | positive | 0 | 0% | — | 0 | pass |
| eager attention | positive | 2 | 0.63% | 2 | 0.25 | pass |
| chunked prefill | positive | 2 | 0.54% | 3 | 0.125 | pass |
| MLP zeroed (middle layer) | negative | 16 | 7.06% | 44 | 5.6 | fail |
| attention output zeroed (middle layer) | negative | 10 | 4.07% | 11 | 5.0 | **pass** |
| last layer zeroed | negative | 15 | 7.15% | 3,769 | 14.8 | fail |
| decode RoPE position + 1 | negative | 3 | 1.09% | 30 | 2.2 | **pass** |

The default gates accept two of the four negative controls on this model. On a held-out run (17 other nonce windows)
they accept the RoPE engine again, while gates fitted with `--factor 2` (7/2/6 here) classify every held-out control
correctly; with `--factor 1` (4/1/3) they would reject both correct variants there, because the positive controls'
worst observations move with the prompts. The controls are separated by 1.5x on the
mismatch counts and by 8.9x on the largest margin (2.7x without the RoPE engine's single largest step). These are
numbers for one model on one device, not limits to adopt.
