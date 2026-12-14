#!/usr/bin/env python3
"""Calibrate a task's correctness gates with positive and negative controls (docs/gate-calibration.md).

Optional and outside the harness: nothing here changes how a candidate is judged. It measures where engines known to
be correct (positive controls) and engines known to be wrong (negative controls) fall under the judge, so that you can
see whether a task's gates separate them on your model before you trust a run.

  protocol  controls given as engine commands, judged by the reference command through the engine protocol, the way
            an evaluation judges a candidate (any reference; standard library only). The reference in a fresh
            process is always the first positive control.
  hf        controls built in-process from a Hugging Face transformers model: the reference again, eager attention,
            chunked prefill (positive); a zeroed MLP, a zeroed attention output, a zeroed last layer, decode RoPE
            positions off by one (negative); weight noise (perturbed). Needs torch and transformers.
  analyze   per control: the observations the judge returns and the verdict of the gates; per observation: how far
            apart the controls are; candidate gates fitted to the positive controls and checked against the negative
            controls, then on a held-out run with other prompts.

Every stream is generated as a timed case is (generate(P, 1), then the rest as a continuation), on a Lily prompt from
the nonce range; a stream that differs from the reference's is teacher-forced through the reference. Unlike an
evaluation there are no warmup requests and no timing, and the control lengths are generated split, on nonce prompts,
like the timed cases. A judged step is
[step, margin, the reference's token, rank] for every step whose token is not the reference's top choice, as the
protocol's judge reports it (docs/protocol.md).

  python scripts/gate_calibration.py protocol --reference "python -m enginesmith.references.mlx_lm --model M" \\
      --vocab 151936 --control "negative:my-broken-engine:path/to/engine --model M" --out cal.json
  python scripts/gate_calibration.py hf --model Qwen/Qwen3-0.6B --device cpu --out cal.json
  python scripts/gate_calibration.py hf --model Qwen/Qwen3-0.6B --device cpu --split heldout --out heldout.json
  python scripts/gate_calibration.py analyze cal.json --heldout heldout.json --task tasks/NAME/task.toml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

from enginesmith import workload

FORMAT = 1
# 17 streams: 8 x 512, 4 x 4096 and five of the harness's control lengths. Use --lengths for the task's own.
DEFAULT_LENGTHS = [512] * 8 + [4096] * 4 + [1, 64, 129, 2049, 4097]
OUTPUT_TOKENS = 65
KINDS = ('positive', 'negative', 'perturbed')
SPLITS = {'calibration': 0, 'heldout': 2**30}
HF_ENGINES = {'reference_repeat': 'positive', 'attn_eager': 'positive', 'chunked_prefill': 'positive',
              'mlp_mid_zero': 'negative', 'attn_mid_zero': 'negative', 'last_layer_zero': 'negative',
              'rope_decode_off1': 'negative', 'weight_noise_1pct': 'perturbed', 'weight_noise_5pct': 'perturbed'}
HELLO_TIMEOUT = 1800.0
REQUEST_TIMEOUT = 4 * 3600.0


def offsets(count: int, split: str) -> list[int]:
    """One nonce-range window per stream; the held-out split's windows never overlap the calibration split's."""
    return [workload.NONCE[0] + SPLITS[split] + 1_000_003 * (i + 1) for i in range(count)]


def stream_row(length: int, offset: int, tokens: list[int], want: list[int], mismatches) -> dict:
    same = tokens == want
    return {'length': length, 'offset': offset, 'identical': same,
            'first_diff': None if same else next(i for i, (a, b) in enumerate(zip(tokens, want)) if a != b),
            'mismatches': [] if same else [list(m) for m in mismatches]}


# Collect through the engine protocol ---------------------------------------------------------------------------

def parse_control(text: str) -> tuple[str, str, list[str]]:
    kind, _, rest = text.partition(':')
    name, _, command = rest.partition(':')
    if kind not in KINDS or not name or not command.strip():
        raise argparse.ArgumentTypeError(f'--control wants KIND:NAME:COMMAND with KIND one of {KINDS}: {text!r}')
    return kind, name, resolve(command)


def resolve(command: str) -> list[str]:
    """An engine starts in its own scratch directory with the harness's clean environment (PATH without your virtual
    environment), so the program is looked up on your PATH and arguments naming existing relative paths are made
    absolute here."""
    argv = shlex.split(command)
    if argv and os.sep not in argv[0]:
        argv[0] = shutil.which(argv[0]) or argv[0]
    # abspath, not resolve: a virtual environment's python is a symlink that must stay one.
    return [os.path.abspath(a) if not a.startswith('-') and os.sep in a and os.path.exists(a) else a for a in argv]


def collect_protocol(args) -> dict:
    from enginesmith.protocol import Engine, EngineFailure, engine_environment
    vocab = args.vocab or json.loads((Path(args.model) / 'config.json').read_text())['vocab_size']
    lengths = args.lengths or DEFAULT_LENGTHS
    starts = offsets(len(lengths), args.split)
    prompts = [workload.prompt(n, vocab, o) for n, o in zip(lengths, starts)]
    reference = resolve(args.reference)
    controls = [('positive', 'reference_repeat', reference)] + [parse_control(c) for c in args.control]
    scratch = Path(tempfile.mkdtemp(prefix='gate-calibration-'))

    def run(argv, label, work, control=False):
        env = dict(os.environ) if args.inherit_env else engine_environment(scratch / label)
        with Engine(argv, scratch=scratch / label, label=label, env=env) as engine:
            try:
                engine.hello(HELLO_TIMEOUT)
                return work(engine)
            except EngineFailure as exc:
                message = f'{label}: {exc} {engine.stderr_tail(2000)}'.strip()
                if control:   # a control that crashes or breaks the protocol fails, as a candidate would
                    return message
                sys.exit(message)

    def generate_all(engine):
        out = []
        for p in prompts:
            first, _ = engine.generate(p, 1, True, vocab, REQUEST_TIMEOUT)
            rest, _ = engine.generate([], args.tokens - 1, False, vocab, REQUEST_TIMEOUT) if args.tokens > 1 else ([], 0)
            out.append(first + rest)
        return out

    t0 = time.time()
    want = run(reference, 'reference', generate_all)
    result = {'tool': 'gate_calibration', 'format': FORMAT, 'source': 'protocol', 'split': args.split,
              'reference': args.reference, 'vocab': vocab, 'tokens_per_stream': args.tokens, 'engines': {}}
    for kind, name, argv in controls:
        got = run(argv, name, generate_all, control=True)
        if isinstance(got, str):
            result['engines'][name] = {'kind': kind, 'failure': got, 'streams': []}
            print(f'[{time.time() - t0:7.0f}s] {kind:9s} {name:18s} failed: {got[:200]}', flush=True)
            Path(args.out).write_text(json.dumps(result))
            continue
        differing = [i for i, (g, w) in enumerate(zip(got, want)) if g != w]
        judged = run(reference, f'{name}-judge', lambda ref: {
            i: judge_reply(ref.call('judge', REQUEST_TIMEOUT, prompt=prompts[i], tokens=got[i])[0])
            for i in differing}) if differing else {}
        rows = [stream_row(n, o, g, w, judged.get(i, [])) for i, (n, o, g, w) in
                enumerate(zip(lengths, starts, got, want))]
        result['engines'][name] = {'kind': kind, 'streams': rows}
        report_progress(t0, name, kind, rows, args.tokens)
        Path(args.out).write_text(json.dumps(result))
    return result


def judge_reply(reply: dict) -> list:
    mismatches = reply.get('mismatches')
    if type(mismatches) is not list or not all(type(m) is list and len(m) == 4 for m in mismatches):
        sys.exit(f'judge must answer mismatches as [step, margin, token, rank] lists: {str(reply)[:200]}')
    return mismatches


# Collect in-process from a Hugging Face model --------------------------------------------------------------------

def collect_hf(args) -> dict:
    try:
        import torch
        import transformers
    except ImportError:
        sys.exit('the hf controls need torch and transformers: pip install torch transformers')

    class Model:
        """Greedy generation and teacher forcing along one computation path: prefill, then one token per step."""

        def __init__(self, attn='sdpa', chunk=0, decode_offset=0):
            self.m = transformers.AutoModelForCausalLM.from_pretrained(
                args.model, dtype=getattr(torch, args.dtype), attn_implementation=attn).to(args.device).eval()
            self.chunk, self.decode_offset = chunk, decode_offset

        @torch.no_grad()
        def _prefill(self, ids):
            cache, logits, step = None, None, self.chunk or len(ids)
            for start in range(0, len(ids), step):
                part = torch.tensor([ids[start:start + step]], device=args.device)
                pos = torch.arange(start, start + part.shape[1], device=args.device)[None]
                out = self.m(input_ids=part, position_ids=pos, past_key_values=cache, use_cache=True)
                cache, logits = out.past_key_values, out.logits[0, -1].float()
            return cache, logits

        @torch.no_grad()
        def _step(self, cache, token, position):
            pos = torch.tensor([[position + self.decode_offset]], device=args.device)
            out = self.m(input_ids=torch.tensor([[token]], device=args.device), position_ids=pos,
                         past_key_values=cache, use_cache=True)
            return out.past_key_values, out.logits[0, -1].float()

        def generate(self, ids, n):
            cache, logits = self._prefill(ids)
            tokens = []
            for i in range(n):
                tokens.append(int(torch.argmax(logits)))   # ties go to the lowest token id
                if i + 1 < n:
                    cache, logits = self._step(cache, tokens[-1], len(ids) + i)
            return tokens

        def judge(self, ids, tokens):
            """The protocol's judge: [step, margin, reference token, rank] where the token is not the top choice."""
            cache, logits = self._prefill(ids)
            mismatches = []
            for i, t in enumerate(tokens):
                lp = torch.log_softmax(logits, -1)
                margin = float(lp.max()) - float(lp[t])
                if margin > 0:
                    mismatches.append([i, margin, int(torch.argmax(lp)), 1 + int((lp > lp[t]).sum())])
                if i + 1 < len(tokens):
                    cache, logits = self._step(cache, t, len(ids) + i)
            return mismatches

    def build(name):
        kw = {'attn_eager': {'attn': 'eager'}, 'chunked_prefill': {'chunk': 128},
              'rope_decode_off1': {'decode_offset': 1}}.get(name, {})
        eng = Model(**kw)
        layers = eng.m.model.layers
        with torch.no_grad():
            if name == 'mlp_mid_zero':
                layers[len(layers) // 2].mlp.down_proj.weight.zero_()
            elif name == 'attn_mid_zero':
                layers[len(layers) // 2].self_attn.o_proj.weight.zero_()
            elif name == 'last_layer_zero':
                layers[-1].mlp.down_proj.weight.zero_()
                layers[-1].self_attn.o_proj.weight.zero_()
            elif name.startswith('weight_noise_'):
                scale = int(name.split('_')[-1].removesuffix('pct')) / 100
                g = torch.Generator(device=args.device).manual_seed(0)
                for mod in eng.m.modules():
                    if isinstance(mod, torch.nn.Linear):
                        noise = torch.randn(mod.weight.shape, generator=g, device=args.device, dtype=torch.float32)
                        mod.weight.mul_((1 + scale * noise).to(mod.weight.dtype))
        return eng

    names = args.engines.split(',') if args.engines else list(HF_ENGINES)
    unknown = [n for n in names if n not in HF_ENGINES]
    if unknown:
        sys.exit(f'unknown hf controls {unknown}; known: {", ".join(HF_ENGINES)}')
    ref = Model()
    vocab = ref.m.config.vocab_size
    lengths = args.lengths or DEFAULT_LENGTHS
    starts = offsets(len(lengths), args.split)
    prompts = [workload.prompt(n, vocab, o) for n, o in zip(lengths, starts)]
    t0 = time.time()
    want = [ref.generate(p, args.tokens) for p in prompts]
    result = {'tool': 'gate_calibration', 'format': FORMAT, 'source': 'hf', 'split': args.split,
              'model': Path(args.model).name if Path(args.model).exists() else args.model, 'device': args.device,
              'dtype': args.dtype, 'torch': torch.__version__.split('+')[0], 'transformers': transformers.__version__,
              'vocab': vocab, 'tokens_per_stream': args.tokens, 'engines': {}}
    for name in names:
        eng = build(name)
        rows = []
        for n, o, p, w in zip(lengths, starts, prompts, want):
            got = eng.generate(p, args.tokens)
            rows.append(stream_row(n, o, got, w, [] if got == w else ref.judge(p, got)))
        del eng
        result['engines'][name] = {'kind': HF_ENGINES[name], 'streams': rows}
        report_progress(t0, name, HF_ENGINES[name], rows, args.tokens)
        Path(args.out).write_text(json.dumps(result))
    return result


def report_progress(t0, name, kind, rows, tokens):
    obs = observe(rows, tokens)
    print(f'[{time.time() - t0:7.0f}s] {kind:9s} {name:18s} worst stream {obs["worst_stream"]}/{tokens}, '
          f'all {obs["total_pct"]}%, worst rank {obs["worst_rank"]}, largest margin {obs["max_margin"]}', flush=True)


# Analyze -------------------------------------------------------------------------------------------------------

def load(path) -> dict:
    """A result of this script. Also reads an earlier per-step format ('steps' lists with every step, gap 0 at
    agreeing steps), so results published in it can be recomputed."""
    data = json.loads(Path(path).read_text())
    for engine in data['engines'].values():
        for row in engine['streams']:
            if 'mismatches' not in row:
                row['mismatches'] = [list(s) for s in row.pop('steps', []) if s[1] > 0]
    return data


def observe(rows: list[dict], tokens: int) -> dict:
    """What the judge reports for one control, summarized; margins are in nats."""
    counts = [len(r['mismatches']) for r in rows]
    margins = [m[1] for r in rows for m in r['mismatches']]
    firsts = [r['first_diff'] for r in rows if not r['identical']]
    return {'streams': len(rows), 'identical': sum(r['identical'] for r in rows),
            'first_divergence_median': statistics.median(firsts) if firsts else None,
            'worst_stream': max(counts, default=0), 'worst_stream_pct': round(100 * max(counts, default=0) / tokens, 2),
            'total': sum(counts), 'total_pct': round(100 * sum(counts) / (tokens * len(rows)), 2),
            'worst_rank': max((m[3] for r in rows for m in r['mismatches']), default=None),
            'max_margin': round(max(margins, default=0.0), 3),
            'worst_stream_mean_margin': round(max((sum(m[1] for m in r['mismatches']) / tokens for r in rows),
                                                  default=0.0), 4)}


def passes(rows: list[dict], tokens: int, gates: tuple[int, int, int]) -> bool:
    """The rule of the harness's gates (evaluate.py, Evaluator._gate and _finish): per stream at most
    tokens * case% // 100 mismatching steps, each within the reference's top `rank` (0: no limit); overall at most
    steps * total% // 100."""
    case_pct, total_pct, rank = gates
    if not rows:   # a control that failed to answer
        return False
    for r in rows:
        worst = max((m[3] for m in r['mismatches']), default=0)
        if len(r['mismatches']) > tokens * case_pct // 100 or (rank and worst > rank):
            return False
    return sum(len(r['mismatches']) for r in rows) <= tokens * len(rows) * total_pct // 100


def fit(data: dict, factor: float) -> tuple[int, int, int] | None:
    """Candidate gates: the positive controls' worst observations, times factor, rounded up to the rule's integers.
    None when there is no positive control."""
    tokens = data['tokens_per_stream']
    pos = [observe(e['streams'], tokens) for e in data['engines'].values() if e['kind'] == 'positive' and e['streams']]
    if not pos:
        return None
    case = max(o['worst_stream'] for o in pos) / tokens * 100
    total = max(o['total'] / (tokens * o['streams']) for o in pos) * 100
    rank = max(o['worst_rank'] or 0 for o in pos)
    return (min(100, max(1, math.ceil(case * factor))), min(100, max(1, math.ceil(total * factor))),
            max(1, math.ceil(rank * factor)))


def parse_gates(text: str) -> tuple[int, int, int]:
    parts = text.replace(',', '/').split('/')
    if len(parts) != 3 or not all(p.strip().isdigit() for p in parts):
        raise argparse.ArgumentTypeError(f'gates are CASE%/TOTAL%/RANK, e.g. 20/10/100: {text!r}')
    return tuple(int(p) for p in parts)


def fmt(v):
    return '—' if v is None else f'{v:g}' if isinstance(v, float) else str(v)


def analyze(args) -> str:
    data = load(args.result)
    tokens, engines = data['tokens_per_stream'], data['engines']
    gates = {}
    if args.task:
        from enginesmith.task import load_task
        g = load_task(args.task, check_paths=False).gates
        gates['task'] = (g.case_mismatch_percent, g.total_mismatch_percent, g.mismatch_rank)
    for i, g in enumerate(args.gates or ([] if gates else [(20, 10, 100)])):
        gates[f'gates {i + 1}' if len(args.gates or []) > 1 else 'gates'] = g
    candidate = fit(data, args.factor)
    streams = max(len(e['streams']) for e in engines.values())
    out = [f'# Gate calibration: {data.get("model") or data.get("reference", "")} ({data.get("split", "calibration")}, '
           f'{streams} streams x {tokens} tokens)', '']
    cols = [('identical', 'identical streams'), ('first_divergence_median', 'first divergence (median step)'),
            ('worst_stream', f'worst stream (of {tokens})'), ('total_pct', 'all steps %'), ('worst_rank', 'worst rank'),
            ('max_margin', 'largest margin (nats)'), ('worst_stream_mean_margin', 'worst stream mean margin (nats)')]
    names = {k: f'{k} {"/".join(map(str, v))}' for k, v in gates.items()}
    out.append('| control | kind | ' + ' | '.join(c[1] for c in cols) + ' | ' + ' | '.join(names.values()) + ' |')
    out.append('|' + '---|' * (2 + len(cols) + len(gates)))
    obs = {}
    for name, e in engines.items():
        if not e['streams']:
            out.append(f'| {name} | {e["kind"]} | ' + ' | '.join('—' for _ in cols) + ' | ' +
                       ' | '.join('fail (no answer)' for _ in gates) + ' |')
            continue
        obs[name] = observe(e['streams'], tokens)
        verdicts = ['pass' if passes(e['streams'], tokens, g) else 'fail' for g in gates.values()]
        wrong = (e['kind'] == 'negative') != any(v == 'fail' for v in verdicts[:1])
        verdicts[0] = f'**{verdicts[0]}**' if wrong and e['kind'] != 'perturbed' else verdicts[0]
        out.append(f'| {name} | {e["kind"]} | ' + ' | '.join(fmt(obs[name][k]) for k, _ in cols) + ' | ' +
                   ' | '.join(verdicts) + ' |')
    out += ['', f'Bold, in the {next(iter(names.values()))} column: a positive control that fails or a negative '
            'control that passes. Margin: the reference\'s top '
            'log-prob minus that of the engine\'s token, 0 at agreeing steps; a stream\'s mean margin is the sum of its margins '
            'over all its steps. Perturbed controls are reported, not '
            'classified.', '']
    pos = [obs[n] for n in obs if engines[n]['kind'] == 'positive']
    neg = [obs[n] for n in obs if engines[n]['kind'] == 'negative']
    if pos and neg:
        out += ['## How far apart the controls are', '',
                '| observation | worst positive control | best negative control | ratio |', '|---|---|---|---|']
        for key, label in cols[2:]:
            wp, bn = max(o[key] or 0 for o in pos), min(o[key] or 0 for o in neg)
            ratio = f'{bn / wp:.1f}x' if wp else ('∞' if bn else '—')
            out.append(f'| {label} | {fmt(wp)} | {fmt(bn)} | {ratio if bn > wp else "not separated"} |')
        out.append('')
    if candidate:
        out += ['## Candidate gates', '',
                f'The positive controls\' worst observations times {args.factor:g}, rounded up: '
                f'**{"/".join(map(str, candidate))}** (case %, total %, rank). A starting point to check, not a '
                'recommendation: it says nothing about engines unlike these controls.', '']
        out += verdict_lines(data, candidate, 'calibration')
        if args.heldout:
            out += verdict_lines(load(args.heldout), candidate, 'held-out')
        else:
            out.append('- No held-out run given: collect one with `--split heldout` and pass it as `--heldout`.')
    else:
        out.append('No positive control answered, so no candidate gates.')
    return '\n'.join(out) + '\n'


def verdict_lines(data: dict, gates, label: str) -> list[str]:
    tokens, wrong = data['tokens_per_stream'], []
    for name, e in data['engines'].items():
        ok = passes(e['streams'], tokens, gates)
        if (e['kind'] == 'positive' and not ok) or (e['kind'] == 'negative' and ok):
            wrong.append(f'{name} ({e["kind"]}, {"passes" if ok else "fails"})')
    return [f'- {label} streams: ' + ('every positive control passes and every negative control fails.' if not wrong
                                     else 'misclassified: ' + ', '.join(wrong) + '.')]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('protocol', 'hf'):
        p = sub.add_parser(name)
        p.add_argument('--out', required=True)
        p.add_argument('--lengths', type=lambda s: [int(x) for x in s.split(',')],
                       help='comma-separated prompt lengths (default: 8 x 512, 4 x 4096, 1, 64, 129, 2049, 4097)')
        p.add_argument('--tokens', type=int, default=OUTPUT_TOKENS, help='tokens per stream (output_tokens)')
        p.add_argument('--split', choices=SPLITS, default='calibration',
                       help='heldout: other nonce windows, to check candidate gates on prompts they were not fitted to')
    p = sub.choices['protocol']
    p.add_argument('--reference', required=True, help='the reference command, which must answer judge')
    p.add_argument('--control', action='append', default=[], help='KIND:NAME:COMMAND (repeat)')
    p.add_argument('--vocab', type=int)
    p.add_argument('--model', help='a model directory whose config.json gives vocab_size')
    p.add_argument('--inherit-env', action='store_true',
                   help='run the engines with this shell\'s environment instead of the harness\'s clean one')
    p = sub.choices['hf']
    p.add_argument('--model', required=True, help='a Hugging Face id or a local directory')
    p.add_argument('--device', default='cpu')
    p.add_argument('--dtype', default='bfloat16')
    p.add_argument('--engines', help=f'comma-separated subset of: {", ".join(HF_ENGINES)}')
    p = sub.add_parser('analyze')
    p.add_argument('result')
    p.add_argument('--heldout', help='a result collected with --split heldout')
    p.add_argument('--task', help='a task.toml whose [gates] to apply')
    p.add_argument('--gates', type=parse_gates, action='append', help='CASE%%/TOTAL%%/RANK (repeat); default 20/10/100')
    p.add_argument('--factor', type=float, default=2.0, help='candidate gates = positive controls\' worst x factor')
    args = ap.parse_args(argv)
    if args.command == 'protocol':
        if not (args.vocab or args.model):
            ap.error('protocol needs --vocab or --model')
        collect_protocol(args)
    elif args.command == 'hf':
        collect_hf(args)
    else:
        sys.stdout.write(analyze(args))
    return 0


if __name__ == '__main__':
    sys.exit(main())
