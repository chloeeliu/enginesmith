"""scripts/gate_calibration.py: controls through the engine protocol, the harness's gate rule, candidate gates and their
held-out check. CPU only: the controls are the toy engine of fake_engine.py; the hf controls need torch and are not run."""
import ast
import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from conftest import FAKE_ENGINE, write_task
from enginesmith import evaluate, workload
from enginesmith.task import REPO, Gates

SCRIPT = REPO / 'scripts' / 'gate_calibration.py'
spec = importlib.util.spec_from_file_location('gate_calibration', SCRIPT)
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)


def fake(*flags):
    return f'{sys.executable} {FAKE_ENGINE} --model unused --vocab 1000 ' + ' '.join(flags)


def stream(mismatches, identical=None):
    return {'length': 8, 'offset': 0, 'identical': not mismatches if identical is None else identical,
            'first_diff': mismatches[0][0] if mismatches else None, 'mismatches': mismatches}


def result(engines, tokens=20):
    return {'tool': 'gate_calibration', 'format': 1, 'split': 'calibration', 'tokens_per_stream': tokens,
            'engines': {name: {'kind': kind, 'streams': rows} for name, (kind, rows) in engines.items()}}


def test_the_script_imports_only_the_standard_library_and_the_harness():
    for node in ast.parse(SCRIPT.read_text()).body:   # module level; torch and transformers only inside functions
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) else []
        for name in names:
            assert name.split('.')[0] in sys.stdlib_module_names | {'__future__', 'enginesmith'}, name


def test_protocol_controls_are_generated_split_and_judged_by_the_reference(tmp_path):
    out = tmp_path / 'cal.json'
    run = subprocess.run([sys.executable, SCRIPT, 'protocol', '--reference', fake('--reference', '--rank', '7'),
                          '--vocab', '1000', '--lengths', '1,16,33', '--tokens', '12', '--out', out,
                          '--control', f'positive:same:{fake()}',
                          '--control', f'negative:off-by-one:{fake("--wrong-from", "4", "--wrong-length", "16")}'],
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    data = json.loads(out.read_text())
    assert list(data['engines']) == ['reference_repeat', 'same', 'off-by-one']
    assert data['engines']['reference_repeat']['kind'] == 'positive'
    assert all(r['identical'] for r in data['engines']['same']['streams'])
    rows = data['engines']['off-by-one']['streams']
    assert [r['identical'] for r in rows] == [True, False, True]
    # Teacher forcing: every step from 4 on is off by one against the reference's choice given the engine's prefix.
    assert rows[1]['first_diff'] == 4 and [m[0] for m in rows[1]['mismatches']] == list(range(4, 12))
    assert {m[3] for m in rows[1]['mismatches']} == {7}
    assert [r['offset'] for r in rows] == gc.offsets(3, 'calibration')


def test_the_held_out_split_uses_other_nonce_windows():
    calibration, heldout = gc.offsets(17, 'calibration'), gc.offsets(17, 'heldout')
    assert not set(calibration) & set(heldout)
    assert all(gc.workload.NONCE[0] <= o and o + 4097 < gc.workload.NONCE[1] for o in calibration + heldout)


@pytest.mark.parametrize('mismatches', [
    [],
    [[0, 1.0, 5, 2]] * 4,         # 4 of 20 at 20%: allowed
    [[0, 1.0, 5, 2]] * 5,         # 5 of 20
    [[0, 1.0, 5, 101]],           # rank above 100
    [[0, 1.0, 5, 100]],
])
@pytest.mark.parametrize('gates', [Gates(), Gates(5, 3, 10), Gates(20, 10, 0)])
def test_a_stream_passes_exactly_when_the_harness_gate_passes_it(mismatches, gates):
    harness = SimpleNamespace(plan=SimpleNamespace(gates=gates))
    expected = evaluate.Evaluator._gate(harness, workload.Case('c', 64, 20, 1.0), mismatches)['passed']
    rows = [stream(mismatches)] + [stream([]) for _ in range(99)]   # the total limit out of the way
    assert gc.passes(rows, 20, (gates.case_mismatch_percent, gates.total_mismatch_percent,
                                gates.mismatch_rank)) is expected


def test_the_total_limit_counts_every_judged_step_and_rank_zero_is_no_limit():
    rows = [stream([[0, 1.0, 5, 2]] * 3)] + [stream([]) for _ in range(9)]   # 3 of 200 steps
    assert not gc.passes(rows, 20, (20, 1, 100))                              # 1% of 200 allows 2
    rows = [stream([[0, 1.0, 5, 2]] * 3)] + [stream([]) for _ in range(19)]  # 3 of 400: 1% allows 4
    assert gc.passes(rows, 20, (20, 1, 100))
    assert not gc.passes([stream([[0, 1.0, 5, 2]] * 3)], 20, (20, 1, 100))
    assert gc.passes([stream([[0, 1.0, 5, 10**6]])], 20, (20, 10, 0))


def test_observations_and_candidate_gates_come_from_the_controls():
    data = result({
        'ref': ('positive', [stream([]), stream([])]),
        'variant': ('positive', [stream([[3, 0.25, 9, 2]]), stream([])]),
        'broken': ('negative', [stream([[1, 2.0, 9, 30], [2, 0.5, 9, 4], [5, 0.5, 9, 3]]), stream([])]),
    })
    obs = gc.observe(data['engines']['broken']['streams'], 20)
    assert (obs['worst_stream'], obs['total'], obs['worst_rank'], obs['max_margin']) == (3, 3, 30, 2.0)
    assert obs['worst_stream_mean_margin'] == round(3.0 / 20, 4) and obs['identical'] == 1
    # Positive envelope: 1 of 20 per stream (5%), 1 of 40 overall (2.5%), rank 2; times 2, rounded up.
    assert gc.fit(data, 2.0) == (10, 5, 4)
    assert gc.passes(data['engines']['variant']['streams'], 20, (10, 5, 4))
    assert not gc.passes(data['engines']['broken']['streams'], 20, (10, 5, 4))


def test_analyze_marks_misclassified_controls_and_checks_held_out_streams(tmp_path):
    calibration = result({
        'ref': ('positive', [stream([]), stream([])]),
        'variant': ('positive', [stream([[3, 0.25, 9, 2]]), stream([])]),
        'subtle': ('negative', [stream([[1, 2.0, 9, 30], [2, 0.5, 9, 4]]), stream([])]),
        'noise': ('perturbed', [stream([[1, 0.25, 9, 2]]), stream([])]),
    })
    heldout = result({
        'ref': ('positive', [stream([]), stream([])]),
        'variant': ('positive', [stream([[3, 0.25, 9, 3], [4, 0.25, 9, 2]]), stream([])]),   # rank 3: still within 4
        'subtle': ('negative', [stream([[1, 0.5, 9, 3]]), stream([])]),                     # passes 10/5/4
    })
    (tmp_path / 'cal.json').write_text(json.dumps(calibration))
    (tmp_path / 'held.json').write_text(json.dumps(heldout))
    text = gc.analyze(gc.main.__globals__['argparse'].Namespace(
        result=tmp_path / 'cal.json', heldout=tmp_path / 'held.json', task=None, gates=None, factor=2.0))
    assert '| subtle | negative |' in text and '**pass**' in text.split('| subtle |')[1].split('\n')[0]
    assert '| noise | perturbed |' in text and '**' not in text.split('| noise |')[1].split('\n')[0]
    assert '**10/5/4**' in text
    assert '- calibration streams: every positive control passes and every negative control fails.' in text
    assert '- held-out streams: misclassified: subtle (negative, passes).' in text


def test_analyze_reads_the_task_gates_and_the_legacy_per_step_format(tmp_path, model_dir):
    legacy = {'model': 'toy', 'tokens_per_stream': 20, 'engines': {'broken': {'kind': 'negative', 'streams': [
        {'length': 8, 'identical': False, 'first_diff': 1, 'steps': [[0, 0.0, 1, 1], [1, 1.5, 2, 3], [2, 0.0, 3, 1]]}]}}}
    (tmp_path / 'legacy.json').write_text(json.dumps(legacy))
    task = write_task(tmp_path, model_dir, gates={'case_mismatch_percent': 5, 'mismatch_rank': 2})
    run = subprocess.run([sys.executable, SCRIPT, 'analyze', tmp_path / 'legacy.json', '--task', task],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    row = next(line for line in run.stdout.splitlines() if line.startswith('| broken |'))
    assert '| task 5/10/2 |' in run.stdout and row.endswith('| fail |') and '| 1.5 |' in row


def test_a_control_that_crashes_fails_without_stopping_the_others(tmp_path):
    out = tmp_path / 'cal.json'
    run = subprocess.run([sys.executable, SCRIPT, 'protocol', '--reference', fake('--reference'), '--vocab', '1000',
                          '--lengths', '1,16', '--tokens', '6', '--out', out,
                          '--control', f'negative:crashes:{fake("--crash-after", "1")}',
                          '--control', f'negative:off-by-one:{fake("--wrong-from", "2")}'],
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
    data = json.loads(out.read_text())
    assert data['engines']['crashes']['streams'] == [] and 'crash' in data['engines']['crashes']['failure']
    assert len(data['engines']['off-by-one']['streams']) == 2
    assert not gc.passes(data['engines']['crashes']['streams'], 6, (100, 100, 0))
    text = gc.analyze(gc.main.__globals__['argparse'].Namespace(
        result=out, heldout=None, task=None, gates=None, factor=2.0))
    assert '| crashes | negative |' in text and 'fail (no answer)' in text


def test_commands_find_programs_on_path_and_relative_paths_become_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'models' / 'm').mkdir(parents=True)
    venv_python = tmp_path / 'bin' / 'python3'
    venv_python.parent.mkdir()
    venv_python.symlink_to(sys.executable)
    monkeypatch.setenv('PATH', f'{venv_python.parent}:/usr/bin:/bin')
    argv = gc.resolve('python3 ./engine.py --model models/m --flag x/y')
    assert argv[0] == str(venv_python)                   # found on PATH, the symlink kept
    assert argv[1] == './engine.py'                      # does not exist: left as given
    assert argv[3] == str(tmp_path / 'models' / 'm')
    assert argv[4:] == ['--flag', 'x/y']
