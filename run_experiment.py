"""M7 orchestration. Defaults to dry-run; official execution needs explicit approval.

Standard library only. The child benchmarks own timing; this process waits without
polling. Immutable, hash-chained manifest revisions preserve every attempt.
"""
import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import re
import runpy
import statistics
import subprocess
import sys
import time
from uuid import uuid4
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / '.venv/Scripts/python.exe'
IMAGE = 'images/testing picture.jpeg'
CHECKPOINT = 'models/torch_hub/checkpoints/resnet18-f37072fd.pth'
SCHEDULE = ROOT / 'm7_schedule.json'
FREEZE = ROOT / 'm7_freeze.json'
CODE = ('benchmark_cpu.py', 'benchmark_gpu.py', 'model.py', 'preprocessing.py',
        'run_experiment.py')
MODES = {'E': 'compute', 'W': 'wall', 'T': 'transfer'}


def now():
    return datetime.now().astimezone().isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def local(path):
    p = (ROOT / path).resolve()
    if not p.is_relative_to(ROOT):
        raise ValueError('Path outside workspace refused')
    return p


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def write_new(path, data):
    """Exclusive creation: no previous record can be overwritten."""
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def generated_schedule():
    ids = [f'C{t}b{b}' for t in (1, 2, 4, 6, 8, 12) for b in (1, 8, 32)]
    ids += [f'{m}b{b}' for m in 'EWT' for b in (1, 8, 32)]
    rng = random.Random(20261202)
    rng.shuffle(ids)
    groups = [ids[i:i + 9] for i in range(0, 27, 9)]
    rows = []
    for block in range(3):
        order = []
        for offset in range(3):
            group = groups[(block + offset) % 3].copy()
            rng.shuffle(group)
            order.extend(group)
        rows.extend({'block': block + 1, 'position': i, 'config': c}
                    for i, c in enumerate(order, 1))
    return rows


def read_schedule(path=SCHEDULE):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = obj['runs']
    if obj['seed'] != 20261202 or rows != generated_schedule():
        raise ValueError('Frozen schedule differs from approved seeded order')
    configs = {r['config'] for r in rows}
    if len(rows) != 81 or len(configs) != 27:
        raise ValueError('Schedule size incorrect')
    for block in (1, 2, 3):
        group = [r for r in rows if r['block'] == block]
        if len(group) != 27 or {r['config'] for r in group} != configs:
            raise ValueError('Duplicate or missing configuration')
    for c in configs:
        if sorted((r['position'] - 1) // 9 for r in rows if r['config'] == c) != [0, 1, 2]:
            raise ValueError('Schedule positional imbalance')
    return obj


def config(c):
    match = re.fullmatch(r'(C(1|2|4|6|8|12)|[EWT])b(1|8|32)', c)
    if not match:
        raise ValueError('Invalid configuration identifier')
    return {'batch': int(match[3]), 'threads': int(match[2]) if match[2] else None,
            'mode': 'cpu' if c.startswith('C') else MODES[c[0]]}


def command(row):
    c = config(row['config'])
    script = 'benchmark_cpu.py' if c['mode'] == 'cpu' else 'benchmark_gpu.py'
    args = [str(PYTHON), '-B', script, IMAGE, '--batch-size', str(c['batch'])]
    args += ['--threads', str(c['threads'])] if c['mode'] == 'cpu' else ['--mode', c['mode']]
    return args + ['--warmup', '20', '--iterations', '100']


def verify_csv(path, c_id, pilot=False):
    """Recompute from rounded raw seconds; tolerate CSV's 0.5 ns rounding."""
    c = config(c_id)
    with Path(path).open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['record_type', 'key', 'value']:
            raise ValueError('Unexpected CSV schema')
        rows = list(reader)
    meta, samples = {}, []
    for row in rows:
        if row['record_type'] == 'metadata':
            if row['key'] in meta:
                raise ValueError('Duplicate metadata')
            meta[row['key']] = row['value']
        elif row['record_type'] == 'sample':
            if int(row['key']) != len(samples) + 1:
                raise ValueError('Sample index mismatch')
            samples.append(float(row['value']))
        else:
            raise ValueError('Unknown CSV record')
    n, warmup = (3, 2) if pilot else (100, 20)
    expected = {'run_type': 'pilot' if pilot else 'full', 'batch_size': str(c['batch']),
                'measured_iterations': str(n), 'warmup_iterations': str(warmup),
                'dtype': 'float32', 'validation_result': 'PASS', 'image': IMAGE,
                'python_version': '3.13.2', 'torch_version': '2.7.1+cu126',
                'torchvision_version': '0.22.1+cu126'}
    if c['mode'] == 'cpu':
        expected.update(requested_threads=str(c['threads']), torch_num_threads=str(c['threads']),
                        torch_num_interop_threads='1', device='CPU', model_mode='eval/inference_mode',
                        consistency_rtol='0.0001', consistency_atol='1e-05',
                        reference_method='fresh subprocess, intra-op=1/inter-op=1, single-image logits',
                        validation_scope='single-image, pre-timing probe and final measured output')
        error_key = 'single_thread_max_abs_error'
    else:
        expected.update(mode=c['mode'], tf32_matmul='False', tf32_cudnn='False',
                        cuda_runtime='12.6', rtol='0.0001', atol='1e-05',
                        reference='fresh single-thread CPU subprocess',
                        validation_scope='pre-timing probe and final measured output')
        expected['timing_method'] = {
            'compute': 'CUDA events device interval',
            'wall': 'perf_counter synchronized resident forward; includes host dispatch and completion synchronization',
            'transfer': 'perf_counter synchronized H2D+forward+D2H'}[c['mode']]
        expected['transfer_policy'] = ('pageable CPU input, blocking H2D and D2H, output allocated each iteration'
                                       if c['mode'] == 'transfer' else 'none measured; GPU input resident')
        error_key = 'max_abs_error'
        if c['mode'] == 'wall':
            expected['wall_residency_validation'] = 'PASS: model/input/probe/final CUDA FP32; no transfers in forward'
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'CSV {key}: expected {value!r}, got {meta.get(key)!r}')
    if len(samples) != n or not all(math.isfinite(v) and v > 0 for v in samples):
        raise ValueError('Invalid sample count/latency')
    if not math.isfinite(float(meta[error_key])) or float(meta[error_key]) < 0:
        raise ValueError('Invalid numerical error record')
    stats = {'mean_s': statistics.mean(samples), 'median_s': statistics.median(samples),
             'stdev_s': statistics.stdev(samples), 'min_s': min(samples), 'max_s': max(samples),
             'throughput_images_s': c['batch'] * n / sum(samples)}
    for key, value in stats.items():
        if not math.isclose(float(meta[key]), value, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f'Summary mismatch: {key}')
    return {'metadata': meta, 'statistics': stats, 'samples': samples, 'sha256': digest(path)}


def reported_csv(log, before):
    """Use this child's stdout, never directory recency."""
    matches = re.findall(r'CSV[:=]\s*([^\r\n]+)', Path(log).read_text(encoding='utf-8'))
    if len(matches) != 1:
        raise ValueError('Child must report exactly one CSV')
    name = Path(matches[0].strip()).name
    if not re.fullmatch(r'(cpu|gpu)_[A-Za-z0-9_]+\.csv', name):
        raise ValueError('Invalid CSV path in child log')
    path = ROOT / 'results' / name
    if name in before or not path.is_file():
        raise ValueError('CSV missing or predates this attempt')
    return path


class Journal:
    """Append-only full snapshots, atomic rename to commit, previous-hash chain.

    Pending files remain evidence of a failed write; committed revisions are never
    replaced. No current.json pointer can lose an older attempt.
    """
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.files = sorted(self.directory.glob('manifest_*.json'))
        previous = None
        self.data = None
        for i, path in enumerate(self.files, 1):
            data = json.loads(path.read_text(encoding='utf-8'))
            if path.name != f'manifest_{i:06d}.json' or data['revision'] != i or data['previous_sha256'] != previous:
                raise ValueError('Manifest revision chain corrupted')
            previous, self.data = digest(path), data
        self.last_hash = previous

    def save(self, data):
        number = len(self.files) + 1
        value = {**data, 'revision': number, 'previous_sha256': self.last_hash, 'saved_at': now()}
        target = self.directory / f'manifest_{number:06d}.json'
        pending = self.directory / f'pending_{number:06d}_{time.time_ns()}.json'
        write_new(pending, value)
        # Windows rename refuses an existing destination. A runner-wide lock is held.
        if target.exists():
            raise FileExistsError(target)
        pending.rename(target)
        self.files.append(target)
        self.last_hash, self.data = digest(target), value


@contextmanager
def runner_lock(path=ROOT / '.m7_runner.lock'):
    if os.name != 'nt':
        raise RuntimeError('This runner currently supports Windows Native only')
    import msvcrt
    with Path(path).open('a+b') as f:
        f.seek(0, 2)
        if not f.tell():
            f.write(b'0')
            f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('Another experiment runner holds the workspace lock') from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def local_query(args):
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=20,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f'Exit {result.returncode}')
    return result.stdout.strip()


def snapshot():
    """Boundary-only read-only APIs. NA is explicit, never guessed."""
    value = {'timestamp': now(), 'scope': 'before/after process only; not per-inference telemetry',
             'cpu_temperature': {'value': None, 'reason': 'No approved reliable built-in sensor'},
             'platform': platform.platform()}
    class Power(ctypes.Structure):
        _fields_ = [('ac', ctypes.c_ubyte), ('flag', ctypes.c_ubyte), ('percent', ctypes.c_ubyte),
                    ('reserved', ctypes.c_ubyte), ('life', ctypes.c_ulong), ('full', ctypes.c_ulong)]
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ('total', 'available', 'page_total', 'page_available',
                                                  'virtual_total', 'virtual_available', 'extended')]
    try:
        power, memory = Power(), Memory()
        memory.length = ctypes.sizeof(memory)
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)):
            raise OSError('GetSystemPowerStatus failed')
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise OSError('GlobalMemoryStatusEx failed')
        value['ac_power'] = {0: 'battery', 1: 'connected'}.get(power.ac, 'unknown')
        value['ram'] = {'available_bytes': memory.available, 'total_visible_bytes': memory.total}
    except (AttributeError, OSError) as exc:
        value['ac_power'], value['ram'] = 'unknown', {'value': None, 'reason': str(exc)}
    system = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32'
    try:
        output = local_query([str(system / 'nvidia-smi.exe'),
                              '--query-gpu=name,driver_version,memory.free,memory.total,temperature.gpu,clocks.sm,utilization.gpu',
                              '--format=csv,noheader,nounits'])
        rows = list(csv.reader(output.splitlines()))
        if len(rows) != 1 or len(rows[0]) != 7:
            raise ValueError('Expected one primary GPU')
        keys = ('name', 'driver', 'free_MiB', 'total_MiB', 'temperature_C', 'sm_clock_MHz', 'utilization_percent')
        value['gpu'] = dict(zip(keys, (v.strip() for v in rows[0])))
        value['gpu']['memory_scope'] = 'total device memory; not PyTorch allocator'
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        value['gpu'] = {'value': None, 'reason': str(exc)}
    try:
        ps = system / 'WindowsPowerShell/v1.0/powershell.exe'
        output = local_query([str(ps), '-NoProfile', '-NonInteractive', '-Command',
                              'Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,LoadPercentage,CurrentClockSpeed | ConvertTo-Json -Compress'])
        value['cpu'] = json.loads(output)
        value['cpu_measurement_note'] = 'CIM provider snapshot: LoadPercentage recent provider interval; CurrentClockSpeed reported MHz, not per-core trace'
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        value['cpu'] = {'value': None, 'reason': str(exc)}
    return value


def environment():
    code = ('import json,os,platform,torch,torchvision; '
            'print(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,'
            'torchvision=torchvision.__version__,cuda=torch.version.cuda,platform=platform.platform(),'
            'logical=os.cpu_count(),available_logical=os.process_cpu_count(),cudnn=torch.backends.cudnn.version(),'
            'gpu=torch.cuda.get_device_name(0))))')
    result = json.loads(local_query([str(PYTHON), '-B', '-c', code]))
    for key, wanted in {'python': '3.13.2', 'torch': '2.7.1+cu126', 'torchvision': '0.22.1+cu126',
                        'cuda': '12.6', 'logical': 12, 'available_logical': 12,
                        'gpu': 'NVIDIA GeForce RTX 3050 Ti Laptop GPU'}.items():
        if result[key] != wanted:
            raise ValueError(f'Primary environment mismatch: {key}')
    return result


def fingerprints():
    return {name: digest(ROOT / name) for name in (*CODE, IMAGE, CHECKPOINT, 'm7_schedule.json')}


def verify_freeze():
    frozen = json.loads(FREEZE.read_text(encoding='utf-8'))
    if frozen['hashes'] != fingerprints():
        raise ValueError('Code/input/schedule differs from M7.2 freeze; review a new experiment version')
    return frozen


def estimate(row, attempts, schedule):
    previous = [a.get('cycle_duration_s', a['duration_s']) for a in attempts
                if a['status'] == 'success' and a['config'] == row['config']]
    base = schedule['estimated_process_seconds'][row['config']]
    if previous:
        return statistics.mean(previous)
    ratios = [a.get('cycle_duration_s', a['duration_s']) / schedule['estimated_process_seconds'][a['config']]
              for a in attempts if a['status'] == 'success']
    return base * (statistics.median(ratios) if ratios else 1.0)


def completed(attempts):
    return {(a['block'], a['position']) for a in attempts if a['status'] == 'success'}


def tracker(data, schedule, row=None, status='READY'):
    attempts = data['attempts']
    done = completed(attempts)
    pending = [r for r in schedule['runs'] if (r['block'], r['position']) not in done]
    eta = sum(estimate(r, attempts, schedule) for r in pending)
    elapsed = max(0, (datetime.now().astimezone() - datetime.fromisoformat(data['created_at'])).total_seconds())
    failed = sum(a['status'] in ('failed', 'interrupted') for a in attempts)
    current = f"B{row['block']}/3 {row['config']} {row.get('id', '')}" if row else '-'
    text = (f"M7 | {len(done)}/81 ({100*len(done)/81:.1f}%) | {current}\n"
            f"Elapsed incl. gaps: {elapsed:.0f}s | ETA estimate: {eta:.0f}s | "
            f"Successful {len(done)} | Failed attempts {failed} | Pending {len(pending)} | {status}")
    print(text, flush=True)
    return {'completed': len(done), 'pending': len(pending), 'failed': failed, 'eta_s': eta}


def validate_attempts(data, schedule):
    allowed = {(r['block'], r['position']): r['config'] for r in schedule['runs']}
    ids, csvs, successes = set(), set(), set()
    for index, a in enumerate(data['attempts'], 1):
        key = (a['block'], a['position'])
        if allowed.get(key) != a['config'] or a['id'] in ids or a['actual_position'] != index:
            raise ValueError('Manifest attempt identity/order mismatch')
        expected_id = f"{data['experiment_id']}-B{a['block']:02d}-P{a['position']:02d}-{a['config']}-A{a['attempt']:02d}"
        if a['id'] != expected_id or a['attempt'] not in (1, 2):
            raise ValueError('Invalid attempt ID')
        if a['command'] != command(a) or a['hashes'] != data['hashes']:
            raise ValueError('Attempt command/hash mismatch')
        ids.add(a['id'])
        if a['status'] == 'success':
            if key in successes or a['csv'] in csvs or a['exit_code'] != 0:
                raise ValueError('Duplicate successful run/CSV or invalid exit code')
            result = verify_csv(local(a['csv']), a['config'])
            if result['sha256'] != a['csv_sha256']:
                raise ValueError('Completed CSV changed')
            for path, sha in a.get('artifact_hashes', {}).items():
                if digest(local(path)) != sha:
                    raise ValueError('Attempt log/condition snapshot changed')
            successes.add(key)
            csvs.add(a['csv'])


def reconcile(a):
    """Only recorded exit 0 + this attempt's log/CSV may become success."""
    if a.get('exit_code') != 0:
        a.update(status='interrupted', error='Exit status not proven; CSV cannot be silently accepted')
        try:
            candidate = reported_csv(local(a['log']), a['csv_before'])
            a['unaccepted_csv'] = {'path': relative(candidate), 'sha256': digest(candidate)}
        except (OSError, ValueError):
            pass
        return False
    path = reported_csv(local(a['log']), a['csv_before'])
    result = verify_csv(path, a['config'])
    a.update(status='success', csv=relative(path), csv_sha256=result['sha256'],
             reconciliation={'time': now(), 'reason': 'Recorded exit 0; log and full CSV reverified'})
    artifacts = [a[k] for k in ('log', 'conditions_before', 'conditions_after') if k in a]
    a['artifact_hashes'] = {p: digest(local(p)) for p in artifacts}
    if 'conditions_after' not in a:
        a['conditions_after_unavailable'] = 'Interruption before post snapshot; not retrospectively reconstructed'
    return True


def pid_active(pid):
    if not pid:
        return False
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        # Invalid parameter means PID absent; access denied is conservatively active.
        return ctypes.get_last_error() != 87
    try:
        code = ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
            return True
        return code.value == 259
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def resume_check(data, schedule, hashes, env, conditions):
    if data['hashes'] != hashes or data['environment'] != env:
        raise ValueError('Resume code/data/environment mismatch')
    validate_attempts(data, schedule)
    baseline = data['initial_conditions']
    # Dynamic temperature/load/free memory are recorded, not required to be equal.
    if baseline.get('ac_power') != conditions.get('ac_power'):
        raise ValueError('AC power condition changed; review before resuming')
    for section, keys in [('cpu', ('Name', 'NumberOfCores', 'NumberOfLogicalProcessors')),
                          ('gpu', ('name', 'driver', 'total_MiB'))]:
        for key in keys:
            if baseline.get(section, {}).get(key) != conditions.get(section, {}).get(key):
                raise ValueError(f'Resume hardware/driver condition changed: {section}.{key}')
    if any(pid_active(a.get('pid')) for a in data['attempts'] if a['status'] in ('running', 'starting')):
        raise RuntimeError('Prior benchmark process may still be active; refusing resume')


def verify_primary_conditions(conditions):
    """Use available readings; explicitly unavailable sensors stay NA."""
    cpu = conditions.get('cpu', {})
    if cpu.get('Name') and ('Ryzen 5 5600H' not in cpu['Name'] or
                            cpu.get('NumberOfCores') != 6 or cpu.get('NumberOfLogicalProcessors') != 12):
        raise ValueError('Primary CPU differs from owner-confirmed machine')
    gpu = conditions.get('gpu', {})
    if gpu.get('driver') and (gpu['driver'] != '566.07' or gpu['total_MiB'] != '4096'):
        raise ValueError('Primary GPU driver/memory differs; review environment change')


def next_run(data, schedule):
    done = completed(data['attempts'])
    for block in (1, 2, 3):
        rows = [r for r in schedule['runs'] if r['block'] == block and (block, r['position']) not in done]
        if not rows:
            continue
        # Unresolved failure blocks all further execution, never an implicit retry.
        for row in rows:
            attempts = [a for a in data['attempts'] if (a['block'], a['position']) == (block, row['position'])]
            if attempts and not (len(attempts) == 1 and attempts[0].get('replacement_approved')):
                raise RuntimeError('Unresolved attempt requires review; no automatic retry')
        untouched = [r for r in rows if not any((a['block'], a['position']) == (block, r['position']) for a in data['attempts'])]
        return (untouched or rows)[0]  # Approved replacement only at end of original block.
    return None


def execute_one(data, journal, row, directory, schedule):
    cycle_start = time.perf_counter()
    attempt = 1 + sum((a['block'], a['position']) == (row['block'], row['position']) for a in data['attempts'])
    run_id = f"{data['experiment_id']}-B{row['block']:02d}-P{row['position']:02d}-{row['config']}-A{attempt:02d}"
    a = {**row, 'id': run_id, 'experiment_id': data['experiment_id'], 'machine_id': 'primary-01',
         'attempt': attempt, 'actual_position': len(data['attempts']) + 1, 'command': command(row),
         'status': 'starting', 'start': now(), 'end': None, 'duration_s': None, 'exit_code': None,
         'csv': None, 'csv_sha256': None, 'hashes': data['hashes'], 'error': None,
         'log': relative(directory / f'{run_id}.log'),
         'csv_before': sorted(p.name for p in (ROOT / 'results').glob('*.csv'))}
    pre = directory / f'{run_id}_before.json'
    post = directory / f'{run_id}_after.json'
    before_conditions = snapshot()
    initial_ac = data['initial_conditions'].get('ac_power')
    current_ac = before_conditions.get('ac_power')
    if initial_ac != current_ac:
        event_path = directory / f'power_stop_{uuid4().hex}.json'
        write_new(event_path, before_conditions)
        data.setdefault('power_events', []).append({
            'time': now(), 'before_snapshot': relative(event_path), 'expected_ac': initial_ac,
            'observed_ac': current_ac, 'next_run': run_id,
            'action': 'stopped before launch; owner review required',
        })
        journal.save(data)
        raise RuntimeError(f'AC power changed from {initial_ac} to {current_ac}; no next run launched')
    write_new(pre, before_conditions)
    a['conditions_before'] = relative(pre)
    data['attempts'].append(a)
    journal.save(data)
    tracker(data, schedule, a, 'RUNNING')
    started = time.perf_counter()
    child = None
    try:
        with local(a['log']).open('x', encoding='utf-8') as log:
            # Gate the fresh child until PID/journal persistence is finished. This
            # avoids journal writes overlapping any child's measured forward.
            a['launch_command'] = [str(PYTHON), '-B', 'run_experiment.py', '--internal-child', row['config']]
            child = subprocess.Popen(a['launch_command'], cwd=ROOT, stdin=subprocess.PIPE,
                                     stdout=log, stderr=subprocess.STDOUT, text=True)
            a.update(status='running', pid=child.pid)
            journal.save(data)
            child.stdin.write('AUTHORIZED_SCHEDULED_RUN\n')
            child.stdin.close()
            exit_code = child.wait()  # No polls, refresh loops, threads or monitoring.
        a.update(end=now(), duration_s=time.perf_counter() - started, exit_code=exit_code, status='exited')
        journal.save(data)  # Persist exit evidence before interpreting the CSV.
        write_new(post, snapshot())
        a['conditions_after'] = relative(post)
        if exit_code != 0:
            raise RuntimeError(f'Benchmark child exited {exit_code}; inspect its preserved log')
        if fingerprints() != data['hashes']:
            raise ValueError('Code/input/schedule changed during run')
        reconcile(a)
        a['cycle_duration_s'] = time.perf_counter() - cycle_start
        journal.save(data)
    except BaseException as exc:
        # On Ctrl+C, await the same child; do not kill it or start any other run.
        if child is not None and child.poll() is None:
            if child.stdin and not child.stdin.closed:
                child.stdin.close()
            print('Interrupted: waiting for current child to exit; no next run.', flush=True)
            observed_exit = child.wait()
            a['exit_code'] = observed_exit
        elif child is not None and a.get('exit_code') is None:
            a['exit_code'] = child.poll()
        a.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                 error=f'{type(exc).__name__}: {exc}', end=now(), duration_s=time.perf_counter() - started)
        journal.save(data)
        tracker(data, schedule, a, 'STOPPED; review required')
        raise
    # Presentation occurs after the committed success, outside the failure handler.
    # A terminal/KeyboardInterrupt error may stop the runner but cannot change data.
    tracker(data, schedule, a, 'SUCCESS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--dry-run', action='store_true')
    action.add_argument('--execute', action='store_true', help='Only after separate M7.3 approval')
    parser.add_argument('--experiment-id', default='primary-m7-v1')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--owner-approved', action='store_true')
    parser.add_argument('--confirm-no-active-benchmarks', action='store_true')
    parser.add_argument('--resume-note', default='')
    parser.add_argument('--replacement-for', help='One failed/interrupted attempt ID, verified external cause only')
    parser.add_argument('--external-interruption-evidence', default='')
    parser.add_argument('--internal-child', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.internal_child:
        # EOF (e.g. parent died before authorization) fails closed. No shell or
        # user-supplied script paths; only a validated frozen configuration.
        if sys.stdin.readline().strip() != 'AUTHORIZED_SCHEDULED_RUN':
            raise RuntimeError('Child launch gate was not authorized')
        approved = command({'config': args.internal_child})
        with runner_lock(ROOT / '.m7_child.lock'):
            sys.argv = approved[2:]
            runpy.run_path(str(ROOT / sys.argv[0]), run_name='__main__')
        return
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', args.experiment_id):
        parser.error('Use an anonymous experiment ID containing only letters, numbers, _ and -')
    schedule = read_schedule()
    frozen = verify_freeze()
    if not args.execute:
        for row in schedule['runs']:
            print(f"B{row['block']:02d} P{row['position']:02d} {row['config']}: {subprocess.list2cmdline(command(row))}")
        tracker({'attempts': [], 'created_at': now()}, schedule, status='DRY-RUN; no benchmark launched')
        return
    if not args.owner_approved or not args.confirm_no_active_benchmarks:
        parser.error('Execution requires separate approval and confirmation no other benchmark is active')
    if args.resume and not args.resume_note.strip():
        parser.error('Resume requires an owner-authorized interruption/resolution note')
    if args.replacement_for and (not args.resume or not args.external_interruption_evidence.strip()):
        parser.error('Replacement requires resume and verified external interruption evidence')
    with runner_lock():
        # A surviving child retains this second OS lock even if its parent died.
        with runner_lock(ROOT / '.m7_child.lock'):
            pass
        directory = ROOT / 'experiments' / args.experiment_id
        journal = Journal(directory)
        if bool(journal.data) != args.resume:
            raise ValueError('Existing experiment requires explicit --resume; new experiment cannot resume')
        env, conditions, hashes = environment(), snapshot(), fingerprints()
        if env != frozen['environment']:
            raise ValueError('Software/available hardware differs from tested M7.2 environment')
        verify_primary_conditions(conditions)
        if journal.data:
            data = journal.data
            resume_check(data, schedule, hashes, env, conditions)
            previous_end = data['attempts'][-1].get('end') if data['attempts'] else data['created_at']
            gap_from = previous_end or data['attempts'][-1]['start']
            data['resumes'].append({'time': now(), 'note': args.resume_note,
                                   'gap_since_last_end_or_start_s': (datetime.now().astimezone() - datetime.fromisoformat(gap_from)).total_seconds(),
                                   'previous_conditions': data['attempts'][-1].get('conditions_after', data['attempts'][-1].get('conditions_before')) if data['attempts'] else None,
                                   'current_conditions': conditions})
            for a in data['attempts']:
                if a['status'] in ('starting', 'running', 'exited') or (a['status'] == 'interrupted' and a.get('exit_code') == 0):
                    reconcile(a)
            if args.replacement_for:
                matches = [a for a in data['attempts'] if a['id'] == args.replacement_for]
                if len(matches) != 1 or matches[0]['status'] != 'interrupted' or matches[0]['attempt'] != 1:
                    raise ValueError('Replacement only for a verified external interrupted first attempt; other failures need review')
                if any(a['block'] > matches[0]['block'] for a in data['attempts']):
                    raise ValueError('Cannot replace after original block has been left')
                matches[0]['replacement_approved'] = {'time': now(), 'evidence': args.external_interruption_evidence}
            journal.save(data)
        else:
            data = {'schema': 1, 'experiment_id': args.experiment_id, 'machine_id': 'primary-01',
                    'created_at': now(), 'hashes': hashes, 'environment': env,
                    'initial_conditions': conditions, 'attempts': [], 'resumes': []}
            journal.save(data)
        validate_attempts(data, schedule)
        while (row := next_run(data, schedule)) is not None:
            if fingerprints() != hashes:
                raise ValueError('Frozen inputs changed before launch')
            execute_one(data, journal, row, directory, schedule)
        tracker(data, schedule, status='COMPLETE; pending technical review')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(f'STOP: {error}') from error
