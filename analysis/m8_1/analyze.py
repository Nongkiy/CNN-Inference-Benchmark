"""Independent M8.1 audit and descriptive statistics; standard library only."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FREEZE_HASH = '61941230b3110da00a61ea8a642bc137d1a15a09be9c46836b033222fb83dd2d'
FINAL = 'experiments/primary-m7-v1/manifest_000325.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def local(name):
    p = (ROOT / name).resolve()
    require(p.is_relative_to(ROOT), 'Path outside workspace')
    return p


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def run_stats(samples, batch):
    require(len(samples) >= 10 and all(math.isfinite(x) and x > 0 for x in samples), 'Invalid latency samples')
    mean, sd = st.mean(samples), st.stdev(samples)
    first, last = st.mean(samples[:10]), st.mean(samples[-10:])
    return dict(sample_count=len(samples), total_time_s=math.fsum(samples),
                mean_ms=1000*mean, median_ms=1000*st.median(samples), sample_sd_ms=1000*sd,
                min_ms=1000*min(samples), max_ms=1000*max(samples), cv_percent=100*sd/mean,
                throughput_images_s=batch*len(samples)/math.fsum(samples),
                first10_mean_ms=1000*first, last10_mean_ms=1000*last,
                drift_percent=100*(last/first-1))


def aggregate(rows):
    rows = sorted(rows, key=lambda r: r['block'])
    require([r['block'] for r in rows] == [1, 2, 3], 'Need three independent blocks')
    means = [r['mean_ms'] for r in rows]
    avg, sd = st.mean(means), st.stdev(means)
    return dict(config=rows[0]['config'], mode=rows[0]['mode'], threads=rows[0]['threads'],
                batch=rows[0]['batch'], independent_runs=3,
                block1_mean_ms=means[0], block2_mean_ms=means[1], block3_mean_ms=means[2],
                mean_of_run_means_ms=avg, between_run_sample_sd_ms=sd,
                between_run_cv_percent=100*sd/avg, min_run_mean_ms=min(means),
                max_run_mean_ms=max(means), range_run_means_ms=max(means)-min(means),
                median_of_three_run_medians_ms=st.median(r['median_ms'] for r in rows),
                pooled_throughput_images_s=sum(r['batch']*r['sample_count'] for r in rows)/math.fsum(r['total_time_s'] for r in rows))


def parse_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == ['record_type', 'key', 'value'], 'CSV schema')
        meta, samples = {}, []
        for row in reader:
            if row['record_type'] == 'metadata':
                require(row['key'] not in meta, 'Duplicate metadata')
                meta[row['key']] = row['value']
            else:
                require(row['record_type'] == 'sample' and int(row['key']) == len(samples)+1, 'Invalid sample index/type')
                samples.append(float(row['value']))
    require(len(samples) == 100, 'Expected 100 samples')
    return meta, samples


def audit():
    require(sha(ROOT/'m7_freeze.json') == FREEZE_HASH, 'Approved freeze mismatch')
    freeze = read_json(ROOT/'m7_freeze.json')
    for name, expected in freeze['hashes'].items():
        require(sha(local(name)) == expected, f'Frozen file changed: {name}')
    schedule = read_json(ROOT/'m7_schedule.json')['runs']
    directory = local(FINAL).parent
    paths = sorted(directory.glob('manifest_*.json'))
    require(len(paths) == 325 and paths[-1] == local(FINAL), 'Manifest set differs')
    previous = None
    for index, p in enumerate(paths, 1):
        value = read_json(p)
        require(p.name == f'manifest_{index:06d}.json' and value['revision'] == index and value['previous_sha256'] == previous, 'Manifest chain broken')
        previous = sha(p)
    final = read_json(local(FINAL))
    require(final['experiment_id'] == 'primary-m7-v1' and final['machine_id'] == 'primary-01', 'Dataset identity')
    require(final['hashes'] == freeze['hashes'] and final['environment'] == freeze['environment'], 'Frozen environment differs')
    require(not final['resumes'] and not final.get('power_events'), 'Unexpected recovery history')
    attempts = final['attempts']
    require(len(attempts) == 81 and len({a['id'] for a in attempts}) == 81, 'Attempt count/IDs')
    require([(a['block'], a['position'], a['config']) for a in attempts] == [(s['block'], s['position'], s['config']) for s in schedule], 'Schedule/order mismatch')
    official = [a['csv'] for a in attempts]
    require(len(set(official)) == 81 and all(local(p).parent == ROOT/'results' for p in official), 'Dataset membership')
    historical = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT/'results').glob('*.csv') if p.relative_to(ROOT).as_posix() not in official)
    require(len(historical) == 55, 'Expected 55 excluded historical CSVs')
    rows, conditions = [], []
    for index, a in enumerate(attempts, 1):
        require(a['status'] == 'success' and a['exit_code'] == 0 and a['attempt'] == 1 and a['actual_position'] == index and a['hashes'] == freeze['hashes'], 'Attempt status/configuration')
        require(sha(local(a['csv'])) == a['csv_sha256'], 'CSV hash mismatch')
        require(a['id'] == f"primary-m7-v1-B{a['block']:02d}-P{a['position']:02d}-{a['config']}-A01", 'Run ID')
        for name, expected in a['artifact_hashes'].items():
            require(sha(local(name)) == expected, 'Log/snapshot hash mismatch')
        for key in ('log', 'conditions_before', 'conditions_after'):
            require(a[key] in a['artifact_hashes'], 'Missing artifact hash')
        for key in ('conditions_before', 'conditions_after'):
            c = read_json(local(a[key]))
            require(c['ac_power'] == 'connected' and c['gpu']['driver'] == '566.07' and c['gpu']['total_MiB'] == '4096' and c['gpu']['name'] == freeze['environment']['gpu'], 'Boundary conditions differ')
            conditions.append(c)
        m, samples = parse_csv(local(a['csv']))
        match = re.fullmatch(r'(C(1|2|4|6|8|12)|[EWT])b(1|8|32)', a['config'])
        require(match is not None, 'Unknown configuration')
        batch = int(match[3]); threads = int(match[2]) if match[2] else 0
        mode = 'cpu' if threads else dict(E='compute', W='wall', T='transfer')[a['config'][0]]
        args = ['-B', 'benchmark_cpu.py' if threads else 'benchmark_gpu.py', 'images/testing picture.jpeg', '--batch-size', str(batch)]
        args += ['--threads', str(threads)] if threads else ['--mode', mode]
        require(a['command'][1:] == args + ['--warmup','20','--iterations','100'], 'Command arguments differ')
        expected = dict(run_type='full', batch_size=str(batch), warmup_iterations='20', measured_iterations='100',
                        dtype='float32', validation_result='PASS', image='images/testing picture.jpeg',
                        python_version='3.13.2', torch_version='2.7.1+cu126', torchvision_version='0.22.1+cu126',
                        platform=freeze['environment']['platform'])
        if threads:
            expected.update(requested_threads=str(threads), torch_num_threads=str(threads), torch_num_interop_threads='1',
                            device='CPU', model_mode='eval/inference_mode', consistency_rtol='0.0001', consistency_atol='1e-05',
                            reference_method='fresh subprocess, intra-op=1/inter-op=1, single-image logits',
                            validation_scope='single-image, pre-timing probe and final measured output')
        else:
            expected.update(mode=mode, tf32_matmul='False', tf32_cudnn='False', cuda_runtime='12.6',
                            rtol='0.0001', atol='1e-05', reference='fresh single-thread CPU subprocess',
                            validation_scope='pre-timing probe and final measured output')
            expected['timing_method'] = {'compute':'CUDA events device interval', 'wall':'perf_counter synchronized resident forward; includes host dispatch and completion synchronization','transfer':'perf_counter synchronized H2D+forward+D2H'}[mode]
            expected['transfer_policy'] = ('pageable CPU input, blocking H2D and D2H, output allocated each iteration' if mode == 'transfer' else 'none measured; GPU input resident')
            if mode == 'wall':
                expected['wall_residency_validation'] = 'PASS: model/input/probe/final CUDA FP32; no transfers in forward'
        require(all(m.get(k) == v for k,v in expected.items()), f'Metadata discrepancy: {a["id"]}')
        error = float(m['single_thread_max_abs_error' if threads else 'max_abs_error'])
        require(math.isfinite(error) and error >= 0, 'Invalid recorded numerical error')
        stats = run_stats(samples, batch)
        for stored, derived in [('mean_s','mean_ms'),('median_s','median_ms'),('stdev_s','sample_sd_ms'),('min_s','min_ms'),('max_s','max_ms'),('throughput_images_s','throughput_images_s')]:
            value = stats[derived] / (1 if stored == 'throughput_images_s' else 1000)
            require(math.isclose(float(m[stored]), value, rel_tol=1e-6, abs_tol=1e-9), 'Stored statistics disagree')
        rows.append(dict(run_id=a['id'], block=a['block'], position=a['position'], config=a['config'],
                         mode=mode, threads=threads, batch=batch, csv=a['csv'], csv_sha256=a['csv_sha256'], **stats))
    groups = defaultdict(list)
    for r in rows: groups[r['config']].append(r)
    require(len(groups) == 27, 'Configuration count')
    summaries = [aggregate(groups[c]) for c in sorted(groups)]
    report = dict(status='PASS', final_manifest=FINAL, final_manifest_sha256=sha(local(FINAL)),
                  freeze_sha256=FREEZE_HASH, manifest_revisions=325, successful_runs=81, measured_samples=8100,
                  recorded_warmup_iterations=1620, independent_runs_per_config=3, excluded_historical_csvs=historical,
                  synthetic_fixtures_used=0, samples_excluded=0, conditions_checked=162,
                  numerical_validation='Recorded probe/final PASS verified; logits not archived, no new inference',
                  input_hashes={**freeze['hashes'], **{a['csv']:a['csv_sha256'] for a in attempts}},
                  excluded_historical_hashes={p:sha(local(p)) for p in historical},
                  formulas='sample SD ddof=1; CV=100*SD/mean; drift=100*(last10/first10-1); throughput=images/sum(seconds)',
                  summary_comparison_tolerance=dict(rel_tol=1e-6, abs_tol=1e-9),
                  limitations=['Boundary snapshots are not continuous telemetry', 'One repeated real image, one primary laptop', 'n=3 independent runs, not 300 independent iterations', 'Warmups recorded in metadata, not latency samples'])
    return rows, summaries, report


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def assessment(rows, summaries):
    selected = [r for r in rows if r['config'] in ('C6b1','C8b1','C12b1','C8b32','C12b32','Eb1','Wb1','Tb1')]
    lines = ['# Kajian variasi M8.1', '', 'Mean adalah endpoint primer; median pendukung. Satuan latensi ms. CV dan drift dalam persen.',
             'Seluruh sampel dipertahankan. Tiga run adalah unit replikasi. Tidak ada klaim sebab atau signifikansi dari n=3.', '',
             '| Config | Blok | Mean | Median | SD dalam run | Min | Max | CV | Mean 10 awal | Mean 10 akhir | Drift |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in selected:
        lines.append('| '+r['config']+' | '+str(r['block'])+' | '+' | '.join(f'{r[k]:.6f}' for k in ('mean_ms','median_ms','sample_sd_ms','min_ms','max_ms','cv_percent','first10_mean_ms','last10_mean_ms','drift_percent'))+' |')
    by = {s['config']:s for s in summaries}
    target = next(r for r in rows if r['config']=='C6b1' and r['block']==2)
    lines += ['', '## Temuan terukur', '',
              f"C6b1 blok 2: mean {target['mean_ms']:.3f} ms, median {target['median_ms']:.3f} ms, maksimum {target['max_ms']:.3f} ms; CV dalam run {target['cv_percent']:.3f}%. SD antar-run C6b1 {by['C6b1']['between_run_sample_sd_ms']:.3f} ms dan CV antar-run {by['C6b1']['between_run_cv_percent']:.3f}% adalah ukuran berbeda.",
              f"Batch 1: mean agregat 8 thread {by['C8b1']['mean_of_run_means_ms']:.3f} ms dan 12 thread {by['C12b1']['mean_of_run_means_ms']:.3f} ms. Di setiap blok, 12 thread memiliki mean lebih tinggi. Batch 32: 8 thread {by['C8b32']['mean_of_run_means_ms']:.3f} ms dan 12 thread {by['C12b32']['mean_of_run_means_ms']:.3f} ms; pada ketiga blok 12 thread sedikit lebih rendah. Polanya bergantung batch; tidak diasumsikan kenaikan thread selalu menurunkan latensi.",
              'C12b32 drift blok 1/2/3: '+', '.join(f"{r['drift_percent']:+.3f}%" for r in rows if r['config']=='C12b32')+'. Arah perubahan tidak seragam.',
              'GPU batch 1: CV dalam run Event '+', '.join(f"{r['cv_percent']:.3f}%" for r in rows if r['config']=='Eb1')+'; wall '+', '.join(f"{r['cv_percent']:.3f}%" for r in rows if r['config']=='Wb1')+'; transfer '+', '.join(f"{r['cv_percent']:.3f}%" for r in rows if r['config']=='Tb1')+'. Transfer blok 3 memiliki ekor lambat besar; mean dan median berbeda seperti tercantum pada tabel.']
    lines += ['', '## Penilaian teknik', '',
              'CV besar C6b1 blok 2 dan perbedaan mean/median menunjukkan ekor distribusi yang perlu dilaporkan, tanpa membuang observasi lambat.',
              'C8b1 dan C12b1 serta C8b32 dan C12b32 ditampilkan per blok untuk melihat urutan latensi; tidak dihitung speedup atau efisiensi pada M8.1.',
              'Drift C12b32 adalah perbandingan dua ujung run, bukan uji stasioneritas. GPU Event, wall dan transfer tetap tiga definisi metrik yang berbeda; selisihnya bukan pengukuran biaya transfer murni.',
              'Snapshot sebelum/sesudah tidak cukup untuk menyimpulkan throttling, penjadwalan, clock saat inferensi, atau aktivitas latar. Sensor CPU tidak tersedia pada eksperimen.',
              'Tidak ada pertentangan material dengan metode mentor: bobot run setara, SD antar-run dipisahkan, dan n=3 dipertahankan. Mean primer sensitif terhadap ekor lambat; median pendukung tidak menggantikannya.',
              'Rekomendasi: terima sebagai analisis deskriptif untuk review. Inferensi kausal, generalisasi perangkat, speedup, Amdahl dan visualisasi akhir berada di luar M8.1.']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'outputs')
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(HERE) and not output.exists(), 'Use a new output directory under analysis/m8_1; existing outputs preserved')
    rows, summaries, report = audit()  # Gate: no derived statistics emitted before integrity passes.
    output.mkdir(parents=True)
    write_csv(output/'per_run_statistics.csv', rows)
    write_csv(output/'per_configuration_summary.csv', summaries)
    (output/'dataset_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    (output/'variability_assessment.md').write_text(assessment(rows,summaries),encoding='utf-8')
    inventory = {p.name:sha(p) for p in sorted(output.iterdir())}
    inventory['analysis/m8_1/analyze.py'] = sha(Path(__file__))
    inventory['analysis/m8_1/test_analysis.py'] = sha(HERE/'test_analysis.py')
    (output/'artifact_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n',encoding='utf-8')
    print(f'PASS: 81 runs, 27 configurations, 8100 samples; outputs: {output}')


if __name__ == '__main__':
    main()
