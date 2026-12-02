"""Check plotted data against approved rows and selected official traces."""
from collections import defaultdict
from xml.etree import ElementTree

from visualize import HERE, ROOT, M81, M82, THREADS, rows, sha


def main():
    import json
    from PIL import Image

    out = HERE / 'review_final'
    runs = {(r['config'], int(r['block'])): r for r in rows(M81/'per_run_statistics.csv')}
    configs = {r['config']: r for r in rows(M81/'per_configuration_summary.csv')}
    scaling = {(int(r['batch']), int(r['threads'])): r for r in rows(M82/'cpu_scaling_summary.csv')}
    gpu = {(int(r['batch']), int(r['cpu_threads'])): r for r in rows(M82/'gpu_speedup_summary.csv')}
    residuals = {(int(r['batch']), r['fit'], int(r['threads'])): r for r in rows(M82/'amdahl_residuals.csv')}
    fits = {(int(r['batch']), r['fit']): float(r['effective_f']) for r in rows(M82/'amdahl_fit.csv')}
    counts = {'cpu_latency_threads':72, 'cpu_gpu_throughput':108, 'cpu_speedup_ideal':90,
              'cpu_thread_efficiency':90, 'gpu_wall_speedup':72, 'gpu_timing_boundaries':36,
              'amdahl_fits_residuals':3*(101+121+221+24+2+12), 'trace_cpu_6t_batch1':573,
              'trace_cpu_12t_batch32':573, 'trace_gpu_batch1_timing_modes':1719}
    trace_count = 0
    for name, count in counts.items():
        points = rows(out/f'{name}.csv')
        assert len(points) == count, name
        svg = ElementTree.parse(out/f'{name}.svg').getroot()
        with Image.open(out/f'{name}.png') as image:
            assert image.size == (2*int(svg.attrib['width']), 2*int(svg.attrib['height']))
            image.verify()
        if name.startswith('trace'):
            panels = defaultdict(dict)
            for p in points:
                panels[p['panel']][p['series'], int(p['x'])] = float(p['y'])
            for panel, data in panels.items():
                label, block = panel.split(' / Blok ')
                config = {'trace_cpu_6t_batch1':'C6b1', 'trace_cpu_12t_batch32':'C12b32'}.get(name)
                config = config or {'Event':'Eb1','Wall resident':'Wb1','Transfer inklusif':'Tb1'}[label]
                run = runs[config,int(block)]
                source = ROOT/run['csv']
                assert sha(source) == run['csv_sha256']
                raw = [float(r['value'])*1000 for r in rows(source) if r['record_type']=='sample']
                assert len(data)==191 and len(raw)==100
                for i, v in enumerate(raw,1):
                    assert data['Raw',i] == v
                    if i>=10:
                        ordered = sorted(raw[i-10:i])
                        assert data['Median trailing 10',i] == (ordered[4]+ordered[5])/2
                trace_count += len(raw)
            continue
        for p in points:
            batch=int(p['panel'].split()[1])
            series, x, y=p['series'],float(p['x']),float(p['y'])
            block = int(series[-1]) if series.startswith('Blok ') else None
            thread=int(x)
            if name=='amdahl_fits_residuals':
                if series=='Nol':
                    expected=0
                elif '/ residual' in p['panel']:
                    expected=float(residuals[batch,series.split()[0],thread]['residual_measured_minus_predicted'])
                elif series in ('primary','Primer di luar fit','sensitivity'):
                    f=fits[batch,'sensitivity' if series=='sensitivity' else 'primary']
                    expected=1/(f+(1-f)/x)
                else:
                    expected=float(scaling[batch,thread][f'block{block}_ratio' if block else 'geometric_mean_ratio'])
            elif name in ('cpu_speedup_ideal','cpu_thread_efficiency','gpu_wall_speedup'):
                table=gpu if name=='gpu_wall_speedup' else scaling
                efficiency=name=='cpu_thread_efficiency'
                key=(f'block{block}_efficiency_percent' if block else 'geometric_mean_efficiency_percent') if efficiency else (f'block{block}_ratio' if block else 'geometric_mean_ratio')
                expected=(100 if efficiency else thread) if series=='Ideal' else float(table[batch,thread][key])
            else:
                throughput=name=='cpu_gpu_throughput'
                prefix=([f'C{i}' for i in THREADS]+list('EWT'))[thread-1] if throughput else ('EWT'[thread-1] if name=='gpu_timing_boundaries' else f'C{thread}')
                config=f'{prefix}b{batch}'
                key=('throughput_images_s' if throughput else 'mean_ms') if block else ('pooled_throughput_images_s' if throughput else 'mean_of_run_means_ms')
                expected=float((runs[config,block] if block else configs[config])[key])
            assert y==expected,(name,p)
    assert trace_count==1500
    assert len(json.loads((out/'trace_sources.json').read_text()))==15
    print('PASS: 10 SVG XML and 10 PNG geometry checks. All 10 chart CSVs match approved sources.')
    print('PASS: 1,500 raw points and 1,365 trailing median points match 15 official trace CSVs.')


if __name__=='__main__':
    main()
