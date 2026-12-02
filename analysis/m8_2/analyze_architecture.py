"""M8.2: paired architectural comparisons and bounded descriptive Amdahl fit."""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
SOURCE=ROOT/'analysis/m8_1/final'
THREADS=(1,2,4,6,8,12)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify_inputs():
    inventory=json.loads((SOURCE/'artifact_inventory.json').read_text())
    for name,h in inventory.items():
        p=ROOT/name if name.startswith('analysis/') else SOURCE/name
        if sha(p)!=h: raise ValueError(f'Approved M8.1 input hash mismatch: {name}')
    return inventory


def geometric(values):
    if not values or not all(math.isfinite(v) and v>0 for v in values):
        raise ValueError('Geometric mean needs positive finite ratios')
    return math.exp(st.mean(math.log(v) for v in values))


def paired(base, target):
    if len(base)!=3 or len(target)!=3: raise ValueError('Exactly three matched blocks required')
    if not all(math.isfinite(v) and v>0 for v in base+target): raise ValueError('Invalid mean latency')
    return [a/b for a,b in zip(base,target)]


def amdahl(p,f):
    return 1/(f+(1-f)/p)


def fit(points):
    """Global grid 0.0001, then golden-section refinement of every grid minimum.

    Include endpoints explicitly. Resolution in f <=1e-12; refine all local
    candidates, avoiding an unsupported assumption of global unimodality.
    """
    if not points or any(p<1 or not math.isfinite(y) or y<=0 for p,y in points):
        raise ValueError('Invalid fit data')
    def loss(f): return math.fsum((y-amdahl(p,f))**2 for p,y in points)
    n=10000
    values=[loss(i/n) for i in range(n+1)]
    candidates=[(values[0],0.0),(values[-1],1.0)]
    ratio=(math.sqrt(5)-1)/2
    for i in range(1,n):
        if values[i]<=values[i-1] and values[i]<=values[i+1]:
            lo,hi=(i-1)/n,(i+1)/n
            while hi-lo>1e-12:
                a=hi-ratio*(hi-lo); b=lo+ratio*(hi-lo)
                if loss(a)<loss(b): hi=b
                else: lo=a
            f=(lo+hi)/2
            candidates.append((loss(f),f))
    sse,f=min(candidates)
    return dict(effective_f=f,sse=sse,rmse=math.sqrt(sse/len(points)),boundary=f in (0.0,1.0))


def summarize_ratios(values):
    return dict(block1_ratio=values[0],block2_ratio=values[1],block3_ratio=values[2],
                geometric_mean_ratio=geometric(values),min_ratio=min(values),max_ratio=max(values),
                range_ratio=max(values)-min(values))


def write_csv(path,rows):
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def calculate():
    verify_inputs()
    with (SOURCE/'per_run_statistics.csv').open(encoding='utf-8',newline='') as f: runs=list(csv.DictReader(f))
    with (SOURCE/'per_configuration_summary.csv').open(encoding='utf-8',newline='') as f: configs=list(csv.DictReader(f))
    lookup={(int(r['block']),r['config']):r for r in runs}
    if len(runs)!=81 or len(lookup)!=81 or len(configs)!=27: raise ValueError('Dataset size/uniqueness')
    def means(c): return [float(lookup[k,c]['mean_ms']) for k in (1,2,3)]
    cpu=[]; scaling=[]; gpu=[]; gpu_summary=[]; residuals=[]; fits=[]; sensitivity=[]
    for b in (1,8,32):
        baseline=means(f'C1b{b}'); speedups={}
        for p in THREADS:
            target=means(f'C{p}b{b}'); values=paired(baseline,target); speedups[p]=geometric(values)
            for k,s in enumerate(values,1):
                cpu.append(dict(batch=b,threads=p,block=k,baseline_run=lookup[k,f'C1b{b}']['run_id'],
                                target_run=lookup[k,f'C{p}b{b}']['run_id'],baseline_mean_ms=baseline[k-1],target_mean_ms=target[k-1],
                                speedup=s,ideal_linear_speedup=p,efficiency_fraction=s/p,efficiency_percent=100*s/p))
            e=[v/p for v in values]
            scaling.append(dict(batch=b,threads=p,**summarize_ratios(values),ideal_linear_speedup=p,
                                geometric_mean_efficiency_fraction=geometric(e),geometric_mean_efficiency_percent=100*geometric(e),
                                block1_efficiency_fraction=e[0],block2_efficiency_fraction=e[1],block3_efficiency_fraction=e[2],
                                block1_efficiency_percent=100*e[0],block2_efficiency_percent=100*e[1],block3_efficiency_percent=100*e[2]))
        if speedups[1]!=1: raise ValueError('Single-thread baseline not 1')
        wall=means(f'Wb{b}')
        for p in THREADS:
            source=means(f'C{p}b{b}'); ratios=paired(source,wall)
            for k,value in enumerate(ratios,1):
                gpu.append(dict(batch=b,cpu_threads=p,block=k,cpu_run=lookup[k,f'C{p}b{b}']['run_id'],
                                gpu_wall_run=lookup[k,f'Wb{b}']['run_id'],cpu_mean_ms=source[k-1],gpu_wall_mean_ms=wall[k-1],
                                cpu_over_gpu_wall_ratio=value,comparison='primary' if p==1 else 'supplementary'))
            gpu_summary.append(dict(batch=b,cpu_threads=p,comparison='primary' if p==1 else 'supplementary',**summarize_ratios(ratios)))
        local_fits=[]
        for name,ps in [('primary',(1,2,4,6)),('sensitivity',THREADS)]:
            fitted=fit([(p,speedups[p]) for p in ps]);local_fits.append(fitted)
            fits.append(dict(batch=b,fit=name,threads=';'.join(map(str,ps)),**fitted))
            for p in THREADS:
                prediction=amdahl(p,fitted['effective_f'])
                residuals.append(dict(batch=b,fit=name,threads=p,in_fit=p in ps,measured_geometric_speedup=speedups[p],
                                      predicted_speedup=prediction,residual_measured_minus_predicted=speedups[p]-prediction))
        sensitivity.append(dict(batch=b,primary_f=local_fits[0]['effective_f'],sensitivity_f=local_fits[1]['effective_f'],
                                delta_f=local_fits[1]['effective_f']-local_fits[0]['effective_f'],primary_rmse=local_fits[0]['rmse'],sensitivity_rmse=local_fits[1]['rmse']))
    metrics=[{k:r[k] for k in ('config','mode','batch','block1_mean_ms','block2_mean_ms','block3_mean_ms','mean_of_run_means_ms','pooled_throughput_images_s')} for r in configs if r['mode']!='cpu']
    return {'cpu_paired_speedup_efficiency.csv':cpu,'cpu_scaling_summary.csv':scaling,
            'gpu_paired_speedup.csv':gpu,'gpu_speedup_summary.csv':gpu_summary,'gpu_timing_metrics.csv':metrics,
            'amdahl_fit.csv':fits,'amdahl_residuals.csv':residuals,'amdahl_sensitivity.csv':sensitivity}


def interpretation(tables):
    lines=['# Interpretasi arsitektur M8.2','',
           'Dataset primary-m7-v1; mean latency primer, n=3 proses/blok per konfigurasi. Semua rasio dipasangkan per batch dan blok; agregasi geometric mean. Tidak ada klaim signifikansi dari 300 iterasi.', '',
           '## CPU scaling', '', '| Batch | Threads | Geometric speedup | Ideal | Efisiensi % | Rentang speedup |', '|---|---:|---:|---:|---:|---|']
    for r in tables['cpu_scaling_summary.csv']:
        lines.append(f"| {r['batch']} | {r['threads']} | {r['geometric_mean_ratio']:.6f} | {r['threads']} | {r['geometric_mean_efficiency_percent']:.3f} | {r['min_ratio']:.6f}–{r['max_ratio']:.6f} |")
    lines+=['','## GPU resident wall-clock primer','','| Batch | CPU threads | Geometric CPU/W | Rentang |','|---|---:|---:|---|']
    for r in tables['gpu_speedup_summary.csv']:
        lines.append(f"| {r['batch']} | {r['cpu_threads']} | {r['geometric_mean_ratio']:.6f} | {r['min_ratio']:.6f}–{r['max_ratio']:.6f} |")
    lines+=['','## Amdahl deskriptif','','| Batch | Fit | Effective f | RMSE speedup | Boundary |','|---|---|---:|---:|---|']
    for r in tables['amdahl_fit.csv']:
        lines.append(f"| {r['batch']} | {r['fit']} | {r['effective_f']:.9f} | {r['rmse']:.6f} | {r['boundary']} |")
    lines+=['','## Penilaian dan batas interpretasi','',
            'CPU 1 thread memberi baseline 1; seluruh efisiensi terkonfigurasi di tabel memakai S/p, bukan pengukuran utilisasi, occupancy, atau energi. Latensi membaik dengan beberapa thread tetapi tidak mengikuti ideal linear. Urutan 8 versus 12 thread bergantung batch; bandingkan ketiga nilai berpasangan pada CSV, tanpa menyamakan configured thread dengan core khusus.',
            'Mesin memiliki enam core fisik dan 12 logical. Wilayah 8/12 thread dapat melibatkan SMT dan resource bersama; angka ini hanya konteks arsitektur. Tidak ada bukti telemetry yang mengisolasi SMT, cache, bandwidth, penjadwalan, sinkronisasi atau panas sebagai penyebab observasi tertentu.',
            'C6b1 blok 2 memuat CV dalam run 63,936% dan mean lebih tinggi; numerator baseline tetap blok yang sama sehingga paired speedup dipengaruhi run tersebut. Semua tiga rasio ditampilkan dan tidak ada penghapusan atau penggantian median untuk menghindari variasi.',
            'CPU timer mengukur forward sinkron pada input siap CPU. W mengukur forward pada model/input GPU resident, termasuk host dispatch dan synchronization selesai. E mengukur interval event stream, dapat memuat idle gaps; T mengukur H2D+forward+D2H blocking dari input host pageable. GPU W adalah pembanding primer; E dan T hanya metrik tersendiri. T−W bukan biaya transfer murni. Tidak ada efisiensi GPU dari CUDA core count.',
            'Amdahl: f efektif [0,1], SSE unweighted pada speedup geometric primary p=1/2/4/6. Grid 0,0001, refinement golden section setiap minimum lokal sampai bracket <=1e-12, endpoint eksplisit; resolusi numerik bukan presisi ilmiah. Sensitivity menambah 8/12. RMSE dihitung pada titik yang masuk fit masing-masing, sehingga basis primary/sensitivity berbeda. Residual semua titik tersedia, dengan in_fit terlabel. f bukan pengukuran bagian serial ResNet-18 dan model bukan prediktor hardware eksak.',
            'Tidak ada sengketa material dengan metode yang disetujui. Batas utama: n=3, satu laptop dan foto berulang, variasi dalam/antar-run, urutan hanya seimbang per sepertiga, dan snapshot boundary tidak kontinu. Hipotesis overhead/shared resource memerlukan pengukuran baru untuk atribusi, yang tidak termasuk tugas ini. Rekomendasi: approve analisis M8.2 untuk review dengan batas tersebut; M8.3/M9 menunggu izin.']
    cpu=tables['cpu_paired_speedup_efficiency.csv']
    lines+=['','## 8 versus 12 thread pada tiap blok','','Delta = mean 12-thread dikurangi mean 8-thread; positif berarti 12-thread lebih lambat.','',
            '| Batch | Blok | Mean 8 ms | Mean 12 ms | Delta ms |','|---|---:|---:|---:|---:|']
    for b in (1,8,32):
        for k in (1,2,3):
            a=next(r['target_mean_ms'] for r in cpu if r['batch']==b and r['block']==k and r['threads']==8)
            z=next(r['target_mean_ms'] for r in cpu if r['batch']==b and r['block']==k and r['threads']==12)
            lines.append(f'| {b} | {k} | {a:.6f} | {z:.6f} | {z-a:+.6f} |')
    lines+=['','Batch 1: 12 thread lebih lambat di ketiga blok. Batch 8: arah berbeda antarblok. Batch 32: 12 thread sedikit lebih cepat di ketiga blok, tetapi efisiensi S/p lebih rendah daripada 8 thread. Tiga replikasi tidak membuktikan signifikansi statistik.',
            'Efisiensi turun saat p bertambah pada ringkasan ini; tambahan thread memberi perbaikan waktu yang lebih kecil daripada ideal. Batch lebih besar meningkatkan kerja per forward; speedup CPU dan GPU primer lebih tinggi pada batch besar, sementara latensi satu batch juga meningkat. Ini pola pengamatan, bukan isolasi mekanisme hardware.', '',
            '## GPU timing supplementary','', '| Mode | Batch | Mean tiga run ms | Pooled gambar/s |','|---|---:|---:|---:|']
    for r in tables['gpu_timing_metrics.csv']:
        lines.append(f"| {r['mode']} | {r['batch']} | {float(r['mean_of_run_means_ms']):.6f} | {float(r['pooled_throughput_images_s']):.6f} |")
    c6=[r for r in cpu if r['batch']==1 and r['threads']==6]
    lines+=['','C6b1 speedup blok 1/2/3 = '+', '.join(f"{r['speedup']:.6f}" for r in c6)+'. Blok 2 memiliki denominator mean yang lebih besar dan speedup lebih rendah; hal ini turut mempengaruhi geometric mean dan fit batch 1.',
            'Tidak ada solusi f di boundary untuk data ini. Perubahan f pada sensitivity tercantum di amdahl_sensitivity.csv. Residual primary pada 8/12 adalah prediksi di luar subset fit, bukan residual yang diminimalkan pada primary. Nonmonotonisitas terukur tidak dapat direpresentasikan tepat oleh kurva Amdahl yang monoton.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE/'final');args=p.parse_args()
    dest=args.output.resolve()
    if not dest.is_relative_to(HERE) or dest.exists(): raise ValueError('Use a new output folder inside analysis/m8_2')
    tables=calculate();dest.mkdir(parents=True)
    for name,rows in tables.items():write_csv(dest/name,rows)
    (dest/'architectural_interpretation.md').write_text(interpretation(tables),encoding='utf-8')
    inventory={p.name:sha(p) for p in sorted(dest.iterdir())}
    inventory.update({'analysis/m8_2/analyze_architecture.py':sha(Path(__file__)),
                      'analysis/m8_2/test_architecture.py':sha(HERE/'test_architecture.py'),
                      'approved_input_inventory_sha256':sha(SOURCE/'artifact_inventory.json')})
    (dest/'artifact_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n',encoding='utf-8')
    print('PASS:',dest,{k:len(v) for k,v in tables.items()})


if __name__=='__main__': main()
