"""Reproduce publication figures from approved M8.1/M8.2 outputs."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
M81 = ROOT / 'analysis/m8_1/final'
M82 = ROOT / 'analysis/m8_2/review_final'
BATCHES = (1, 8, 32)
THREADS = (1, 2, 4, 6, 8, 12)
BLUE, ORANGE, GREEN = '#0072B2', '#B64A00', '#007A59'
INK, MUTED, GRID = '#182633', '#526273', '#DCE4EB'
STYLE = {'Ringkasan': BLUE, 'Blok 1': BLUE, 'Blok 2': ORANGE, 'Blok 3': GREEN}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_sources():
    for folder in (M81, M82):
        inventory = json.loads((folder / 'artifact_inventory.json').read_text(encoding='utf-8'))
        for name, digest in inventory.items():
            path = ROOT / name if name.startswith('analysis/') else folder / name
            if name == 'approved_input_inventory_sha256':
                path = M81 / 'artifact_inventory.json'
            if sha(path) != digest:
                raise ValueError(f'SHA-256 mismatch: {path}')


class Figure:
    """Small shared SVG/Pillow renderer. Both formats use the same geometry."""
    def __init__(self, dest, name, title, subtitle, height):
        self.dest, self.name, self.height = dest, name, height
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {height}" width="1200" height="{height}" role="img">',
                    f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>']
        self.data = []
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            self.image = None
        else:
            self.image = Image.new('RGB', (2400, height * 2), 'white')
            self.draw = ImageDraw.Draw(self.image)
            self.fonts = {size: ImageFont.load_default(size * 2) for size in (13, 14, 16, 18, 28)}
        self.rect(0, 0, 1200, height, 'white')
        self.label(46, 35, title, 28)
        self.label(46, 70, subtitle, 14, MUTED)

    def rect(self, x, y, w, h, color):
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
        if self.image:
            self.draw.rectangle((2*x, 2*y, 2*(x+w), 2*(y+h)), fill=color)

    def label(self, x, y, value, size=14, color=INK, anchor='start'):
        self.svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Arial,sans-serif" font-size="{size}" text-anchor="{anchor}" dominant-baseline="middle">{escape(str(value))}</text>')
        if self.image:
            self.draw.text((2*x, 2*y), str(value), fill=color, font=self.fonts[size],
                           anchor={'start':'lm','middle':'mm','end':'rm'}[anchor])

    def line(self, points, color, width=2, dashed=False):
        if len(points) < 2:
            return
        coords = ' '.join(f'{x:.3f},{y:.3f}' for x, y in points)
        dash = ' stroke-dasharray="6 5"' if dashed else ''
        self.svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>')
        if self.image:
            phase = 0.0
            for (x, y), (a, b) in zip(points, points[1:]):
                length = math.hypot(a-x, b-y)
                segments = [(0,length)] if not dashed else [
                    (max(i-phase,0),min(i+6-phase,length))
                    for i in range(0,math.ceil(length+phase),11)
                    if i+6>phase
                ]
                phase = (phase+length)%11
                for start, end in segments:
                    if length:
                        self.draw.line((2*(x+(a-x)*start/length), 2*(y+(b-y)*start/length),
                                        2*(x+(a-x)*end/length), 2*(y+(b-y)*end/length)), fill=color, width=round(width*2))

    def point(self, x, y, color, shape):
        r = 4
        if shape == 1:
            self.rect(x-r, y-r, 2*r, 2*r, color)
        elif shape == 2:
            self.line([(x-r,y),(x,y-r),(x+r,y),(x,y+r),(x-r,y)],color,2)
        else:
            self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')
            if self.image:
                self.draw.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=color)

    def legend(self, y, items):
        x = 52
        for label, color, style in items:
            if isinstance(style, int) and not isinstance(style, bool):
                self.point(x+10, y, color, style)
            else:
                self.line([(x,y),(x+22,y)],color,2,style)
            self.label(x+30,y,label,13)
            x += 42 + len(label)*7.2

    def save(self):
        self.label(46,self.height-19,'primary-m7-v1 | ResNet-18 FP32 | Ryzen 5 5600H / RTX 3050 Ti Laptop | 3 blok independen',13,MUTED)
        self.svg.append('</svg>')
        svg = self.dest / f'{self.name}.svg'
        svg.write_text('\n'.join(self.svg)+'\n',encoding='utf-8')
        ET.parse(svg)
        if self.image:
            self.image.save(self.dest/f'{self.name}.png',dpi=(144,144))
        with (self.dest/f'{self.name}.csv').open('x',newline='',encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('panel','series','x','y'))
            writer.writerows(self.data)


def panel(fig, col, row, title, unit, ticks, bounds, xlim, xlabels, shade=False):
    x, y = 80+col*380, 135+row*265
    w, h = 311, 179
    lo, hi = bounds
    left, right = xlim
    px = lambda value: x+w*(value-left)/(right-left)
    py = lambda value: y+h*(hi-value)/(hi-lo)
    fig.label(x,y-37,title,16)
    fig.label(x,y-16,unit,13,MUTED)
    if shade:
        fig.rect(px(6),y,px(right)-px(6),h,'#EFF3F7')
    for tick in ticks:
        yy=py(tick)
        fig.line([(x,yy),(x+w,yy)],GRID,1)
        fig.label(x-8,yy,f'{tick:g}',13,MUTED,'end')
    fig.line([(x,y),(x,y+h),(x+w,y+h)],MUTED,1)
    for value,label in xlabels:
        fig.label(px(value),y+h+16,label,13,MUTED,'middle')

    def plot(series, values, color=BLUE, style=False, jitter=0):
        points=[]
        for xx, yy in values:
            if not (left<=xx<=right and lo<=yy<=hi and math.isfinite(yy)):
                raise ValueError(f'Clipped or invalid point in {fig.name}/{title}/{series}: {xx}, {yy}')
            fig.data.append((title,series,xx,yy))
            points.append((px(xx)+jitter,py(yy)))
        if isinstance(style,int) and not isinstance(style,bool):
            for xx,yy in points:
                fig.point(xx,yy,color,style)
        else:
            fig.line(points,color,2,style)
    return plot


def scale(high, low=0):
    step=10**math.floor(math.log10((high-low)/4))
    step=next(step*k for k in (1,2,2.5,5,10) if step*k >= (high-low)/4)
    a,b=math.floor(low/step),math.ceil(high/step)
    return [step*i for i in range(a,b+1)], (a*step,b*step)


def observations(plot, xs, blocks, summary):
    for k, color in enumerate((BLUE,ORANGE,GREEN)):
        plot(f'Blok {k+1}',zip(xs,blocks[k]),color,k,jitter=(k-1)*6)
    plot('Ringkasan',zip(xs,summary))


def aggregate_figures(dest, runs, configs):
    cpu=rows(M82/'cpu_scaling_summary.csv')
    gpu=rows(M82/'gpu_speedup_summary.csv')
    cases=[
        ('cpu_latency_threads','Latensi CPU menurut jumlah thread','Latensi batch (ms)','latency'),
        ('cpu_gpu_throughput','Throughput CPU dan GPU','Gambar per detik','throughput'),
        ('cpu_speedup_ideal','Speedup CPU dan skala linear ideal','Speedup (kali)','speedup'),
        ('cpu_thread_efficiency','Efisiensi thread CPU terkonfigurasi','Efisiensi (%)','efficiency'),
        ('gpu_wall_speedup','Speedup GPU W terhadap CPU','Rasio latensi CPU / GPU W (kali)','gpu'),
        ('gpu_timing_boundaries','Latensi GPU menurut batas pengukuran','Latensi batch (ms)','timing'),
    ]
    for name,title,unit,kind in cases:
        extra={'throughput':'CPU bertanda jumlah thread, GPU E/W/T di kanan', 'timing':'E = Event   |   W = forward resident tersinkron   |   T = H2D + forward + D2H',
               'gpu':'Sumbu X: thread CPU pembanding   |   W: forward GPU resident tersinkron'}.get(kind,'Sumbu X: thread intra-op terkonfigurasi   |   Arsir: >6 core fisik pada mesin ini')
        fig=Figure(dest,name,title,extra,398)
        for i,b in enumerate(BATCHES):
            xs=list(THREADS); labels=[str(x) for x in xs]
            configs_cpu=[f'C{p}b{b}' for p in THREADS]
            configs_gpu=[f'{mode}b{b}' for mode in 'EWT']
            if kind in ('latency','throughput','timing'):
                keys={'latency':configs_cpu,'throughput':configs_cpu+configs_gpu,'timing':configs_gpu}[kind]
                metric='throughput_images_s' if kind=='throughput' else 'mean_ms'
                central='pooled_throughput_images_s' if kind=='throughput' else 'mean_of_run_means_ms'
                blocks=[[float(runs[k,c][metric]) for c in keys] for k in (1,2,3)]
                summary=[float(configs[c][central]) for c in keys]
                if kind!='latency':
                    xs=list(range(1,len(keys)+1))
                    labels=(labels if kind=='throughput' else [])+list('EWT')
            else:
                source=gpu if kind=='gpu' else cpu
                selected={int(r.get('threads') or r['cpu_threads']):r for r in source if int(r['batch'])==b}
                key='block{}_efficiency_percent' if kind=='efficiency' else 'block{}_ratio'
                central='geometric_mean_efficiency_percent' if kind=='efficiency' else 'geometric_mean_ratio'
                blocks=[[float(selected[p][key.format(k)]) for p in xs] for k in (1,2,3)]
                summary=[float(selected[p][central]) for p in xs]
            ideal = xs if kind=='speedup' else [100]*len(xs) if kind=='efficiency' else []
            ticks,bounds=scale(max(max(v) for v in blocks+[summary]+([ideal] if ideal else []))*1.001)
            plot=panel(fig,i,0,f'Batch {b}',unit,ticks,bounds,(min(xs)-.65,max(xs)+.65),list(zip(xs,labels)),
                       shade=kind in ('latency','speedup','efficiency'))
            if ideal:
                plot('Ideal',zip(xs,ideal),MUTED,True)
            if kind=='throughput':
                # Independent categorical observations across devices and timers.
                for k,color in enumerate((BLUE,ORANGE,GREEN)):
                    plot(f'Blok {k+1}',zip(xs,blocks[k]),color,k,jitter=(k-1)*6)
                plot('Pooled',zip(xs,summary),INK,2)
            elif kind=='timing':
                for k,color in enumerate((BLUE,ORANGE,GREEN)):
                    plot(f'Blok {k+1}',zip(xs,blocks[k]),color,k,jitter=(k-1)*6)
                plot('Mean tiga run',zip(xs,summary),INK,2)
            else:
                observations(plot,xs,blocks,summary)
        summary_label={'throughput':'Pooled','timing':'Mean tiga run','latency':'Mean tiga run'}.get(kind,'Geometric mean')
        summary_style=2 if kind in ('throughput','timing') else False
        fig.legend(350,[(summary_label,INK if summary_style else BLUE,summary_style)]+
                   [(label,color,k) for k,(label,color) in enumerate(list(STYLE.items())[1:])]+
                   ([('Ideal',MUTED,True)] if ideal else []))
        fig.save()


def amdahl_figure(dest):
    fits=rows(M82/'amdahl_fit.csv')
    residuals=rows(M82/'amdahl_residuals.csv')
    cpu=rows(M82/'cpu_scaling_summary.csv')
    fig=Figure(dest,'amdahl_fits_residuals','Fit Amdahl dan residual',
               'Sumbu X: thread intra-op   |   Primer: 1/2/4/6   |   Sensitivitas: semua thread   |   Arsir: >6 core fisik',665)
    for i,b in enumerate(BATCHES):
        selected=[r for r in residuals if int(r['batch'])==b]
        models={r['fit']:float(r['effective_f']) for r in fits if int(r['batch'])==b}
        xlabels=[(p,str(p)) for p in THREADS]
        measured=[r for r in cpu if int(r['batch'])==b]
        high=max([float(r['predicted_speedup']) for r in selected]+[float(r['max_ratio']) for r in measured])
        ticks,bounds=scale(high*1.001)
        plot=panel(fig,i,0,f'Batch {b} / fit','Speedup (kali)',ticks,bounds,(.35,12.65),xlabels,True)
        for name,start,end,color,dash in [('primary',1,6,BLUE,False),('primary',6,12,BLUE,True),('sensitivity',1,12,ORANGE,False)]:
            f=models[name]
            curve=[(p/20,1/(f+(1-f)/(p/20))) for p in range(start*20,end*20+1)]
            plot('Primer di luar fit' if dash else name,curve,color,dash)
        for k,color in enumerate((BLUE,ORANGE,GREEN),1):
            plot(f'Blok {k}',[(int(r['threads']),float(r[f'block{k}_ratio'])) for r in measured],color,k-1,jitter=(k-2)*6)
        plot('Geometric mean',[(int(r['threads']),float(r['geometric_mean_ratio'])) for r in measured],INK,2)
        values=[float(r['residual_measured_minus_predicted']) for r in selected]
        ticks,bounds=scale(max(max(values),0)+.001,min(min(values),0)-.001)
        plot=panel(fig,i,1,f'Batch {b} / residual','Terukur dikurangi prediksi (kali)',ticks,bounds,(.35,12.65),xlabels,True)
        plot('Nol',[(1,0),(12,0)],MUTED,True)
        for name,color in [('primary',BLUE),('sensitivity',ORANGE)]:
            for included in (True,False):
                points=[(int(r['threads']),float(r['residual_measured_minus_predicted'])) for r in selected
                        if r['fit']==name and (r['in_fit']=='True')==included]
                plot(name+(' dalam fit' if included else ' di luar fit'),points,color,0 if included else 2,
                     jitter=-4 if name=='primary' else 4)
    fig.legend(609,[('Primer',BLUE,False),('Primer di luar fit',BLUE,True),('Sensitivitas',ORANGE,False),('Geometric mean',INK,2),
                    ('Blok 1',BLUE,0),('Blok 2',ORANGE,1),('Blok 3',GREEN,2)])
    fig.save()


def traces(dest, runs):
    verification=json.loads((M81/'dataset_verification.json').read_text(encoding='utf-8'))
    choices=[
        ('trace_cpu_6t_batch1','Jejak CPU 6 thread, batch 1',[('C6b1','CPU forward sinkron')]),
        ('trace_cpu_12t_batch32','Jejak CPU 12 thread, batch 32',[('C12b32','CPU forward sinkron')]),
        ('trace_gpu_batch1_timing_modes','Jejak GPU batch 1 menurut timer',
         [('Eb1','Event'),('Wb1','Wall resident'),('Tb1','Transfer inklusif')]),
    ]
    checked=[]
    for name,title,groups in choices:
        fig=Figure(dest,name,title,'Sumbu X: iterasi terukur   |   100 observasi per blok   |   Rolling median trailing 10 sampel',398+265*(len(groups)-1))
        for j,(config,mode) in enumerate(groups):
            samples=[]
            for k in (1,2,3):
                r=runs[k,config]
                source=(ROOT/r['csv']).resolve()
                if source.parent!=ROOT/'results' or sha(source)!=r['csv_sha256'] or r['csv_sha256']!=verification['input_hashes'][r['csv']]:
                    raise ValueError(f'Raw trace SHA-256 mismatch: {source}')
                raw=[(int(v['key']),1000*float(v['value'])) for v in rows(source) if v['record_type']=='sample']
                if [i for i,_ in raw]!=list(range(1,101)) or any(v<=0 or not math.isfinite(v) for _,v in raw):
                    raise ValueError(f'Invalid trace: {source}')
                samples.append(raw)
                checked.append({'config':config,'block':k,'path':r['csv'],'sha256':r['csv_sha256'],'run_id':r['run_id']})
            # One scale across the three blocks for each timing mode.
            ticks,bounds=scale(max(v for raw in samples for _,v in raw)*1.001)
            for k,raw in enumerate(samples):
                plot=panel(fig,k,j,f'{mode} / Blok {k+1}','Latensi batch (ms)',ticks,bounds,(1,100),[(x,str(x)) for x in (1,25,50,75,100)])
                plot('Raw',raw,'#8195A7')
                plot('Median trailing 10',[(i,statistics.median(v for _,v in raw[i-10:i])) for i in range(10,101)],ORANGE)
        fig.legend(fig.height-48,[('Raw', '#8195A7',False),('Median trailing 10',ORANGE,False)])
        fig.save()
    if len(checked)!=15:
        raise ValueError('Expected 15 official trace CSVs')
    return checked


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'review_final')
    dest=parser.parse_args().output.resolve()
    if not dest.is_relative_to(HERE):
        raise ValueError('Output must be inside analysis/m8_3')
    verify_sources()
    runs={(int(r['block']),r['config']):r for r in rows(M81/'per_run_statistics.csv')}
    configs={r['config']:r for r in rows(M81/'per_configuration_summary.csv')}
    if len(runs)!=81 or len(configs)!=27:
        raise ValueError('Unexpected approved source dimensions')
    dest.mkdir()
    aggregate_figures(dest,runs,configs)
    amdahl_figure(dest)
    sources=traces(dest,runs)
    (dest/'trace_sources.json').write_text(json.dumps(sources,indent=2)+'\n',encoding='utf-8')
    print(f'10 SVG, {len(list(dest.glob("*.png")))} PNG, 10 chart CSV, 15 raw source hashes verified')


if __name__=='__main__':
    main()
