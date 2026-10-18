"""Synchronize published benchmark views from the saved CSV; never rerun timing."""
from pathlib import Path
import base64
import csv
import html
import json
import math
import re


def timing_groups(root):
    rows = list(csv.DictReader((root / 'results/adaptive_threshold/timing.csv').open(encoding='utf-8')))
    groups = {}
    for row in rows:
        group = groups.setdefault(int(row['radius']), {})
        if row['method'] in group:
            raise ValueError('Duplicate timing row')
        value = float(row['median_ms'])
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Timing values must be finite and positive')
        group[row['method']] = value
    if sorted(groups) != [1, 2, 4, 8, 16, 32, 64]:
        raise ValueError('Expected all seven benchmark radii')
    for values in groups.values():
        if len(values) != 3 or 'Integral' not in values or 'Separable 1D' not in values:
            raise ValueError('Expected direct 2D, separable 1D and integral methods')
    direct_methods = {key for values in groups.values() for key in values if key not in ('Integral', 'Separable 1D')}
    if len(direct_methods) != 1:
        raise ValueError('Direct method label must be consistent across radii')
    return groups


def timing_table(root):
    groups = timing_groups(root)
    lines = ['| Radius | Cửa sổ | Tích chập 2D (ms) | Hai lượt 1D (ms) | Ảnh tích phân (ms) |',
             '|---:|:---:|---:|---:|---:|']
    for radius, values in sorted(groups.items()):
        direct = [key for key in values if key not in ('Separable 1D', 'Integral')]
        if len(values) != 3 or len(direct) != 1 or 'Integral' not in values or 'Separable 1D' not in values:
            raise ValueError('Expected three methods per radius')
        lines.append(f"| {radius} | {2*radius+1}×{2*radius+1} | {values[direct[0]]:.3f} | {values['Separable 1D']:.3f} | {values['Integral']:.3f} |")
    return '\n'.join(lines)


def export_timing_plots(root):
    """Plot the saved primary CSV using isolated Agg figures; no timing calls."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    root = Path(root)
    groups = timing_groups(root)
    radii = sorted(groups)
    windows = [2*r+1 for r in radii]
    direct = next(key for key in groups[radii[0]] if key not in ('Separable 1D', 'Integral'))
    methods = [direct, 'Separable 1D', 'Integral']
    colors = ['#d9534f', '#0275d8', '#5cb85c']
    markers = ['o', 's', '^']
    times = {method: [groups[r][method] for r in radii] for method in methods}
    speedups = {method: [groups[r][direct]/groups[r][method] for r in radii]
                for method in ('Separable 1D', 'Integral')}
    out = root/'results/adaptive_threshold'
    description = json.dumps({'source': 'results/adaptive_threshold/timing.csv',
                              'radii': radii, 'window_dimensions': windows,
                              'time_unit': 'ms', 'times': times,
                              'speedup_definition': 'direct_2d_ms / method_ms',
                              'speedups': speedups})
    metadata = {'Description': description}

    fig = Figure(figsize=(14, 5.4)); FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for ax, scale in zip(axes, ('linear', 'log')):
        for method, color, marker in zip(methods, colors, markers):
            ax.plot(windows, times[method], marker+'-', color=color, label=method, linewidth=2)
        ax.set(xlabel='Window dimension K = 2r + 1 (pixels)', ylabel='Median time (ms)',
               title='Runtime comparison ('+scale+' y-axis)', yscale=scale)
        if scale == 'linear': ax.set_ylim(bottom=0)
        ax.grid(True, which='both', linestyle='--', alpha=.35)
        ax.legend(fontsize=8)
    fig.suptitle('Primary local-mean benchmark: direct 2D / separable 1D / integral')
    fig.text(.5,.015,'Source: results/adaptive_threshold/timing.csv; saved timings, no benchmark rerun',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    fig.savefig(out/'runtime_comparison.png',dpi=180,metadata=metadata)
    fig.clear()

    fig = Figure(figsize=(9, 5.8)); FigureCanvasAgg(fig); ax = fig.subplots()
    for method, color, marker in zip(('Separable 1D','Integral'),colors[1:],markers[1:]):
        ax.plot(windows,speedups[method],marker+'-',color=color,linewidth=2,label=method+' vs direct 2D')
    ax.axhline(1,color='#666666',linestyle='--',linewidth=1,label='1x: equal runtime')
    ax.set(xlabel='Window dimension K = 2r + 1 (pixels)',ylabel='Speedup (direct 2D time / method time)',
           title='Speedup relative to direct 2D convolution',ylim=(0,None))
    ax.grid(True,linestyle='--',alpha=.35);ax.legend(fontsize=9)
    fig.text(.5,.015,'Below 1x means slower than direct 2D; source: primary timing.csv',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1))
    fig.savefig(out/'speedup_comparison.png',dpi=180,metadata=metadata)
    fig.clear()

    # Keep the original PDF-required logarithmic chart synchronized as well.
    fig = Figure(figsize=(9,5.8));FigureCanvasAgg(fig);ax=fig.subplots()
    for method,color,marker in zip(methods,colors,markers):
        ax.plot(radii,times[method],marker+'-',label=method,color=color,linewidth=2)
    ax.set(xscale='log',yscale='log',xlabel='Radius r',ylabel='Median time (ms)',
           title='Primary local-mean benchmark (logarithmic axes)')
    ax.grid(True,which='both',alpha=.3);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'timing_log.png',dpi=180,metadata=metadata);fig.clear()
    return {'times':times,'speedups':speedups,'radii':radii}


def sync_results(root):
    root = Path(root).resolve()
    out = root / 'results/adaptive_threshold'
    table = timing_table(root)
    export_timing_plots(root)
    report_path = root / 'report/report_template.md'
    report = report_path.read_text(encoding='utf-8')
    pattern = r'(## 8\. Bảng kết quả thực nghiệm chính\s*\n).*?(?=\n## 9\.)'
    replacement = r'\g<1>' + table + '\n\nBảng tự động đồng bộ từ `results/adaptive_threshold/timing.csv`, làm tròn 3 chữ số thập phân. Thời gian thay đổi giữa các lần chạy.\n'
    report, count = re.subn(pattern, replacement, report, count=1, flags=re.S)
    if count != 1:
        raise ValueError('Cannot locate main report timing section')
    env = json.loads((out / 'environment.json').read_text(encoding='utf-8'))
    report = re.sub(r'- Python [^\n]+; nền tảng: [^\n]+',
                    f"- Python {env['python']}, NumPy {env['numpy']}; nền tảng: {env['platform']}.", report, count=1)
    report_path.write_text(report, encoding='utf-8')
    # Export from saved notebook. The benchmark view comes explicitly from CSV
    # and the saved plot so VS Code does not need to save cell outputs first.
    nb = json.loads((root / 'Bai2_NguongThichNghi.ipynb').read_text(encoding='utf-8'))
    parts = ['<!doctype html><html lang="vi"><meta charset="utf-8"><title>Adaptive threshold experiments</title><style>body{max-width:1250px;margin:32px auto;font:16px Arial;line-height:1.55;padding:0 20px}pre{white-space:pre-wrap;background:#f5f7fa;padding:16px;overflow:auto}img{max-width:100%}details{margin:15px 0}</style><body>']
    for cell in nb['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown':
            parts.append('<pre>' + html.escape(source) + '</pre>')
            continue
        parts.append('<details><summary>Code</summary><pre>' + html.escape(source) + '</pre></details>')
        if 'timing.to_csv' in source:
            parts.append('<p>Benchmark đồng bộ từ CSV và biểu đồ đã lưu; không đo lại khi xuất.</p><pre>' + html.escape(table) + '</pre>')
            for plot_name in ('runtime_comparison.png', 'speedup_comparison.png'):
                parts.append('<img src="data:image/png;base64,' + base64.b64encode((out/plot_name).read_bytes()).decode('ascii') + '">')
            continue
        for output in cell.get('outputs', []):
            if output['output_type'] == 'stream':
                parts.append('<pre>' + html.escape(''.join(output['text'])) + '</pre>')
            elif 'image/png' in output.get('data', {}):
                data = output['data']['image/png']
                parts.append('<img src="data:image/png;base64,' + (''.join(data) if isinstance(data, list) else data) + '">')
    parts.append('</body></html>')
    (out / 'experiments.html').write_text(''.join(parts), encoding='utf-8')
    return table


if __name__ == '__main__':
    sync_results(Path(__file__).resolve().parents[1])
    print('Synchronized runtime/speedup plots, report and HTML without rerunning benchmark.')
