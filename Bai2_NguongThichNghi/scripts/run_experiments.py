from pathlib import Path
import json, io, contextlib, base64, html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
import os
os.chdir(ROOT)
p=ROOT/'Bai2_NguongThichNghi.ipynb'
nb=json.loads(p.read_text(encoding='utf-8')); scope={'__name__':'__main__'}; current=[]
def show(*args, **kwargs):
    for num in plt.get_fignums():
        fig=plt.figure(num); b=io.BytesIO(); fig.savefig(b,format='png',bbox_inches='tight')
        current.append({'output_type':'display_data','data':{'image/png':base64.b64encode(b.getvalue()).decode(),'text/plain':['<matplotlib figure>']},'metadata':{}})
        plt.close(fig)
plt.show=show
n=0
for cell in nb['cells']:
    if cell['cell_type']!='code': continue
    n+=1; current=[]; stream=io.StringIO()
    with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream): exec(compile(''.join(cell['source']),f'cell_{n}','exec'),scope)
    cell['execution_count']=n
    cell['outputs']=([{'output_type':'stream','name':'stdout','text':stream.getvalue().splitlines(True)}] if stream.getvalue() else [])+current
    print(f'Cell {n}: OK',flush=True)
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
from sync_results import sync_results
sync_results(ROOT)
print('Notebook, report and HTML saved', flush=True)
