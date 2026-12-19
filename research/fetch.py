from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
root=Path(__file__).resolve().parent
def get(name):
    target=root/'data'/name
    if target.exists():return
    tmp=target.with_suffix('.part')
    url='https://physionet.org/files/gaitpdb/1.0.0/'+name
    subprocess.run(['curl','-fLsS','--max-time','35','--retry','3','-o',str(tmp),url],check=True)
    tmp.replace(target)
(root/'data').mkdir(exist_ok=True)
with ThreadPoolExecutor(12) as pool:list(pool.map(get,(root/'files.txt').read_text().splitlines()))
