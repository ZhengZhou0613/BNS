"""Optional fresh MNIST runs. Existing responses and input files are never replaced.
Install torch and torchvision separately for your CPU or GPU platform.
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys

CNN=Path(__file__).resolve().parent/'reproducibility'/'cnn'

def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True,help='New training directory')
    ap.add_argument('--download',action='store_true',help='Download MNIST if absent')
    ap.add_argument('--cache',type=Path,help='Torchvision MNIST root')
    ap.add_argument('--device',default='auto',help='auto, cpu, cuda or cuda:N')
    ap.add_argument('--check-only',action='store_true',help='Validate splits, configurations and device, without model training')
    a=ap.parse_args()
    dest=a.out.resolve()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        ap.error('Choose a new or empty output directory.')
    dest.mkdir(parents=True,exist_ok=True)
    cache=a.cache.resolve() if a.cache else dest/'mnist_cache'
    os.environ.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    def run(file,*args):
        subprocess.run([sys.executable,'-B',str(CNN/'code'/file),*map(str,args)],cwd=CNN,check=True)
    names=('optimal','uniform','random')
    options=[]
    if a.download:
        options.append('--download')
    if a.check_only:
        options.append('--check-only')
    for d in names:
        run('CNN_train_and_test.py','--design',d,'--input',CNN/'data'/f'{d}_design.csv',
            '--output',dest/f'{d}_results.csv','--run-dir',dest/'training'/d,
            '--data-cache',cache,'--device',a.device,*options)
    if not a.check_only:
        target=dest/'joined.csv'
        run('merge_responses.py',*[t for d in names for t in ('--'+d,dest/f'{d}_results.csv')],'--output',target)
        run('section5_tables.py','--data',target,'--output',dest/'analysis')

if __name__=='__main__':
    main()
