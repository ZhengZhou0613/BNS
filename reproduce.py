"""Offline reproduction of the main paper and supplement. No network or GPU."""
from pathlib import Path
import sys, os, subprocess, argparse, hashlib, platform, json
from datetime import datetime
ROOT=Path(__file__).resolve().parent
CNN=ROOT/'reproducibility'/'cnn'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,help='New output folder, default results/<date-time>')
    dest=p.parse_args().out or ROOT/'results'/datetime.now().strftime('%Y%m%d_%H%M%S')
    dest=dest.resolve()
    if not __debug__:
        p.error('Run Python without -O.')
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        p.error('Choose a new or empty output directory.')
    dest.mkdir(parents=True,exist_ok=True)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    os.environ.update(PYTHONOPTIMIZE='0',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
    import numpy, scipy, pandas as pd, sympy
    with (dest/'reproduction.log').open('w',encoding='utf-8') as log:
        def say(msg):
            print(msg,file=log,flush=True)
            print(msg.encode(sys.stdout.encoding or 'utf-8','replace').decode(sys.stdout.encoding or 'utf-8'),flush=True)
        def run(script,*args):
            say('Running '+script)
            a=subprocess.run([sys.executable,'-B',str(ROOT/script),*map(str,args)],cwd=ROOT,
                           text=True,encoding='utf-8',errors='replace',stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
            say(a.stdout.rstrip())
            a.check_returncode()
        say('Python '+platform.python_version()+' on '+platform.system()+', '+', '.join(
            m.__name__+' '+m.__version__ for m in [numpy,scipy,pd,sympy]))
        if not (ROOT/'SHA256SUMS.txt').is_file():
            raise RuntimeError('Missing input checksums')
        files=(ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
        for line in files:
            sha,name=line.split('  ',1)
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
                raise ValueError('Digest mismatch for '+name+'. Unpack the original inputs again.')
        say(f'{len(files)} input data files verified.')
        run('reproduce_examples.py',dest/'examples1_3')
        run('verification/attainment/check_graphs.py')
        run('verification/rounding/check_six.py')
        run('build_support.py',dest/'example4')
        run('reproduce_example4.py',dest/'example4')
        d=dest/'cnn'
        d.mkdir()
        prefix='reproducibility/cnn/code/'
        run(prefix+'merge_responses.py','--check-archive')
        run(prefix+'test_training_records.py')
        for label,params in [('optimal',[]),('random',['--runs',36,'--seed',2025]),
            ('uniform',['--runs',36,'--seed',42,'--iterations',10000,'--audit-dir',d/'search'])]:
            f=label+'_design.csv'
            run(prefix+label+'_design.py',*params,'--output',d/f)
            pd.testing.assert_frame_equal(pd.read_csv(d/f),pd.read_csv(CNN/'data'/f),
                                           check_exact=False,rtol=1e-12,atol=1e-12)
        say('All 108 configurations regenerated.')
        run(prefix+'section5_tables.py','--output',d/'analysis')
        ref=sorted(f.name for f in (CNN/'tables').glob('*.csv'))
        assert len(ref)==21 and ref==sorted(f.name for f in (d/'analysis').glob('*.csv'))
        for f in ref:
            pd.testing.assert_frame_equal(pd.read_csv(CNN/'tables'/f),pd.read_csv(d/'analysis'/f),
                                          check_exact=False,rtol=1e-10,atol=1e-11)
        say('All 21 analysis files match the archived reference.')
        run(prefix+'check_cnn.py')
        run('reproduce_cnn.py',d/'paper_tables')
        run('verification/cnn_alternative/check_design.py','--export',d/'alternative_unobserved.csv')
        say('Offline reproduction complete. No network was trained.')
        say('Results in '+str(dest))
        say('Numerical note: one exchange in Supplement Section 2 gives 81.174989632864%, or 81.17% at two decimals.')
    (dest/'SUCCESS.txt').write_text('All offline checks passed. See reproduction.log and README.md.\n',encoding='utf-8')

if __name__=='__main__':
    main()
