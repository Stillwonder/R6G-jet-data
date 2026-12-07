"""Restore data into an independent work folder, then run an original driver."""
from pathlib import Path
import argparse,shutil,subprocess,sys
from archive_io import materialize

DRIVERS=['compute_sources','compute_evolution','continuous_acoustics','thermal_source','sigma_sensitivity_v40']

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--driver',choices=DRIVERS);a=p.parse_args()
    dst=a.output_dir.resolve();assert not dst.exists(),'Use a new working directory'
    model=Path(__file__).resolve().parent;materialize(dst)
    for src in model.glob('*.py'):shutil.copyfile(src,dst/src.name)
    shutil.copytree(model/'core',dst/'core')
    print('Model data restored:',dst,flush=True)
    if a.driver:subprocess.run([sys.executable,str(dst/(a.driver+'.py'))],check=True)
    else:print('No calculation executed; choose --driver to run a cached research driver.')
