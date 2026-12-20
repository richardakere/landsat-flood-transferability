"""One-command CPU replication. Inputs and output must be different folders."""
from pathlib import Path
import argparse
import rescore
import uncertainty

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('output',type=Path)
    opts=parser.parse_args()
    source=opts.inputs.resolve()
    target=opts.output.resolve()
    cells=source/'ISPRS_Cells.npz'
    if not cells.is_file():
        parser.error(f'Missing {cells}')
    target.mkdir(parents=True,exist_ok=False)
    if not rescore.analyse(source,target,optional=False,terrain=True):
        raise RuntimeError('Benchmark incomplete. Inspect status.json')
    if not (target/'elevation_means.csv').exists():
        raise RuntimeError('Elevation audit failed. Inspect status.json')
    uncertainty.bootstrap(source,target,cells)
    print('Analysis complete',target)
