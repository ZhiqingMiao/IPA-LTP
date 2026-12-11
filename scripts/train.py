"""Train an InforMTP model using a dataset-specific configuration."""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ipa_ltp.training import train


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',choices=['train_synthetic','train_tracon'],required=True)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--output')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after-epoch',type=int,help='Save and stop at this epoch; resume with the same config')
    args=parser.parse_args()
    if args.stop_after_epoch is not None and args.stop_after_epoch<1: parser.error('Epoch must be positive')
    cfg=json.loads((ROOT/'configs'/f'{args.config}.json').read_text())
    train(ROOT,cfg,ROOT/(args.output or f'outputs_training/{args.config}'),args.device,args.resume,args.stop_after_epoch)
