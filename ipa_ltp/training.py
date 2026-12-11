"""Frozen-protocol InforMTP training with validation-only model selection."""
from pathlib import Path
import csv
import hashlib
import json
import os
import random
import sys
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class Windows(Dataset):
    def __init__(self, path, scale=2700.):
        with np.load(path, allow_pickle=False) as data:
            truth, target = data['truth'], data['target']
        if truth.shape != target.shape or truth.ndim != 3 or truth.shape[-1] != 2:
            raise ValueError('Expected matching [trajectory, scan, 2] truth and target arrays')
        if not np.isfinite(truth).all() or not np.isfinite(target).all():
            raise ValueError('Nonfinite training inputs')
        self.digest = hashlib.sha256(truth.tobytes()+target.tobytes()).hexdigest()
        self.x = np.diff(target, axis=1)/scale
        self.current = (truth[:,1:]-target[:,:-1])/scale
        self.future = np.diff(truth, axis=1)/scale
        self.tracks, self.frames = truth.shape[:2]
        self.windows = self.frames-35
        if self.windows <= 0: raise ValueError('At least 36 positions are required')

    def __len__(self):
        return self.tracks*self.windows

    def __getitem__(self, index):
        i, j = divmod(index, self.windows)
        x = self.x[i,j:j+30]
        decoder = np.concatenate([x, np.zeros((5,2))], axis=0)
        target = np.concatenate([self.current[i,j:j+30], self.future[i,j+30:j+35]], axis=0)
        return x, decoder, target


def build_model(config, device):
    network = Path(__file__).resolve().parent/'network'
    if str(network) not in sys.path: sys.path.insert(0, str(network))
    from models.model import Informer
    keys = ['factor','d_model','n_heads','e_layers','d_layers','d_ff','dropout',
            'attn','embed','freq','activation','distil','mix']
    return Informer(2,2,2,30,30,5,**{k:config[k] for k in keys},device=device).float().to(device)


def validate(model, loader, device, seed):
    model.eval()
    total, count = 0., 0
    devices = [device.index or 0] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device.type=='cuda': torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            for x, decoder, target in loader:
                target = target.float().to(device)
                loss = ((model(x.float().to(device),decoder.float().to(device))-target)**2).sum()
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite validation loss')
                total += loss.item()
                count += target.numel()
    model.train()
    return total/count


def save(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)


def train(root, config, output, device_name, resume=False, stop_after_epoch=None):
    device = torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4)
    random.seed(config['seed']); np.random.seed(config['seed']); torch.manual_seed(config['seed'])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config['seed'])
    train_set = Windows(root/config['train_file'])
    val_set = Windows(root/config['validation_file'])
    for split, data in [('train',train_set),('validation',val_set)]:
        if data.tracks!=config[split+'_tracks'] or data.frames!=config['frames']:
            raise ValueError(f'{split} shape differs from the configuration')
        if data.digest!=config[split+'_sha256']:
            raise ValueError(f'{split} data hash differs from the configuration')
    network_config = json.loads((root/'configs/model.json').read_text())
    model = build_model(network_config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    schedule = config['schedule']
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,
        factor=schedule['factor'],patience=schedule['patience'],min_lr=schedule['min_lr'])
        if schedule['name']=='plateau' else None)
    if schedule['name'] not in ['plateau','epoch_decay']: raise ValueError('Unknown learning-rate schedule')
    binding = dict(config=config,network=network_config,device=str(device),python=sys.version,
                   torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,
                   train_windows=len(train_set),validation_windows=len(val_set),
                   source_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in [Path(__file__), *sorted((root/'ipa_ltp/network').rglob('*.py'))]})
    if output.exists() and not resume: raise FileExistsError('Choose a new output directory or use --resume')
    if resume:
        previous = json.loads((output/'run.json').read_text())
        if previous!=binding: raise ValueError('Resume requires unchanged configuration, data, code and environment')
    else:
        output.mkdir(parents=True)
        (output/'run.json').write_text(json.dumps(binding,indent=2),encoding='utf-8')
    train_loader = DataLoader(train_set,batch_size=config['batch_size'],shuffle=True,drop_last=True,num_workers=0)
    val_loader = DataLoader(val_set,batch_size=config['batch_size'],shuffle=False,drop_last=False,num_workers=0)
    if not len(train_loader): raise ValueError('Training set is smaller than one batch')
    start, best, bad, best_epoch, history = 0, float('inf'), 0, 0, []
    if resume:
        # Resume states are created locally by this trainer, including RNG state.
        state = torch.load(output/'last.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        if scheduler is not None: scheduler.load_state_dict(state['scheduler'])
        start,best,bad,best_epoch,history = [state[k] for k in ['epoch','best','bad','best_epoch','history']]
        torch.set_rng_state(state['cpu_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
    end = min(config['max_epochs'],stop_after_epoch or config['max_epochs'])
    for epoch in range(start,end):
        if bad>=config['patience']: break
        model.train(); summed,count = 0.,0
        for step,(x,decoder,target) in enumerate(train_loader,1):
            optimizer.zero_grad()
            prediction = model(x.float().to(device),decoder.float().to(device))
            loss = torch.nn.functional.mse_loss(prediction,target.float().to(device))
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if config['gradient_clip'] is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step(); summed+=loss.item(); count+=1
            if step%100==0: print(f'Epoch {epoch+1}: {step}/{len(train_loader)} batches',flush=True)
        val_loss = validate(model,val_loader,device,config['validation_seed'])
        if val_loss<best:
            best,best_epoch,bad = val_loss,epoch+1,0
            save(output/'best.pth',model.state_dict())
        else: bad+=1
        history.append(dict(epoch=epoch+1,train_mse=summed/count,validation_mse=val_loss,
                            learning_rate=optimizer.param_groups[0]['lr']))
        if scheduler is not None: scheduler.step(val_loss)
        else:
            # Epochs 1 and 2 use the initial rate, then halve after each epoch.
            for group in optimizer.param_groups: group['lr']=config['learning_rate']*schedule['factor']**epoch
        save(output/'last.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict() if scheduler is not None else None,epoch=epoch+1,
            best=best,bad=bad,best_epoch=best_epoch,history=history,cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
            numpy_rng=np.random.get_state(),python_rng=random.getstate()))
        with (output/'history.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
        print(history[-1],flush=True)
    print(f'Best validation epoch: {best_epoch}; checkpoint: {output / "best.pth"}',flush=True)
