"""Additional denoising networks for the October 31 standalone DAE experiment."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[2] / 'outputs/metropt3_preprocessing'
OLD = ROOT / 'results/2026-10-27'
DEFAULT = ROOT / 'results/2026-10-31'
sys.path.insert(0, str(ROOT / 'source'))
import fixed_threshold_baseline as baseline
from dae_selection import _context

NEW_IDS = ('instant_mse', 'instant_huber', 'context_mse', 'context_huber')
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def read_frame(split):
    return baseline.read_split(DATA, split, json.loads((DATA/'preprocessing_metadata.json').read_text()))


def inputs(frame, use_context):
    scaler = json.loads((DATA/'scaler_parameters.json').read_text())
    assert scaler['feature_order'] == baseline.FEATURES
    standardized = ((frame[baseline.FEATURES].to_numpy(dtype=float) - scaler['mean']) / scaler['scale']).astype('float32')
    if not use_context:
        return torch.from_numpy(standardized)
    times, reset = _context(frame)
    table = pd.DataFrame(standardized, columns=baseline.FEATURES)
    table['time'] = times
    context = table.groupby(reset.cumsum(), sort=False).rolling('2min', on='time', closed='right', min_periods=1)[baseline.FEATURES].mean()
    joined = np.concatenate([standardized, context.to_numpy(dtype='float32')], axis=1)
    return torch.from_numpy(joined)


def network(width):
    layers = []
    widths = [width,16,8,3,8,16,7]
    for i,(left,right) in enumerate(zip(widths,widths[1:])):
        layers.append(nn.Linear(left,right))
        if i not in (2,5):
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


@torch.no_grad()
def errors_for(model, x):
    model.eval()
    return torch.cat([(model(block) - block[:,:7]).square() for block in x.split(8192)]).numpy()


def fit(config, seed, frames, out):
    folder = out/'models'/config/f'seed_{seed}'
    receipt = folder/'receipt.json'
    if receipt.exists():
        for name,expected in json.loads(receipt.read_text())['sha256'].items():
            assert baseline.sha256_file(folder/name) == expected
        return folder
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    context = config.startswith('context')
    x = inputs(frames['train'],context)
    boundary = int(len(x)*0.85)
    model = network(x.shape[1])
    loss = nn.HuberLoss(delta=.5) if config.endswith('huber') else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    best_loss, history, best_epoch = float('inf'), [], -1
    for epoch in range(1,36):
        model.train()
        for indexes in torch.randperm(boundary).split(2048):
            clean = x[indexes]
            keep = torch.rand(len(clean),7) >= .1
            mask = torch.cat([keep,keep],dim=1) if context else keep
            corrupted = (clean + .1*torch.randn_like(clean))*mask
            optimizer.zero_grad()
            objective = loss(model(corrupted),clean[:,:7])
            objective.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            monitor_loss = sum(float(loss(model(block),block[:,:7]))*len(block) for block in x[boundary:].split(8192))/(len(x)-boundary)
        history.append({'epoch':epoch,'clean_monitor_loss':monitor_loss})
        if monitor_loss < best_loss:
            best_loss, best_epoch, best = monitor_loss, epoch, deepcopy(model.state_dict())
        if epoch-best_epoch >= 5:
            break
    model.load_state_dict(best)
    torch.save(best,folder/'weights.pt')
    train_errors = errors_for(model,x)
    validation_errors = errors_for(model,inputs(frames['validation'],context))
    np.savez_compressed(folder/'errors.npz',train=train_errors,validation=validation_errors)
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    summary = dict(config=config,seed=seed,fit_rows=boundary,monitor_rows=len(x)-boundary,best_epoch=best_epoch,
                   epochs=len(history),torch_version=str(torch.__version__),sha256={name:baseline.sha256_file(folder/name) for name in ('weights.pt','errors.npz','history.csv')})
    receipt.write_text(json.dumps(summary,indent=2))
    print(f'{config}, seed {seed}: {len(history)} epochs, restored {best_epoch}',flush=True)
    return folder


def get_folder(config,seed,out):
    if config in NEW_IDS:
        return out/'models'/config/f'seed_{seed}'
    normal = OLD/'models'/config/f'seed_{seed}'
    if (normal/'ready.json').exists():
        return normal
    supplement = OLD/'refined_control_repeat/models'/config/f'seed_{seed}'
    return supplement if (supplement/'ready.json').exists() else out/'models'/config/f'seed_{seed}'


def infer(folder, config, frame):
    if config in NEW_IDS:
        values = inputs(frame,config.startswith('context'))
        model = network(values.shape[1])
        model.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True))
        return errors_for(model,values)
    import dae_model as legacy
    model = legacy.keras.models.load_model(folder/'model.keras',compile=False)
    return legacy.sensor_errors(model,inputs(frame,False).numpy())


def prepare(config,seed,frames,out):
    if config in NEW_IDS:
        return fit(config,seed,frames,out)
    folder = get_folder(config,seed,out)
    if not (folder/'ready.json').exists():
        import dae_model as legacy
        legacy.prepare_model(config,out,seed)
    ready = json.loads((folder/'ready.json').read_text())
    assert ready['manifest_sha256'] == baseline.sha256_file(folder/'manifest.json')
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['config_id']==config and manifest['seed']==seed
    for name,expected in manifest['artifact_sha256'].items():
        assert baseline.sha256_file(folder/name)==expected
    return folder


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    args=parser.parse_args()
    frames={s:read_frame(s) for s in ('train','validation')}
    for config in NEW_IDS:
        fit(config,42,frames,args.out)
