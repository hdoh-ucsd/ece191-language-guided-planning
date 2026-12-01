#!/usr/bin/env python3
"""Persistent MTR predictor for the closed loop. Runs INSIDE the mtr container (working directory
/opt/valeo4cast/UniTraj/unitraj, as compose sets it): loads the model and the checkpoint once, then serves
requests from a directory on the shared mount until a `stop` file appears.

    python3 closed_loop_server.py /mnt/scenarionet/closed_loop_server [--ckpt PATH] [--idle-s 1800]

Protocol (files, so the host needs nothing but the mount):
    <dir>/ready                       written once the model is loaded
    <dir>/requests/<id>.json          {"database": "/mnt/scenarionet/<db>", "file": "sd_nuplan_v1.1_<sid>.pkl",
                                       "object_id": "ego", "step": 55}
    <dir>/results/<id>.pt             the prediction of that object at that step, predict.py's fields
    <dir>/results/<id>.error          the traceback when the request failed
    <dir>/stop                        the server exits (also after --idle-s seconds without a request)

One request = UniTraj's preprocessing of the scenario (every target at every 5th step, as the cached pipeline
does), the samples of the requested object at the requested step, and the model's predict_step on them. No cache
is written. Predictions equal the batch pipeline's: same dataset code, same checkpoint, same NMS.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.append('./models/mtr/ops/')
sys.path.append('./')

import numpy as np
import torch

torch.set_float32_matmul_precision('medium')

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from scenarionet.common_utils import read_dataset_summary, read_scenario

from datasets import build_dataset       # noqa: F401  (import side effects: the dataset registry)
from datasets.MTR_dataset import MTRDataset
from models import build_model
from utils.utils import set_seed

OVERRIDES = ['devices=[0]', 'method.eval_batch_size=8', 'load_num_workers=0', 'debug_max_nb_scenarios=1',
             'debug_challenge=false', 'drop_no_future=false', 'overwrite_cache=false']


def find_checkpoint(root='/mnt/weights'):
    for p in Path(root).rglob('checkpoint_for_val_test.ckpt'):
        return str(p)
    raise SystemExit(f'no checkpoint_for_val_test.ckpt below {root}')


def build(ckpt_path):
    with initialize_config_dir(config_dir=str((Path.cwd() / 'configs').resolve()), version_base=None):
        cfg = compose(config_name='challenge_config_noisy_val', overrides=OVERRIDES + [f'ckpt_path={ckpt_path}'])
    set_seed(cfg.seed)
    OmegaConf.set_struct(cfg, False)
    cfg = OmegaConf.merge(cfg, cfg.method)
    cfg['eval'] = True
    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt.get('state_dict', ckpt)
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval()
    ds = MTRDataset.__new__(MTRDataset)          # the preprocessing methods without load_data()
    ds.config, ds.is_validation, ds.data_path = cfg, True, list(cfg.val_data_path)
    ds.refined_pasts, ds.data_chunk_size, ds.data_loaded_memory = None, 8, []
    return cfg, model, ds


def samples_for(ds, database, file_name, object_id, step):
    _, _, mapping = read_dataset_summary(database)
    scenario = read_scenario(database, mapping, file_name)
    out = ds.process(ds.preprocess(scenario), None, None)
    if out is None:
        raise RuntimeError('no valid prediction samples in the scenario')
    out = ds.postprocess(out)
    hits = [s for s in out if str(s['center_objects_id']) == str(object_id) and int(s['current_time_indices']) == int(step)]
    if not hits:
        have = sorted({int(s['current_time_indices']) for s in out if str(s['center_objects_id']) == str(object_id)})
        raise RuntimeError(f'no sample of {object_id} at step {step}; steps with a sample: {have}')
    return hits


def to_cuda(batch):
    d = batch['input_dict']
    for k, v in d.items():
        if torch.is_tensor(v):
            d[k] = v.cuda()
    return batch


@torch.inference_mode()
def predict(model, ds, samples):
    batch = to_cuda(ds.collate_fn([samples]))
    _, _, preds = model.predict_step(batch, 0)
    return preds


def serve(root: Path, ckpt_path, idle_s: float):
    root = Path(root)
    req_dir, res_dir = root / 'requests', root / 'results'
    for d in (req_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    for stale in (root / 'ready', root / 'stop'):
        if stale.exists():
            stale.unlink()
    t0 = time.time()
    cfg, model, ds = build(ckpt_path)
    print(f'server: model ready in {time.time() - t0:.0f} s', flush=True)
    (root / 'ready').write_text(json.dumps({'ckpt': ckpt_path, 'load_s': time.time() - t0}), encoding='utf-8')
    last = time.time()
    while True:
        if (root / 'stop').exists():
            print('server: stop requested', flush=True)
            break
        if time.time() - last > idle_s:
            print(f'server: idle for {idle_s:.0f} s, exiting', flush=True)
            break
        reqs = sorted(req_dir.glob('*.json'))
        if not reqs:
            time.sleep(0.1)
            continue
        for rq in reqs:
            rid = rq.stem
            t1 = time.time()
            try:
                r = json.loads(rq.read_text(encoding='utf-8'))
                hits = samples_for(ds, r['database'], r['file'], r.get('object_id', 'ego'), int(r['step']))
                preds = predict(model, ds, hits)
                pred = preds[0]
                pred['pred_file'] = f'{pred["scenario_id"]}___{pred["object_id"]}___{int(pred["current_time_index"])}___.pt'
                pred['server_seconds'] = time.time() - t1
                tmp = res_dir / f'{rid}.pt.tmp'
                torch.save(pred, tmp)
                os.replace(tmp, res_dir / f'{rid}.pt')
                print(f'server: {rid} step {r["step"]} in {time.time() - t1:.1f} s', flush=True)
            except Exception:
                (res_dir / f'{rid}.error').write_text(traceback.format_exc(), encoding='utf-8')
                print(f'server: {rid} FAILED\n{traceback.format_exc()}', flush=True)
            finally:
                rq.unlink(missing_ok=True)
                last = time.time()
    for f in ('ready', 'stop'):
        (root / f).unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', type=Path, help='request directory on the shared mount')
    ap.add_argument('--ckpt', default=None, help='checkpoint (default: checkpoint_for_val_test.ckpt below /mnt/weights)')
    ap.add_argument('--idle-s', type=float, default=1800.0, help='exit after this long without a request')
    a = ap.parse_args()
    serve(a.root, a.ckpt or find_checkpoint(), a.idle_s)


if __name__ == '__main__':
    main()
