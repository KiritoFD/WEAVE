"""Two R3 deployment points: generate missing controls, then gate A0-only TRT."""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from .common import ROOT, read, sha, write

OUT = ROOT / 'runs/paper_evidence_r3/s3'
BUNDLE = ROOT / 'runs/deploy_bundle_v35'
POINTS = {'e': ('e_l075', 'e_only', .75), 'p': ('p_s072', 'e_to_p', .72)}
VARIANTS = ('optimized', 'a0trt')


def _paths(mode, variant):
    tag = f'{variant}_{POINTS[mode][0]}'
    return tag, OUT / 'raw' / tag, OUT / 'measured' / tag


def _contract(mode):
    tasks_path = ROOT / 'eval_protocol/tasks_750.json'
    spec = read(tasks_path)
    names = ['a0_encoder.pt', 's10b_decoder.pt', 'convnext_tiny.pth',
             'ecore.pt', 'k8_bank.pt', 'a3_priors.pt', 'tiny_tensors.pt']
    if mode == 'p':
        names.append('pcore.pt')
    return {
        'schema': 'r3_a0_only_test750_v1', 'mode': POINTS[mode][1],
        'knob': POINTS[mode][2], 'tasks_sha256': sha(tasks_path),
        'bundle_manifest_sha256': sha(BUNDLE / 'manifest.json'),
        'weights_sha256': {name: sha(BUNDLE / name) for name in names},
        'source_rgb_sha256': {s['source_rel_path']: sha(ROOT / s['source_rel_path'])
                              for s in spec['sources']},
        'noise': 'exp.deploy_v35.eval_gate._eval_eps_750; canonical task order',
        'decoder': 'frozen S10B PyTorch; scaled latent /0.18215; post_quant once',
        'solver': 'optimized host grid; midpoint startup; 6 steps',
        'compile_mode': '',
    }


def _valid_raw(path, contract):
    meta_path = path / 'meta.json'
    if not meta_path.is_file():
        return False
    meta = read(meta_path)
    if meta.get('generation_contract') != contract:
        return False
    tasks = read(ROOT / 'eval_protocol/tasks_750.json')['tasks']
    ids = [tid for b in meta['batches'] for tid in b['ids']]
    return (meta.get('n_tasks') == 750 and ids == [t['task_id'] for t in tasks]
            and all((path / b['file']).is_file() for b in meta['batches']))


def _validate_eval(path):
    rows = read(path)['rows']
    tasks = {t['task_id']: t for t in read(ROOT / 'eval_protocol/tasks_750.json')['tasks']}
    ids = [r['task_id'] for r in rows]
    if len(ids) != 750 or len(set(ids)) != 750 or set(ids) != set(tasks):
        raise ValueError(f'{path}: expected exactly the canonical 750 task IDs')
    for row in rows:
        task = tasks[row['task_id']]
        if bool(row['is_cross']) != bool(task['is_cross']):
            raise ValueError(f'{path}: wrong Cross/Same label: {row["task_id"]}')
        if row['src_stem'] != task['source_stem']:
            raise ValueError(f'{path}: wrong source cluster: {row["task_id"]}')
        if any(not math.isfinite(float(row[k])) for k in ('dino_c', 'dino_s', 'lpips', 'target_top1')):
            raise ValueError(f'{path}: non-finite metric')
    return rows


class A0Runner:
    """Inference-only TensorRT API; never import the removed INT8 calibrator."""

    def __init__(self, plan):
        import numpy as np
        import tensorrt as trt
        import torch
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'TensorRT cannot deserialize {plan}')
        self.ctx = self.engine.create_execution_context()
        self.dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype('rgb')))).dtype
        self.shape = tuple(self.ctx.get_tensor_shape('rgb'))
        out_type = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype('z_s')))).dtype
        self.output = torch.empty(tuple(self.ctx.get_tensor_shape('z_s')), device='cuda', dtype=out_type)

    def __call__(self, rgb):
        import torch
        n = rgb.shape[0]
        if n > self.shape[0]:
            raise ValueError(f'A0 batch {n} exceeds fixed TRT batch {self.shape[0]}')
        if n < self.shape[0]:
            rgb = torch.cat([rgb, rgb[:1].expand(self.shape[0] - n, -1, -1, -1)])
        value = rgb.to(dtype=self.dtype).contiguous()
        if tuple(value.shape) != self.shape:
            raise ValueError(f'A0 input shape {tuple(value.shape)} differs from {self.shape}')
        self.ctx.set_tensor_address('rgb', value.data_ptr())
        self.ctx.set_tensor_address('z_s', self.output.data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('A0 TensorRT execute_async_v3 failed')
        return self.output[:n].float().clone()


def _a0_runner(pipe, batch):
    import tensorrt as trt
    import torch
    from exp.deploy_v35 import OPT_OUT_DIR
    trt_dir = OPT_OUT_DIR / 'trt_engines'
    original = trt_dir / f'a0_b{batch}_fp16.plan'
    native = trt_dir / f'a0_b{batch}_fp16_{sys.platform}_trt{trt.__version__}.plan'
    for path in (original, native):
        if path.is_file():
            try:
                return A0Runner(path), path
            except Exception as exc:
                print(f'A0 engine incompatible, retaining {path}: {exc}', flush=True)
    # Serialized engines can be host/TRT-version specific; build a namespaced copy.
    trt_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = trt_dir / f'a0_b{batch}.onnx'
    if not onnx_path.exists():
        model = pipe.fast_a0.float().eval()
        export_batch = 4 if batch == 1 and fp16_flag is None else batch
        sample = torch.zeros(export_batch, 3, 512, 512, device='cuda')
        torch.onnx.export(model, (sample,), str(onnx_path), input_names=['rgb'],
                          output_names=['z_s'], opset_version=17, dynamo=False)
        model.to(dtype=pipe.a0_dtype)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    # TRT 11 uses graph tensor types instead of the removed FP16 builder flag.
    # Convert the entire FP32 graph, including scalar constants and IO, to
    # FP16; converting only weights or preserving FP32 IO leaves mixed-type
    # arithmetic that TRT 11 rejects.
    fp16_flag = getattr(trt.BuilderFlag, 'FP16', None)
    if fp16_flag is None:
        import onnx
        from onnxconverter_common import float16
        onnx_path = trt_dir / f'a0_b{batch}.onnx'
        typed_onnx = trt_dir / f'a0_b{batch}_input_fp16.onnx'
        if not typed_onnx.exists():
            graph = onnx.load(str(onnx_path))
            graph = float16.convert_float_to_float16(graph, keep_io_types=False)
            onnx.checker.check_model(graph)
            onnx.save(graph, str(typed_onnx))
        onnx_path = typed_onnx
    # Explicit batch is the default in current TRT releases.
    flag = getattr(trt.NetworkDefinitionCreationFlag, 'EXPLICIT_BATCH', None)
    network = builder.create_network(0 if flag is None else 1 << int(flag))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    if fp16_flag is not None:
        config.set_flag(fp16_flag)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(2.5 * 2**30))
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f'TensorRT A0 engine build failed: {onnx_path}')
    tmp = native.with_suffix('.plan.tmp')
    tmp.write_bytes(bytes(serialized))
    tmp.replace(native)
    return A0Runner(native), native


def _pipeline(mode, variant, batch, a0_batch=None):
    from exp.deploy_v35.pipeline import make_optimized_pipeline
    pipe = make_optimized_pipeline(BUNDLE, load_pcore=(mode == 'p'), compile_mode='', compile_batches=(batch,))
    engine = None
    if variant == 'a0trt':
        runner, engine = _a0_runner(pipe, a0_batch or batch)
        def encode(rgb):
            pipe.stats.a0_calls += 1
            return runner(rgb)
        pipe._encode_a0 = encode
        pipe.fast_a0 = pipe.a0 = None
    if mode == 'e':
        assert pipe.pcore is None and pipe.fast_pcore is None, 'E-only loaded P-Core'
    return pipe, engine


def generate(mode, variant, batch=4):
    import torch
    from exp.deploy_v35.eval_gate import generate_test750_arm
    contract = _contract(mode)
    tag, raw, measured = _paths(mode, variant)
    if _valid_raw(raw, contract):
        print(f'{tag}: verified cached raw 750', flush=True)
        return
    # A differently contracted completion marker is preserved, never trusted.
    if (raw / 'meta.json').is_file() or raw.exists():
        stamp = time.strftime('%Y%m%dT%H%M%S')
        raw.rename(raw.with_name(f'{raw.name}.superseded.{stamp}'))
    if (measured / 'eval.json').is_file():
        stamp = time.strftime('%Y%m%dT%H%M%S')
        (measured / 'eval.json').rename(measured / f'eval.superseded.{stamp}.json')
    pipe, engine = _pipeline(mode, variant, batch)
    with torch.inference_mode():
        generate_test750_arm(pipe, tag, raw.parent, mode=POINTS[mode][1],
                             knob=POINTS[mode][2], batch_size=batch)
    meta = read(raw / 'meta.json')
    meta.update(generation_contract=contract, variant=variant, engine=str(engine) if engine else None,
                engine_sha256=sha(engine) if engine else None)
    write(raw / 'meta.json', meta)
    if not _valid_raw(raw, contract):
        raise ValueError(f'{tag}: raw output incomplete after generation')
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def benchmark(mode, variant, batch):
    import numpy as np
    import torch
    from exp.deploy_v35.eval_gate import _eval_eps_750
    from exp.deploy_v35.parity import load_rgb01_from_rel
    start = time.perf_counter()
    # Windows B1 engines cannot be loaded by Linux TRT 11.4. Use the verified
    # Linux B4 plan and let A0Runner pad B1 requests; record this explicitly.
    a0_engine_batch = 4 if variant == 'a0trt' and batch == 1 else batch
    pipe, engine = _pipeline(mode, variant, batch, a0_batch=a0_engine_batch)
    init_ms = (time.perf_counter() - start) * 1000
    tasks = read(ROOT / 'eval_protocol/tasks_750.json')['tasks'][:batch]
    rgb = torch.stack([load_rgb01_from_rel(t['source_rel_path']) for t in tasks])
    tids = torch.tensor([t['target_style_id'] for t in tasks], device='cuda')
    eps = _eval_eps_750(batch).cuda()
    def step():
        value = rgb.to('cuda')
        if mode == 'e':
            result = pipe.run_e_only(value, tids, POINTS[mode][2], eps, use_a3=False)
        else:
            result = pipe.run_e_to_p(value, tids, POINTS[mode][2], eps)
        return result.float().cpu()
    with torch.inference_mode():
        t0 = time.perf_counter(); step(); torch.cuda.synchronize()
        first_ms = (time.perf_counter() - t0) * 1000
        for _ in range(6):
            step()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(20):
            t0 = time.perf_counter(); step(); torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    result = {'mode': mode, 'knob': POINTS[mode][2], 'variant': variant, 'batch': batch,
              'a0_engine_batch': a0_engine_batch if variant == 'a0trt' else None,
              'a0_input_padding': (a0_engine_batch - batch) if variant == 'a0trt' else 0,
              'a0_engine_batch': a0_engine_batch if variant == 'a0trt' else None,
              'a0_input_padding': (a0_engine_batch - batch) if variant == 'a0trt' else 0,
              'scope': 'resident host float32 RGB->host float32 RGB; includes H2D/D2H; no disk IO',
              'source_cache': 'warm in-memory per-source cache, matching canonical generation behavior',
              'warmup': 6, 'repetitions': 20, 'init_ms': init_ms, 'first_call_ms': first_ms,
              'p50_batch_ms': float(np.percentile(times, 50)), 'p95_batch_ms': float(np.percentile(times, 95)),
              'ms_img': float(np.percentile(times, 50)) / batch,
              'ips': 1000 * batch / float(np.percentile(times, 50)),
              'peak_allocated_gb': torch.cuda.max_memory_allocated() / 2**30,
              'hardware': torch.cuda.get_device_name(), 'stats': pipe.stats.as_dict(),
              'engine_sha256': sha(engine) if engine else None, 'generation_contract': _contract(mode)}
    write(OUT / 'speed' / f'{variant}_{POINTS[mode][0]}_b{batch}.json', result)
    print(json.dumps(result, indent=2), flush=True)


def _spawn(*args):
    subprocess.run([sys.executable, '-u', '-m', 'exp.paper_evidence.deploy_s3', *args], cwd=ROOT, check=True)


def run(mode, batch=4, speed=True):
    from exp.deploy_v35.eval_gate import paired_cluster_bootstrap
    from src.eval.runner import run_measure_batch_subprocess
    contract = _contract(mode)
    items = []
    for variant in VARIANTS:
        tag, raw, measured = _paths(mode, variant)
        if not _valid_raw(raw, contract):
            _spawn('--mode', mode, '--stage', 'generate', '--variant', variant, '--batch', str(batch))
        if not _valid_raw(raw, contract):
            raise RuntimeError(f'{tag}: generation did not produce complete raw results')
        measured.mkdir(parents=True, exist_ok=True)
        items.append((raw, measured, tag))
    # Generation process exits before the isolated referee loads its models.
    force_measure = any(
        not (measured / 'eval.json').is_file()
        or (measured / 'eval.json').stat().st_mtime < (raw / 'meta.json').stat().st_mtime
        for raw, measured, _ in items
    )
    run_measure_batch_subprocess(items, write_png=False, micro_batch=batch, force=force_measure)
    control = items[0][1] / 'eval.json'
    candidate = items[1][1] / 'eval.json'
    _validate_eval(control); _validate_eval(candidate)
    ci = paired_cluster_bootstrap(candidate, control, n_boot=2000)
    out = {'mode': mode, 'tag': POINTS[mode][0], 'variant': 'a0trt',
           'protocol': 'Canonical test750; paired 150-source bootstrap; A0-only TRT FP16; S10B PyTorch.',
           'generation_contract': contract, 'candidate': str(candidate), 'control': str(control),
           'source_sha256': {'candidate': sha(candidate), 'control': sha(control)},
           'paired_bootstrap': ci, 'checks': ci['checks'], 'gate': ci['status']}
    write(OUT / f'deploy_{mode}_{POINTS[mode][0]}.json', out)
    if speed:
        for variant in VARIANTS:
            for bs in (1, 4):
                dest = OUT / 'speed' / f'{variant}_{POINTS[mode][0]}_b{bs}.json'
                if not dest.is_file() or read(dest).get('generation_contract') != contract:
                    _spawn('--mode', mode, '--stage', 'bench', '--variant', variant, '--batch', str(bs))
        out['speed'] = {p.stem: read(p) for p in sorted((OUT / 'speed').glob(f'*_{POINTS[mode][0]}_b*.json'))}
    write(OUT / f'deploy_{mode}_{POINTS[mode][0]}.json', out)
    write(OUT / 'deploy_quality_gates.json', {m: read(OUT / f'deploy_{m}_{POINTS[m][0]}.json')
          for m in POINTS if (OUT / f'deploy_{m}_{POINTS[m][0]}.json').is_file()})
    if (OUT / 'speed').exists():
        write(OUT / 'speed_3060_r3.json', {p.stem: read(p) for p in sorted((OUT / 'speed').glob('*.json'))})
    print(json.dumps(out, indent=2), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=POINTS, required=True)
    parser.add_argument('--stage', choices=['all', 'generate', 'bench'], default='all')
    parser.add_argument('--variant', choices=VARIANTS, default='a0trt')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--no-speed', action='store_true')
    args = parser.parse_args()
    if args.stage == 'generate':
        generate(args.mode, args.variant, args.batch)
    elif args.stage == 'bench':
        benchmark(args.mode, args.variant, args.batch)
    else:
        run(args.mode, args.batch, speed=not args.no_speed)


if __name__ == '__main__':
    main()
