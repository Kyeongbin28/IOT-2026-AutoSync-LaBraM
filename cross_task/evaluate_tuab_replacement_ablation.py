"""Freeze a completed replacement matrix, then evaluate full TUAB VAL/TEST.

Default preparation reads checkpoint/provenance files and manifest/file-name
inventories only. It never opens a TEST EEG array. An explicit execution with
the frozen plan SHA is a separate phase after all training/model selection.
No optimizer, training, threshold search, or model selection exists here.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

MODES = ('baseline', 'continued_lora', 'delete', 'pointwise', 'temporal', 'permuted_temporal')
SEEDS = (0, 1, 2)
SPLITS = ('val', 'test')
CONTRASTS = ('pointwise', 'permuted_temporal', 'continued_lora', 'delete')
VERSION = 'tuab-replacement-frozen-full-evaluation-v1'
EXPECTED_PROTOCOL = 'e37a2723ad1310c1680fb9c348dc87d4e5d5ab7d3c1fece8bb90be82115f33a7'
TRAINER_MODULE = 'run_tuab_replacement_ablation'
METRICS = ('balanced_accuracy', 'roc_auc', 'average_precision')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def utc():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def validate_matrix(registry):
    require(registry.get('complete') is True and registry.get('frozen') is True
            and registry.get('resources_complete') is True,
            'All training, selection and TRAIN resource profiles must be complete/frozen first')
    rows = registry.get('models', [])
    keys = [(r['seed'], r['mode']) for r in rows]
    require(len(keys) == len(set(keys)) == 18
            and set(keys) == {(s, m) for s in SEEDS for m in MODES},
            'All three fixed seeds and all six arms required, without duplicate/selected winners')
    for row in rows:
        require(type(row['selected_step']) is int and row['selected_step'] in (0, 200, 400, 800),
                'A checkpoint must already be selected by the frozen sampled-VAL rule')
        info = row['selected_checkpoint']
        require(info['format'] in ('original_lora_source', 'pilot_temporal_v1', 'replacement_ablation_v1')
                and len(info['sha256']) == 64 and Path(info['path']).is_absolute(),
                'Explicit hash-pinned absolute checkpoint and known reconstruction format required')
    for seed in SEEDS:
        sites = {tuple(r['selected_blocks_zero_based']) for r in rows if r['seed'] == seed}
        require(len(sites) == 1, 'All six arms must use the same predeclared sites within a source parent')
        pair = next(iter(sites))
        require(len(pair) == 2 and tuple(sorted(set(pair))) == pair
                and all(1 <= i <= 10 for i in pair) and pair[1]-pair[0] >= 2,
                'Two nonadjacent internal native sites are required')
    return sorted(rows, key=lambda r: (r['seed'], MODES.index(r['mode'])))


def guards_from_registry(registry, registry_path, repo):
    protected = {str(Path(registry_path).resolve()): digest(registry_path)}
    for key in ('ablation_plan', 'ablation_report', 'source_registry'):
        info = registry[key]
        protected[str(Path(info['path']).resolve())] = info['sha256']
    for key in ('native_code_sha256', 'code_sha256', 'source_files_sha256'):
        for name, sha in registry[key].items():
            path = Path(name)
            if not path.is_absolute():
                require(key == 'native_code_sha256', 'Non-native source guards must use absolute paths: '+name)
                path = (Path(repo)/path).resolve()
                require(Path(repo).resolve() in path.parents, 'Relative native source escaped the checkout')
            require(str(path) not in protected or protected[str(path)] == sha,
                    'Conflicting guard for '+str(path))
            protected[str(path)] = sha
    for row in registry['models']:
        for key in ('selected_checkpoint', 'job_results', 'job_plan'):
            if key in row:
                info = row[key]
                path = str(Path(info['path']).resolve())
                require(path not in protected or protected[path] == info['sha256'],
                        'Conflicting checkpoint/job guard for '+path)
                protected[path] = info['sha256']
    protected[str(Path(__file__).resolve())] = digest(__file__)
    return protected


def verify_guards(protected):
    for name, sha in protected.items():
        path = Path(name)
        require(path.is_file() and digest(path) == sha, 'Frozen artifact changed: '+name)


def array_hash(array):
    x = np.ascontiguousarray(array)
    require(x.dtype.kind != 'O', 'Object arrays are not portable evidence')
    h = hashlib.sha256()
    h.update(str(x.dtype).encode()); h.update(json.dumps(list(x.shape)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def identifiers(windows):
    return {'source_native_indices': np.arange(len(windows), dtype=np.int64),
        'window_ids': np.asarray([hashlib.sha256(w['filename'].encode()).hexdigest() for w in windows]),
        'patient_ids': np.asarray([w['patient_id'] for w in windows]),
        'recording_ids': np.asarray([w['recording_id'] for w in windows]),
        'segment_indices': np.asarray([w['segment_index'] for w in windows], dtype=np.int64),
        'labels': np.asarray([w['label'] for w in windows], dtype=np.int64)}


def inventory_signature(files, windows, file_hash):
    ids = identifiers(windows)
    return {'windows': len(files), 'patients': len(set(ids['patient_ids'].tolist())),
        'recordings': len(set(ids['recording_ids'].tolist())),
        'file_list_sha256': file_hash(files),
        'identifier_arrays_sha256': {k: array_hash(v) for k, v in ids.items()},
        'class_window_counts': {str(k): int(np.sum(ids['labels'] == k)) for k in (0, 1)}}


def binary_metrics(labels, probabilities):
    from sklearn.metrics import (accuracy_score, average_precision_score,
        balanced_accuracy_score, confusion_matrix, precision_recall_curve, roc_auc_score, auc)
    y, p = np.asarray(labels), np.asarray(probabilities)
    require(y.shape == p.shape and y.ndim == 1 and set(y.tolist()) == {0, 1}
            and np.isfinite(p).all() and bool(((p >= 0) & (p <= 1)).all()),
            'Finite aligned probabilities and both binary labels required')
    prediction = p >= .5
    precision, recall, _ = precision_recall_curve(y, p)
    return {'accuracy': float(accuracy_score(y, prediction)),
        'balanced_accuracy': float(balanced_accuracy_score(y, prediction)),
        'roc_auc': float(roc_auc_score(y, p)),
        'average_precision': float(average_precision_score(y, p)),
        'pr_auc': float(auc(recall, precision)),
        'confusion': confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def recording_metrics(ids, probabilities):
    records, inverse = np.unique(ids['recording_ids'], return_inverse=True)
    counts = np.bincount(inverse)
    positive = np.bincount(inverse, weights=ids['labels'])
    require(np.all((positive == 0) | (positive == counts)), 'A recording must have one inherited label')
    labels = (positive > 0).astype(np.int64)
    scores = np.bincount(inverse, weights=probabilities)/counts
    return {'unit': 'recording', 'aggregation': 'arithmetic mean of all window probabilities',
        'recordings': len(records), 'metrics': binary_metrics(labels, scores)}


def draw_patient_counts(patient_ids, resamples=2000, seed=5701):
    patients, inverse = np.unique(patient_ids, return_inverse=True)
    require(resamples == 2000 and seed == 5701 and len(patients) > 1,
            'Fixed2000 paired patient-cluster resamples with RNG5701 required')
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(patients), size=(resamples, len(patients)))
    counts = np.zeros((resamples, len(patients)), dtype=np.int32)
    np.add.at(counts, (np.arange(resamples)[:, None], draws), 1)
    return patients, inverse, counts


def weighted_metric_draws(labels, probabilities, patient_inverse, patient_counts, chunk=32):
    """Cluster bootstrap metrics, preserving probability ties for AUROC/AP.

    Each patient's complete set of windows receives its resampling multiplicity.
    Sorting/group boundaries are reused; window order is never resampled as if
    windows were independent observations.
    """
    y, p = np.asarray(labels, dtype=np.int64), np.asarray(probabilities, dtype=np.float64)
    require(y.shape == p.shape == patient_inverse.shape and set(y.tolist()) == {0, 1}
            and patient_counts.ndim == 2 and np.isfinite(p).all(), 'Invalid paired bootstrap arrays')
    order = np.argsort(-p, kind='stable')
    ordered_p, ordered_y = p[order], y[order]
    starts = np.r_[0, np.flatnonzero(ordered_p[1:] != ordered_p[:-1])+1]
    group_patients = patient_inverse[order]
    predictions = p >= .5
    patients = patient_counts.shape[1]
    pos_per_patient = np.bincount(patient_inverse, weights=y, minlength=patients)
    neg_per_patient = np.bincount(patient_inverse, weights=1-y, minlength=patients)
    tp_per_patient = np.bincount(patient_inverse, weights=y*predictions, minlength=patients)
    tn_per_patient = np.bincount(patient_inverse, weights=(1-y)*(~predictions), minlength=patients)
    result = np.empty((len(patient_counts), 3), dtype=np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        total_pos, total_neg = patient_counts@pos_per_patient, patient_counts@neg_per_patient
        result[:, 0] = .5*((patient_counts@tp_per_patient)/total_pos
                           +(patient_counts@tn_per_patient)/total_neg)
        for begin in range(0, len(patient_counts), chunk):
            stop = min(begin+chunk, len(patient_counts))
            weights = patient_counts[begin:stop, group_patients].astype(np.float64)
            pos_group = np.add.reduceat(weights*ordered_y, starts, axis=1)
            neg_group = np.add.reduceat(weights*(1-ordered_y), starts, axis=1)
            cumulative_pos = np.cumsum(pos_group, axis=1)
            cumulative_total = cumulative_pos+np.cumsum(neg_group, axis=1)
            result[begin:stop, 1] = np.sum(neg_group*(cumulative_pos-.5*pos_group), axis=1)/(
                total_pos[begin:stop]*total_neg[begin:stop])
            precision = np.divide(cumulative_pos, cumulative_total,
                out=np.zeros_like(cumulative_pos), where=cumulative_total > 0)
            result[begin:stop, 2] = np.sum(pos_group*precision, axis=1)/total_pos[begin:stop]
    return result


def paired_bootstrap(ids, probabilities, metrics_by_model):
    patients, inverse, counts = draw_patient_counts(ids['patient_ids'])
    relevant = ('temporal', *CONTRASTS)
    draws = {}
    for seed in SEEDS:
        for mode in relevant:
            draws[(seed, mode)] = weighted_metric_draws(ids['labels'], probabilities[(seed, mode)], inverse, counts)
    contrasts = {}
    for other in CONTRASTS:
        delta = np.mean([draws[(s, 'temporal')]-draws[(s, other)] for s in SEEDS], axis=0)
        valid = np.isfinite(delta).all(axis=1)
        require(valid.sum() > 1900, 'Too many single-class/invalid patient resamples')
        entries = {}
        for column, metric in enumerate(METRICS):
            point = float(np.mean([metrics_by_model[(s, 'temporal')][metric]
                -metrics_by_model[(s, other)][metric] for s in SEEDS]))
            low, high = np.quantile(delta[valid, column], (.025, .975))
            entries[metric] = {'mean_paired_difference': point,
                'patient_cluster_percentile_CI95': [float(low), float(high)],
                'valid_resamples': int(valid.sum())}
        contrasts['temporal_minus_'+other] = entries
    return {'resamples': 2000, 'RNG_seed': 5701, 'patient_clusters': len(patients),
        'paired_patient_draw_counts_SHA256': array_hash(counts), 'contrasts': contrasts,
        'estimand': 'Mean of the three seed-specific metric differences, conditional on the three frozen trained seeds; resample patients with all of their recordings/windows together.',
        'primary_contrast': 'temporal_minus_pointwise / balanced_accuracy',
        'secondary_contrasts': 'temporal-minus-permuted/continued/delete and AUROC/AP are exploratory, without multiplicity adjustment.',
        'limits': 'Percentile bootstrap describes patient sampling variation conditional on three original teacher-adaptation source models. Bridge/recovery RNG is fixed across the protocol, so these are not three independent recovery optimization seeds. Repeated windows, timing calls, and bootstrap draws are not independent trained models. No multiple-comparison-adjusted confirmatory significance claim.'}


def validate_output(output, data_root, registry_path, repo):
    output = Path(output).resolve()
    for protected in (Path(data_root).resolve(), Path(registry_path).parent.resolve(), HERE):
        require(output != protected and protected not in output.parents and output not in protected.parents,
                'Evaluation output cannot contain/overwrite data, training artifacts, or code')
    require(output != Path(repo).resolve() and output not in Path(repo).resolve().parents,
            'Output cannot contain or overwrite the native checkout root')
    return output


def prepare(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from export_recording_probabilities import inventory, file_hash
    args.registry, args.repo, args.data_root = (p.resolve() for p in (args.registry, args.repo, args.data_root))
    args.output = validate_output(args.output, args.data_root, args.registry, args.repo)
    require(not args.output.exists(), 'Fresh evaluation output required; preserve frozen prior plans/results')
    registry = read(args.registry)
    rows = validate_matrix(registry)
    protected = guards_from_registry(registry, args.registry, args.repo)
    verify_guards(protected)
    training_report = read(registry['ablation_report']['path'])
    require(training_report.get('complete') is True and training_report.get('resources_complete') is True,
            'The registry must bind an actually completed training/resource report')
    protocol_path = Path(registry['protocol']['path'])
    require(canonical_hash(read(protocol_path)) == EXPECTED_PROTOCOL
            and registry['protocol']['canonical_sha256'] == EXPECTED_PROTOCOL,
            'Original protocol canonical identity differs')
    protected[str(protocol_path.resolve())] = digest(protocol_path)
    source_registry = read(registry['source_registry']['path'])
    manifest_path = args.data_root/'tuab_manifest.json'
    require(digest(manifest_path) == source_registry['manifest_sha256'], 'Dataset manifest changed')
    protected[str(manifest_path)] = digest(manifest_path)
    manifest = read(manifest_path)
    split_info = {}
    for split in SPLITS:
        files, windows, _ = inventory(args.data_root, manifest, split)
        signature = inventory_signature(files, windows, file_hash)
        expected = source_registry['dataset_splits'][split]
        require(signature['windows'] == expected['sample_count']
                and signature['file_list_sha256'] == expected['file_list_sha256'],
                'Full split inventory differs: '+split)
        require(signature['windows'] == {'val':72180, 'test':36945}[split]
                and signature['patients'] == {'val':416, 'test':253}[split],
                'Expected native TUABv3.0.1 full VAL/TEST cohort')
        split_info[split] = signature
    sys.path.insert(0, str(args.repo))
    trainer = importlib.import_module(TRAINER_MODULE)
    require(Path(trainer.__file__).resolve().parent == HERE, 'Unexpected reconstruction helper location')
    protected[str(Path(trainer.__file__).resolve())] = digest(trainer.__file__)
    models = []
    for row in rows:
        model, proof = trainer.reconstruct_selected_model(row, Path(registry['source_registry']['path']))
        require(all(p.device.type == 'cpu' for p in model.parameters()), 'Preparation may only construct CPU models')
        models.append({'seed':row['seed'], 'mode':row['mode'], 'row':row, 'construction_proof':proof,
            'total_parameters':sum(p.numel() for p in model.parameters()),
            'native_block_class_sequence':[type(b).__name__ for b in model.blocks]})
        del model; gc.collect()
    verify_guards(protected)
    plan = {'version':VERSION, 'complete':True, 'frozen':True, 'created_utc':utc(),
        'training_registry':str(args.registry), 'training_registry_sha256':digest(args.registry),
        'original_source_registry':str(Path(registry['source_registry']['path']).resolve()),
        'repo':str(args.repo), 'data_root':str(args.data_root), 'output':str(args.output),
        'models':models, 'source_seeds':list(SEEDS), 'modes':list(MODES), 'splits':list(SPLITS),
        'source_seed_scope':'Three original teacher-adaptation parents0/1/2; local bridge and recovery RNG are fixed by the shared training protocol, not three independent recovery RNG repeats.',
        'split_signatures':split_info, 'protected_artifacts_sha256':protected,
        'batch_size':128, 'threads':4, 'threshold':.5,
        'precision':{'attention_backend':'sdpa','AMP_dtype':'float16','TF32':False,
                     'deterministic_algorithms':True,'cuDNN_benchmark':False},
        'data_access':'Default preparation reads manifest/file names and checkpoint provenance only; it does not instantiate a TEST dataset or open any TEST EEG array. Execution may cache one split of original native float32 waveforms in CPU RAM, if available RAM exceeds twice the exact waveform-array bytes; otherwise streams native loader batches. No raw EEG disk cache.',
        'preparation_TEST_EEG_arrays_opened':False, 'preparation_TEST_model_predictions_computed':False,
        'all_model_selection_complete_before_evaluation':True,
        'full_VAL_role':'Development-only full-cohort characterization; its reused2048-window subset selected checkpoints.',
        'TEST_role':'Single frozen all18-model comparison for the new methods. Original baseline TEST performance was previously seen; do not describe the entire TEST corpus as globally pristine.',
        'prior_selection_batch_size':64,
        'numeric_scope':'Full evaluation commonB128/nativeSDPA/FP16. Earlier sampled selection usedB64, and original historical baselines may use manual attention; bitwise equality with those historical predictions is not promised or used for model selection.',
        'bootstrap':{'patient_clusters':True,'paired_all_models_and_seeds':True,'resamples':2000,'RNG_seed':5701,
            'contrasts':['temporal_minus_'+m for m in CONTRASTS],'metrics':list(METRICS),
            'estimand':'Mean of per-seed paired metric differences conditional on the three selected optimization seeds; 95% percentile intervals over patient clusters.'},
        'no_training_optimizer_threshold_search_or_model_selection':True,
        'resources':'All matched resource profiles were completed in the TRAIN runner before registry freezing. This evaluator performs no optimizer updates or new resource-training profiles.',
        'execution_requires_frozen_plan_SHA':True, 'manuscript_modified':False}
    args.output.mkdir(parents=True)
    path = args.output/'evaluation-plan.json'
    write(path, plan)
    print(json.dumps({'phase':'CPU_frozen_plan_only','plan':str(path),'plan_sha256':digest(path),
        'models':18,'TEST_EEG_arrays_opened':False,'GPU_started':False}, ensure_ascii=False), flush=True)
    return plan


def available_ram_bytes():
    if Path('/proc/meminfo').exists():
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])*1024
    return 0


def cache_split(dataset, ids):
    needed = len(dataset)*23*2000*np.dtype(np.float32).itemsize
    available = available_ram_bytes()
    if available <= 2*needed:
        return None, {'CPU_waveform_cache':False, 'reason':'available_RAM_not_more_than_twice_waveform_bytes',
                      'available_RAM_bytes':available,'requested_waveform_bytes':needed}
    waves = np.empty((len(dataset),23,2000), dtype=np.float32)
    start = time.perf_counter()
    for i in range(len(dataset)):
        eeg, label = dataset[i]
        require(label == ids['labels'][i] and eeg.shape == (23,2000), 'Native cache order/label/shape differs')
        waves[i] = eeg.numpy()
        if (i+1) % 8192 == 0:
            print(json.dumps({'phase':'CPU_split_cache','windows':i+1,'total':len(dataset)}),flush=True)
    require(np.isfinite(waves).all(), 'Native waveform cache contains nonfinite data')
    return waves, {'CPU_waveform_cache':True,'raw_disk_cache_created':False,
        'available_RAM_bytes':available,'waveform_bytes':needed,'loading_wall_seconds':time.perf_counter()-start}


def predict(model, dataset, waves, ids, channels, batch_size):
    import torch
    probabilities = np.empty(len(dataset), dtype=np.float32)
    start = time.perf_counter()
    loader = None if waves is not None else iter(torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False))
    with torch.inference_mode():
        for begin in range(0,len(dataset),batch_size):
            end = min(begin+batch_size,len(dataset))
            if waves is None:
                eeg, labels = next(loader)
                require(np.array_equal(labels.numpy(),ids['labels'][begin:end]), 'Streaming labels/order differ')
            else:
                eeg = torch.from_numpy(waves[begin:end])
            eeg = eeg.float().cuda()/100.
            eeg = eeg.reshape(end-begin,23,10,200)
            with torch.amp.autocast('cuda',dtype=torch.float16):
                logits = model(eeg,input_chans=channels).reshape(-1)
            probabilities[begin:end] = torch.sigmoid(logits).float().cpu().numpy()
            del eeg,logits
    torch.cuda.synchronize()
    binary_metrics(ids['labels'],probabilities)
    return probabilities,time.perf_counter()-start


def set_retained_sdpa(model):
    """Native setter assumes every block has attention; replacement blocks do not."""
    retained = 0
    for block in model.blocks:
        attention = getattr(block, 'attn', None)
        if attention is not None:
            require(hasattr(attention, 'attention_backend'), 'Unknown native attention backend interface')
            attention.attention_backend = 'sdpa'
            retained += 1
    require(retained in (10, 12), 'Expected ten or twelve retained native attention blocks')
    return retained


def analysis_from_exports(plan, report, output):
    for split in SPLITS:
        rows = [r for r in report['runs'] if r['split'] == split]
        require(len(rows)==18, 'Every frozen model must be evaluated before bootstrap')
        shared, probabilities, metrics = None, {}, {}
        for row in rows:
            path=Path(row['prediction_file']['path'])
            require(digest(path)==row['prediction_file']['sha256'],'Export changed before analysis')
            with np.load(path,allow_pickle=False) as z:
                ids={k:np.array(z[k],copy=True) for k in plan['split_signatures'][split]['identifier_arrays_sha256']}
                require(all(array_hash(v)==plan['split_signatures'][split]['identifier_arrays_sha256'][k]
                            for k,v in ids.items()),'Prediction identifiers differ from frozen full cohort')
                if shared is None:shared=ids
                else:require(all(np.array_equal(v,shared[k]) for k,v in ids.items()),'Models are not paired on the same windows')
                key=(row['seed'],row['mode'])
                probabilities[key]=np.array(z['probabilities'],copy=True)
                metrics[key]=binary_metrics(ids['labels'],probabilities[key])
                require(metrics[key]==row['window_metrics'],'Export metric replay differs')
        report.setdefault('patient_cluster_bootstrap',{})[split]=paired_bootstrap(shared,probabilities,metrics)
        summaries=[]
        for mode in MODES:
            summary={'mode':mode,'original_teacher_adaptation_seeds':list(SEEDS),
                'number_of_trained_source_parents':3,
                'recovery_RNG_scope':'Shared fixed bridge/recovery RNG; these are not three independently randomized recovery runs.'}
            for metric in ('accuracy',*METRICS,'pr_auc'):
                values=np.asarray([metrics[(s,mode)][metric] for s in SEEDS])
                summary[metric+'_mean']=float(values.mean())
                summary[metric+'_SD_across_three_source_parents']=float(values.std(ddof=1))
            summaries.append(summary)
        report.setdefault('summaries',{})[split]=summaries
        write(output/'evaluation-results.json',report)
        print(json.dumps({'phase':'patient_bootstrap_complete','split':split,'resamples':2000}),flush=True)


def execute(args):
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    args.output=args.output.resolve()
    path=args.output/'evaluation-plan.json'
    require(args.plan_sha256 is not None and digest(path)==args.plan_sha256,
            'Execution must explicitly bind the previously frozen complete plan SHA')
    plan=read(path)
    require(plan['complete'] is True and plan['frozen'] is True and plan['version']==VERSION
            and plan['output']==str(args.output),'Invalid frozen evaluation plan')
    require(HERE==Path('/workspace/iot/cross_task') and Path(plan['repo'])==Path('/workspace/iot/LaBraM')
            and socket.gethostname()=='ORIGINAL_AUTHORIZED_CONTAINER_NOT_DISTRIBUTED','Execution only in the exact owned original authorized workspace container')
    verify_guards(plan['protected_artifacts_sha256'])
    require(not (args.output/'evaluation-results.json').exists(),'No implicit repeat or model-dependent re-evaluation')
    from export_recording_probabilities import CHANNELS,check_alignment,inventory,file_hash,idle_gpu
    idle_gpu()
    import torch
    sys.path.insert(0,plan['repo'])
    native=importlib.import_module('run_class_finetuning')
    utils=importlib.import_module('utils')
    trainer=importlib.import_module(TRAINER_MODULE)
    require(Path(native.__file__).resolve().parent==Path(plan['repo']),'Unexpected native checkout')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    data_root=Path(plan['data_root']);manifest=read(data_root/'tuab_manifest.json')
    report={'version':VERSION,'complete':False,'predictions_complete':False,'started_utc':utc(),
        'plan_sha256':args.plan_sha256,'source_training_registry_sha256':plan['training_registry_sha256'],
        'model_selection_completed_before_evaluation':True,'no_training_or_model_selection':True,
        'threshold':.5,'batch_size':128,'precision':plan['precision'],'runs':[],
        'TEST_EEG_arrays_opened':False,'test_evaluated':False,'split_loading':{},
        'historical_baseline_TEST_previously_seen':True,'full_VAL_is_development':True,
        'manuscript_modified':False}
    report_path=args.output/'evaluation-results.json'
    lock=args.output/'evaluation.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as h:json.dump({'pid':os.getpid(),'started_utc':utc()},h)
    began=time.perf_counter()
    try:
        write(report_path,report)
        for split in SPLITS:
            files,windows,_=inventory(data_root,manifest,split)
            require(inventory_signature(files,windows,file_hash)==plan['split_signatures'][split],
                    'Frozen full cohort changed before EEG access')
            ids=identifiers(windows)
            # The TEST waveform boundary is crossed only here, after the complete
            # model matrix and all source hashes were already frozen/verified.
            if split=='test':
                verify_guards(plan['protected_artifacts_sha256'])
                require(len(report['runs'])==18,'All frozen fullVAL evaluations must precede TEST')
                report['TEST_EEG_arrays_opened']=True
                report['TEST_access_started_utc']=utc();write(report_path,report)
            dataset=utils.TUABLoader(data_root/split,files)
            probes=check_alignment(dataset,files,windows,data_root,split)
            waves,loading=cache_split(dataset,ids)
            report['split_loading'][split]={**loading,'alignment_probes':probes}
            out=args.output/split;out.mkdir()
            for specification in plan['models']:
                verify_guards(plan['protected_artifacts_sha256'])
                row=specification['row']
                model,proof=trainer.reconstruct_selected_model(row,Path(plan['original_source_registry']),native=native)
                require(proof==specification['construction_proof']
                        and sum(p.numel() for p in model.parameters())==specification['total_parameters'],
                        'Frozen model reconstruction differs')
                model.requires_grad_(False).eval();retained=set_retained_sdpa(model);model.cuda()
                channels=utils.get_input_chans(CHANNELS)
                scores,seconds=predict(model,dataset,waves,ids,channels,128)
                filename=out/f"{row['mode']}-seed{row['seed']}.npz"
                np.savez_compressed(filename,probabilities=scores,**ids)
                result={'split':split,'seed':row['seed'],'mode':row['mode'],
                    'selected_step':row['selected_step'],'selected_checkpoint':row['selected_checkpoint'],
                    'prediction_file':{'path':str(filename),'sha256':digest(filename)},
                    'window_count':len(scores),'window_metrics':binary_metrics(ids['labels'],scores),
                    'supplementary_recording_mean':recording_metrics(ids,scores),
                    'inference_wall_seconds':seconds,'timing_scope':'Full split prediction after optional CPU cache construction; includes H2D/model/sigmoid/D2H, not a matched GPU resource benchmark.',
                    'construction_proof':proof}
                result['retained_native_attention_blocks']=retained
                report['runs'].append(result)
                if split=='test':report['test_evaluated']=True
                write(report_path,report)
                print(json.dumps({'phase':'full_split_model_complete','split':split,'seed':row['seed'],
                    'mode':row['mode'],'BAcc':result['window_metrics']['balanced_accuracy'],
                    'seconds':seconds}),flush=True)
                del model,scores;torch.cuda.empty_cache();gc.collect()
            del waves,dataset,ids,windows;gc.collect()
        verify_guards(plan['protected_artifacts_sha256'])
        report['predictions_complete']=True;report['prediction_completion_utc']=utc()
        report['prediction_wall_seconds']=time.perf_counter()-began;write(report_path,report)
        # Only CPU prediction arrays are used below; no models or raw EEG remain.
        analysis_from_exports(plan,report,args.output)
        verify_guards(plan['protected_artifacts_sha256'])
        report.update(complete=True,completed_utc=utc(),total_wall_seconds=time.perf_counter()-began)
        write(report_path,report)
    except BaseException as error:
        report.update(complete=False,error=repr(error));write(report_path,report);raise
    finally:
        lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path)
    parser.add_argument('--repo',type=Path,default=Path('/workspace/iot/LaBraM'))
    parser.add_argument('--data-root',type=Path,default=Path('/workspace/iot/data/processed-v3.0.1'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if args.execute:execute(args)
    else:
        require(args.registry is not None and args.plan_sha256 is None,
                'CPU preparation requires --registry and does not accept an execution SHA')
        prepare(args)


if __name__=='__main__':main()
