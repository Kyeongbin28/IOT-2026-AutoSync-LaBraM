"""Main-method-first TUAB post-training temporal block replacement pilot.

Default is CPU provenance/cohort audit only. GPU execution requires --execute
and the exact owned original authorized workspace workspace. No TEST or original-file changes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export_recording_probabilities import (CHANNELS, check_alignment, file_hash,
    idle_gpu, inventory, verify_model_source)
from run_tuab_paper_priority import digest, read, write, utc, verify_sources
from run_tuab_token_compaction import (balanced_orders, binary_metrics,
    hash_state, summarize_times)

VERSION = 'tuab-temporal-residual-block-replacement-main-first-v1'
EXPECTED_PROTOCOL = 'e37a2723ad1310c1680fb9c348dc87d4e5d5ab7d3c1fece8bb90be82115f33a7'
LOCAL_COUNT, RECOVERY_COUNT, PROFILE_COUNT = 512, 4096, 64
RECOVERY_STEPS, LOCAL_STEPS = 800, 300
CHECKPOINT_STEPS = (0, 200, 400, 800)
MODES = ('baseline', 'proposed')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def choose_blocks(scores):
    """TRAIN-only score rule, excluding first/last; ties by native index."""
    values = np.asarray(scores, dtype=np.float64)
    require(values.shape == (12,) and np.isfinite(values).all(),
            'Twelve finite TRAIN-only block scores required')
    pairs = [p for p in itertools.combinations(range(1, 11), 2) if p[1]-p[0] >= 2]
    return list(min(pairs, key=lambda p: (float(values[p[0]]+values[p[1]]), p)))


def training_cohorts(files):
    require(len(files) >= LOCAL_COUNT+RECOVERY_COUNT+PROFILE_COUNT
            and len(files) == len(set(files)), 'Unique TRAIN inventory required')
    order = sorted(range(len(files)), key=lambda i: hashlib.sha256(
        ('profile-train-v1|' + files[i]).encode()).hexdigest())
    return {'local_fit': order[:LOCAL_COUNT],
            'recovery': order[LOCAL_COUNT:LOCAL_COUNT+RECOVERY_COUNT],
            'profile': order[LOCAL_COUNT+RECOVERY_COUNT:
                             LOCAL_COUNT+RECOVERY_COUNT+PROFILE_COUNT]}


def learning_rate(step):
    require(type(step) is int and 0 <= step < RECOVERY_STEPS, 'Fixed update index required')
    if step < 40:
        return 1e-4*(step+1)/40.
    return 1e-6 + .5*(1e-4-1e-6)*(1+math.cos(math.pi*(step-40)/(RECOVERY_STEPS-41)))


def recovery_positions(step):
    require(type(step) is int and 0 <= step < RECOVERY_STEPS, 'Fixed update index required')
    cycle, within = divmod(step, RECOVERY_COUNT//64)
    order = np.random.default_rng(20261204+cycle).permutation(RECOVERY_COUNT)
    return order[within*64:(within+1)*64]


def bernoulli_kd(student_logits, teacher_logits, temperature=2.):
    """T^2 KL(Ber(sigmoid(teacher/T)) || Ber(sigmoid(student/T)))."""
    import torch
    from torch.nn import functional as F
    require(student_logits.shape == teacher_logits.shape and temperature == 2.,
            'Aligned binary logits and frozen temperature2 required')
    teacher = teacher_logits.detach().float()/temperature
    soft = torch.sigmoid(teacher)
    cross = F.binary_cross_entropy_with_logits(student_logits.float()/temperature,
                                              soft, reduction='none')
    entropy = F.binary_cross_entropy_with_logits(teacher, soft, reduction='none')
    return (temperature**2)*(cross-entropy).mean()


def activate_trainables(model, bridge_type):
    bridge_names = [name for name, module in model.named_modules() if isinstance(module, bridge_type)]
    names = []
    for name, parameter in model.named_parameters():
        active = ('.q_lora.' in name or '.v_lora.' in name
                  or name.startswith(('fc_norm.', 'head.'))
                  or any(name.startswith(prefix+'.') for prefix in bridge_names))
        parameter.requires_grad_(active)
        if active:
            names.append(name)
    require(names and any('.q_lora.' in n for n in names), 'Retained Q/V LoRA must train')
    return names, sum(p.numel() for p in model.parameters() if p.requires_grad)


def frozen_parameter_hash(model):
    import torch
    result = hashlib.sha256()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            result.update(name.encode())
            result.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def parameter_counts(model, bridge_type):
    _, trainable = activate_trainables(model, bridge_type)
    return {'total': sum(p.numel() for p in model.parameters()), 'trainable': trainable,
            'native_Transformer_blocks': sum(not isinstance(b, bridge_type) for b in model.blocks),
            'replacement_bridges': sum(isinstance(b, bridge_type) for b in model.blocks)}


def predict_gpu(model, waves, chans, batch_size=64):
    import torch
    prior = model.training
    model.eval()
    values, probabilities = [], []
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for first in range(0, len(waves), batch_size):
            x = torch.from_numpy(waves[first:first+batch_size]).cuda().reshape(-1,23,10,200)/100.
            with torch.amp.autocast('cuda', dtype=torch.float16):
                z = model(x, input_chans=chans).reshape(-1)
            require(bool(torch.isfinite(z).all()), 'Finite prediction logits required')
            values.append(z.float().cpu().numpy())
            probabilities.append(torch.sigmoid(z).float().cpu().numpy())
            del x, z
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    model.train(prior)
    logits = np.concatenate(values).astype(np.float32)
    return logits, np.concatenate(probabilities).astype(np.float32), elapsed


def teacher_scores(model, waves, chans):
    import torch
    from torch.nn import functional as F
    sums = np.zeros(12, dtype=np.float64)
    counts = np.zeros(12, dtype=np.int64)
    handles = []
    def hook(index):
        def receive(module, inputs, output):
            before, after = inputs[0][:,1:].float(), output[:,1:].float()
            values = 1-F.cosine_similarity(before, after, dim=-1, eps=1e-8)
            sums[index] += float(values.double().sum().cpu())
            counts[index] += values.numel()
        return receive
    for index, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(hook(index)))
    try:
        predict_gpu(model, waves, chans)
    finally:
        for handle in handles:
            handle.remove()
    require(bool((counts == LOCAL_COUNT*230).all()), 'Every full TRAIN calibration token required')
    return (sums/counts).tolist()


def teacher_block_cache(model, waves, chans, blocks):
    import torch
    cache = {i: {'input': [], 'target': []} for i in blocks}
    handles = []
    def hook(index):
        def receive(module, inputs, output):
            cache[index]['input'].append(inputs[0].detach().half().cpu())
            cache[index]['target'].append(output.detach().half().cpu())
        return receive
    for index in blocks:
        handles.append(model.blocks[index].register_forward_hook(hook(index)))
    try:
        predict_gpu(model, waves, chans)
    finally:
        for handle in handles:
            handle.remove()
    for index in blocks:
        cache[index] = {name: torch.cat(parts) for name, parts in cache[index].items()}
        require(all(tuple(t.shape) == (512,231,200) and bool(torch.isfinite(t).all())
                    for t in cache[index].values()), 'Finite aligned native token cache required')
    return cache


def local_fit(student, cache, blocks, bridge_module):
    import torch
    result = []
    for index in blocks:
        bridge = student.blocks[index].cuda().float().train()
        opt = torch.optim.AdamW(bridge.parameters(), lr=1e-3, weight_decay=0.)
        x = cache[index]['input'].cuda().float()
        target = cache[index]['target'].cuda().float()
        with torch.no_grad():
            initial = float(bridge_module.normalized_residual_mse(bridge(x[:64]),x[:64],target[:64]))
        started = time.perf_counter()
        losses = []
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(20261204+index)
            torch.cuda.manual_seed(20261204+index)
            for step in range(LOCAL_STEPS):
                cycle, position = divmod(step, 8)
                order = np.random.default_rng(20261204+index*1000+cycle).permutation(512)
                pos = torch.as_tensor(order[position*64:(position+1)*64], device='cuda')
                xb, yb = x[pos], target[pos]
                opt.zero_grad(set_to_none=True)
                loss = bridge_module.normalized_residual_mse(bridge(xb), xb, yb)
                require(bool(torch.isfinite(loss)), 'Nonfinite local bridge objective')
                loss.backward()
                require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in bridge.parameters()),
                        'Nonfinite local bridge gradient')
                opt.step()
                if step in (0,99,199,299):
                    losses.append({'step': step+1, 'loss': float(loss.detach())})
        torch.cuda.synchronize()
        with torch.no_grad():
            final = float(bridge_module.normalized_residual_mse(bridge(x[:64]),x[:64],target[:64]))
        result.append({'block_zero_based': index, 'successful_updates': LOCAL_STEPS,
            'batch_size':64, 'FP32':True, 'initial_first64_normalized_residual_MSE':initial,
            'final_first64_normalized_residual_MSE':final, 'loss_history':losses,
            'wall_seconds':time.perf_counter()-started})
        bridge.cpu()
        del opt, x, target, xb, yb, pos, loss
        torch.cuda.empty_cache()
    return result


def profile_models(models, profile_waves, profile_y, val_waves, chans, bridge_type):
    import torch
    from torch.nn import functional as F
    from supervised_label_budget_stable import scaled_update
    inference, training, proofs = [], [], []
    source_hashes = {name: hash_state(model) for name,model in models.items()}
    for batch_size in (1,32,128):
        x = torch.from_numpy(val_waves[:batch_size]).cuda().reshape(batch_size,23,10,200)/100.
        for round_index, order in enumerate(balanced_orders(MODES,3)):
            for mode in order:
                model = deepcopy(models[mode]).cuda().eval()
                with torch.inference_mode():
                    for _ in range(2):
                        with torch.amp.autocast('cuda',dtype=torch.float16):
                            z = model(x,input_chans=chans)
                    torch.cuda.synchronize()
                    for trial in range(5):
                        torch.cuda.reset_peak_memory_stats()
                        allocated = torch.cuda.memory_allocated()/1024**2
                        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize(); started=time.perf_counter(); start.record()
                        with torch.amp.autocast('cuda',dtype=torch.float16):
                            z=model(x,input_chans=chans)
                        stop.record(); torch.cuda.synchronize()
                        wall=1000*(time.perf_counter()-started)
                        peak=torch.cuda.max_memory_allocated()/1024**2
                        require(bool(torch.isfinite(z).all()), 'Nonfinite inference profile')
                        inference.append({'mode':mode,'batch_size':batch_size,'round':round_index,'trial':trial,
                            'wall_ms':wall,'cuda_ms':float(start.elapsed_time(stop)),
                            'peak_allocated_MiB':peak,'incremental_peak_allocated_MiB':max(0.,peak-allocated)})
                del model,z; torch.cuda.empty_cache()
        del x; torch.cuda.empty_cache()
    x=torch.from_numpy(profile_waves).cuda().reshape(64,23,10,200)/100.
    y=torch.as_tensor(profile_y,device='cuda',dtype=torch.float32)
    for round_index, order in enumerate(balanced_orders(MODES,2,seed=20261205)):
        for mode in order:
            model=deepcopy(models[mode]).cpu()
            names,count=activate_trainables(model,bridge_type)
            require(hash_state(model)==source_hashes[mode], 'Profile needs fresh selected source weights')
            model.cuda().train()
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.05)
            scaler=torch.amp.GradScaler('cuda',init_scale=1024.,growth_interval=2000)
            success=attempted=skipped=0
            def update():
                nonlocal success,attempted,skipped
                def closure():
                    with torch.amp.autocast('cuda',dtype=torch.float16):
                        z=model(x,input_chans=chans).reshape(-1)
                        return F.binary_cross_entropy_with_logits(z.float(),y)
                loss,event=scaled_update(model,opt,scaler,closure,[0],max_retries=8)
                success+=1; attempted+=event['attempts']; skipped+=event['skipped_attempts']
                return loss,event
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(0); torch.cuda.manual_seed(0)
                for _ in range(5):
                    loss,event=update()
                torch.cuda.synchronize()
                for trial in range(10):
                    torch.cuda.reset_peak_memory_stats(); allocated=torch.cuda.memory_allocated()/1024**2
                    start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize(); started=time.perf_counter(); start.record()
                    loss,event=update(); stop.record(); torch.cuda.synchronize()
                    peak=torch.cuda.max_memory_allocated()/1024**2
                    training.append({'mode':mode,'batch_size':64,'round':round_index,'trial':trial,
                        'wall_ms':1000*(time.perf_counter()-started),'cuda_ms':float(start.elapsed_time(stop)),
                        'peak_allocated_MiB':peak,'incremental_peak_allocated_MiB':max(0.,peak-allocated),
                        'successful_updates':1,'attempted_updates':event['attempts'],
                        'numerical_retries':event['skipped_attempts']})
            require(success==15 and attempted==15+skipped, 'Fixed profile update budget required')
            proofs.append({'mode':mode,'round':round_index,'trainable_parameters':count,
                'trainable_names':names,'successful_updates':success,'attempted_updates':attempted,
                'skipped_attempts':skipped,'fresh_optimizer':True,'profile_weights_discarded':True,
                'training_data_split':'train','persistent_model_saved':False,'objective':'BCE only for both arms'})
            del model,opt,scaler,loss,event; torch.cuda.empty_cache()
    del x,y; torch.cuda.empty_cache()
    require(all(hash_state(model)==source_hashes[mode] for mode,model in models.items()),
            'Profiles must not change selected CPU model sources')
    return inference,training,proofs


def validate_config(args):
    require(args.seed==0 and args.rank==16 and args.local_steps==300 and args.recovery_steps==800,
            'Frozen pilot seed0/rank16/300local/800recovery updates required')
    require(args.batch_size==64 and args.threads>0, 'Frozen native VAL/recovery batch64 required')
    require(not args.output.exists(), 'Fresh output required; preserve previous runs')
    for protected in (args.repo,args.data_root,args.registry.parent,args.protocol.parent,args.original_study):
        # Outputs may be in repo/outputs, but never contain/overwrite protected roots.
        require(args.output != protected and args.output not in protected.parents,
                'Output may not contain/overwrite protected roots')
    require(args.data_root not in args.output.parents and args.registry.parent not in args.output.parents
            and args.original_study not in args.output.parents, 'Output must be separate from data/parent/prior study')


def execute(args):
    for name in ('repo','registry','data_root','protocol','output','original_study'):
        setattr(args,name,getattr(args,name).resolve())
    validate_config(args)
    registry,protocol=read(args.registry),read(args.protocol)
    verify_sources(args.repo,args.protocol.parent,protocol,EXPECTED_PROTOCOL)
    require(registry.get('complete') is True and registry['dataset']=='TUAB','Complete TUAB source registry required')
    require(digest(args.data_root/'tuab_manifest.json')==registry['manifest_sha256'],'Manifest changed')
    for name,sha in registry['inference_code_sha256'].items():
        require(digest(args.repo/name)==sha,'Native registry source changed: '+name)
    original_plan_path=args.original_study/'compaction-plan.json'
    original_predictions=args.original_study/'lora-seed0-VAL-predictions.npz'
    oldplan=read(original_plan_path)
    require(oldplan['batch_size']==64 and oldplan['samples']==2048,
            'Original bitexact baseline requires identical batch64/2048 VAL cohort')
    sys.path.insert(0,str(args.repo))
    import torch
    native=importlib.import_module('run_class_finetuning')
    utils=importlib.import_module('utils')
    bridge_module=importlib.import_module('temporal_block_replacement')
    require(Path(native.__file__).resolve().parent==args.repo
            and Path(bridge_module.__file__).resolve().parent==HERE,'Wrong source checkout/module')
    manifest=read(args.data_root/'tuab_manifest.json')
    train_files,train_windows,_=inventory(args.data_root,manifest,'train')
    val_files,val_windows,_=inventory(args.data_root,manifest,'val')
    for split,files in (('train',train_files),('val',val_files)):
        signature=registry['dataset_splits'][split]
        require(len(files)==signature['sample_count'] and file_hash(files)==signature['file_list_sha256'],
                split+' inventory changed')
    train_ds=utils.TUABLoader(args.data_root/'train',train_files)
    val_ds=utils.TUABLoader(args.data_root/'val',val_files)
    check_alignment(train_ds,train_files,train_windows,args.data_root,'train')
    check_alignment(val_ds,val_files,val_windows,args.data_root,'val')
    cohorts=training_cohorts(train_files)
    val_indices=np.asarray(oldplan['selected_VAL_native_indices'],dtype=np.int64)
    selected=[val_windows[i] for i in val_indices]
    ids={'source_native_indices':val_indices,
         'window_ids':np.asarray([hashlib.sha256(w['filename'].encode()).hexdigest() for w in selected]),
         'patient_ids':np.asarray([w['patient_id'] for w in selected]),
         'recording_ids':np.asarray([w['recording_id'] for w in selected]),
         'labels':np.asarray([w['label'] for w in selected],dtype=np.int64)}
    require(len(set(ids['patient_ids']))==416 and ids['window_ids'].tolist()==oldplan['selected_VAL_window_ids'],
            'Original 416patient2048VAL alignment required')
    sources=[r for r in registry['models'] if r['method']=='lora' and r['seed']==0]
    require(len(sources)==1,'Exactly original LoRA seed0 required')
    source=sources[0]
    _,source_audit=verify_model_source(args.registry.parent,source,registry,native,load_model=False)
    protected={str((args.registry.parent/v['path']).resolve()):v['sha256'] for v in source['files'].values()}
    own_files=[Path(__file__),Path(bridge_module.__file__),HERE/'export_recording_probabilities.py',
        HERE/'run_tuab_paper_priority.py',HERE/'run_tuab_token_compaction.py',HERE/'supervised_label_budget_stable.py']
    own={str(p.resolve()):digest(p) for p in own_files}
    old_artifacts={str(p):digest(p) for p in (original_plan_path,original_predictions)}
    plan={'version':VERSION,'created_utc':utc(),'dataset':'TUABv3.0.1','source_seeds':[0],
        'source_audit':source_audit,'source_registry':str(args.registry),
        'source_registry_sha256':digest(args.registry),'manifest_sha256':registry['manifest_sha256'],
        'native_code_sha256':protocol['code_sha256'],'code_sha256':own,'source_files_sha256':protected,
        'original_artifacts_sha256':old_artifacts,'selected_VAL_native_indices':val_indices.tolist(),
        'selected_VAL_window_ids':ids['window_ids'].tolist(),'selected_VAL_patient_ids':ids['patient_ids'].tolist(),
        'VAL_sample_count':2048,'VAL_patient_count':416,
        'TRAIN_cohorts':{k:{'native_indices':v,'window_ids':[hashlib.sha256(train_files[i].encode()).hexdigest() for i in v]}
                         for k,v in cohorts.items()},
        'TRAIN_selection':'sha256(profile-train-v1|filename) order: first512 local-fit, next4096 recovery, next64 profile; disjoint',
        'block_selection':{'data':'TRAIN local-fit512 only','score':'mean(1-cos(Hin,Hout)) over all230 EEGtokens',
            'candidates_zero_based':list(range(1,11)),'count':2,'minimum_index_distance':2,
            'pair_rule':'minimum sum of scores, ties lexicographic native block index; no VAL selection'},
        'bridge':{'rank':16,'channels':23,'time_patches':10,'embed_dim':200,'seed':20261204,
            'structure':'h+B GELU(z+DWConv_time3(z)), z=A LN(h); CLS pointwise sharedA/B; full230EEG+CLS'},
        'local_fit':{'updates_per_bridge':300,'batch_size':64,'precision':'FP32','AdamW_lr':1e-3,'weight_decay':0.,
            'objective':'MSE(student_delta,teacher_delta)/(mean(teacher_delta^2)+1e-6)',
            'teacher_features':'FP16 detached CPU input/output cache; no native teacher gradients'},
        'recovery':{'successful_updates':800,'batch_size':64,'training_windows':4096,'successful_observations':51200,
            'optimizer':'AdamW','peak_lr':1e-4,'min_lr':1e-6,'warmup_updates':40,'weight_decay':.05,
            'objective':'BCE(labels)+0.5*T^2*KL(Bernoulli(teacher/T)||Bernoulli(student/T));T=2',
            'trainables':'retained10 original Q/V LoRA + bothbridges + fc_norm/head; native weights frozen',
            'checkpoint_steps':list(CHECKPOINT_STEPS),'selection':'first maximum sampled-VAL balanced_accuracy',
            'AMP':'FP16,GradScaler1024,samebatchLR/RNGbuffer-restoredretry<=8'},
        'profile':{'inference_batches':[1,32,128],'inference_rounds':3,'warmup':2,'trials':5,
            'training_batch':64,'training_rounds':2,'training_warmup':5,'training_trials':10,
            'training_objective':'BCE only both arms; fresh selected-model copies discarded',
            'scope':'cachedGPU inputs/model-only; synchronized wall/CUDAevents; actual peakallocated; one modelGPU at a time'},
        'allocation_rule':{'BAcc_drop_max_pp':1.,'AUROC_drop_max':.005,'AP_drop_max':.005,
                           'inference_batch32_wall_min_fraction_saved':.05},
        'test_arrays_opened':False,'test_evaluated':False,'manuscript_modified':False,
        'limits':'Single-source-seed post-training compression pilot, reused sampledVAL selection; not finalTEST, independent confirmation, '
            'fullschedule training, novelty proof, temporal-module-specific superiority, or reduction of prepaid originalLoRAtrainingcost. '
            'Ablations and matched continued-LoRA control deferred per user. All compression preparation/recovery costs are timed.'}
    if not args.execute:
        print(json.dumps({'CPU_audit_only':True,'GPU_started':False,'plan':plan}),flush=True)
        return plan
    require(HERE==Path('/workspace/iot/cross_task') and args.repo==Path('/workspace/iot/LaBraM'),
            'GPU only exact owned workspace inside original authorized workspace')
    require(shutil.disk_usage(args.repo).free>2*1024**3,'At least2GiB free required')
    idle_gpu()
    args.output.mkdir(parents=True)
    plan_path=args.output/'replacement-plan.json'; write(plan_path,plan)
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False; torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    report={'complete':False,'version':VERSION,'created_utc':utc(),'plan_sha256':digest(plan_path),
        'source_seeds':[0],'source_audit':source_audit,'VAL_sample_count':2048,'VAL_patient_count':416,
        'trajectory':[],'time_breakdown':{},'time_breakdown_unit':'seconds','test_arrays_opened':False,
        'test_evaluated':False,'manuscript_modified':False,'ablation_status':'deferred, not run',
        'limits':plan['limits']}
    report_path=args.output/'replacement-results.json'
    began=time.perf_counter()
    def save_report():
        write(report_path,report)
    load_started=time.perf_counter()
    def load_rows(dataset, windows, indices):
        waves=np.empty((len(indices),23,2000),dtype=np.float32)
        labels=np.empty(len(indices),dtype=np.int64)
        for position,index in enumerate(indices):
            x,y=dataset[int(index)]; waves[position]=x.numpy(); labels[position]=y
            require(y==windows[int(index)]['label'] and np.isfinite(waves[position]).all(), 'Native raw/label alignment failed')
        return waves,labels
    val_waves,val_y=load_rows(val_ds,val_windows,val_indices)
    require(np.array_equal(val_y,ids['labels']),'VAL target alignment changed')
    pools={name:load_rows(train_ds,train_windows,index) for name,index in cohorts.items()}
    report['time_breakdown']['native_data_loading']=time.perf_counter()-load_started
    teacher,proof=verify_model_source(args.registry.parent,source,registry,native)
    require(proof==source_audit,'Runtime source proof changed')
    teacher.set_attention_backend('sdpa'); teacher.requires_grad_(False).eval()
    parent_hash=hash_state(teacher); chans=utils.get_input_chans(CHANNELS)
    teacher.cuda()
    baseline_logits,baseline_prob,elapsed=predict_gpu(teacher,val_waves,chans)
    report['baseline_metrics']=binary_metrics(val_y,baseline_prob)
    report['time_breakdown']['baseline_VAL_cached_pass']=elapsed
    with np.load(original_predictions) as old:
        require(all(np.array_equal(old[k],v) for k,v in ids.items()),'Old VAL IDs changed')
        require(np.array_equal(old['none'],baseline_prob),'Native baseline must exactly match previous samebatchSDPA predictions')
    predictions=dict(ids,baseline=baseline_prob)
    score_started=time.perf_counter()
    scores=teacher_scores(teacher,pools['local_fit'][0],chans)
    blocks=choose_blocks(scores)
    report['selected_blocks_zero_based']=blocks; report['TRAIN_only_block_scores']=scores
    report['time_breakdown']['TRAIN_only_block_selection']=time.perf_counter()-score_started
    print(json.dumps({'phase':'TRAIN_selected_blocks','blocks_zero_based':blocks,'baseline_BAcc':report['baseline_metrics']['balanced_accuracy']}),flush=True)
    save_report()
    feature_started=time.perf_counter()
    cache=teacher_block_cache(teacher,pools['local_fit'][0],chans,blocks)
    report['time_breakdown']['teacher_block_feature_extraction']=time.perf_counter()-feature_started
    teacher_logits,_,elapsed=predict_gpu(teacher,pools['recovery'][0],chans)
    report['time_breakdown']['teacher_recovery_logit_cache']=elapsed
    teacher.cpu(); torch.cuda.empty_cache()
    require(hash_state(teacher)==parent_hash,'Teacher cache extraction changed checkpoint')
    student=deepcopy(teacher)
    bridge_metadata=bridge_module.replace_blocks(student,blocks,rank=16,channels=23,time_patches=10,init_seed=20261204)
    report['bridge_metadata']=bridge_metadata
    report['localfit']=local_fit(student,cache,blocks,bridge_module)
    report['time_breakdown']['local_bridge_fit']=sum(row['wall_seconds'] for row in report['localfit'])
    del cache; torch.cuda.empty_cache()
    bridge_type=bridge_module.TemporalResidualBridge
    report['parameter_counts']={'baseline':parameter_counts(deepcopy(teacher),bridge_type),
                                'proposed':parameter_counts(student,bridge_type)}
    require(report['parameter_counts']['baseline']['trainable']==77401
            and report['parameter_counts']['proposed']['trainable']==78297,
            'Expected original77401 / two-rank16-bridge78297 trainable counts')
    names,count=activate_trainables(student,bridge_type)
    frozen_hash=frozen_parameter_hash(student)
    student.cuda()
    best_metric=-float('inf'); best_step=None; best_state=None
    def evaluate(step):
        nonlocal best_metric,best_step,best_state
        _,p,elapsed=predict_gpu(student,val_waves,chans)
        metric=binary_metrics(val_y,p); predictions['step'+str(step)]=p
        row={'step':step,'metrics':metric,'BAcc_change_vs_baseline_pp':100*(metric['balanced_accuracy']-report['baseline_metrics']['balanced_accuracy']),
             'cached_VAL_wall_seconds':elapsed}
        report['trajectory'].append(row)
        if metric['balanced_accuracy']>best_metric:
            best_metric=metric['balanced_accuracy']; best_step=step
            best_state={k:v.detach().cpu().clone() for k,v in student.state_dict().items()}
        report['selected_step']=best_step
        np.savez_compressed(args.output/'VAL-predictions.npz',**predictions)
        save_report()
        print(json.dumps({'phase':'candidate_VAL','step':step,'BAcc':metric['balanced_accuracy'],'selected_step':best_step}),flush=True)
    evaluate(0)
    from torch.nn import functional as F
    from supervised_label_budget_stable import scaled_update
    opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=1e-4,weight_decay=.05)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.,growth_interval=2000)
    successful=attempted=skipped=0; history=[]; retry_events=[]; observed=hashlib.sha256()
    training_started=time.perf_counter(); validation_seconds=0.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(0); torch.cuda.manual_seed(0)
        student.train()
        for step in range(RECOVERY_STEPS):
            positions=recovery_positions(step); observed.update(positions.astype(np.int64).tobytes())
            x=torch.from_numpy(pools['recovery'][0][positions]).cuda().reshape(64,23,10,200)/100.
            y=torch.as_tensor(pools['recovery'][1][positions],device='cuda',dtype=torch.float32)
            target=torch.from_numpy(teacher_logits[positions]).cuda()
            rate=learning_rate(step)
            for group in opt.param_groups:
                group['lr']=rate
            def closure():
                with torch.amp.autocast('cuda',dtype=torch.float16):
                    z=student(x,input_chans=chans).reshape(-1)
                    return F.binary_cross_entropy_with_logits(z.float(),y)+.5*bernoulli_kd(z,target)
            loss,event=scaled_update(student,opt,scaler,closure,[0],max_retries=8)
            successful+=1; attempted+=event['attempts']; skipped+=event['skipped_attempts']
            if event['skipped_attempts']:
                retry_events.append({'step':step+1,'learning_rate':rate,'batch_positions':positions.tolist(),**event})
            if (step+1)%50==0:
                history.append({'step':step+1,'loss':float(loss),'learning_rate':rate,'successful_updates':successful,
                                'attempted_updates':attempted,'numerical_retries':skipped})
                report['recovery_progress']=history[-1]; save_report()
                print(json.dumps({'phase':'recovery','step':step+1,'loss':float(loss),'retries':skipped}),flush=True)
            del x,y,target,loss,event
            if step+1 in CHECKPOINT_STEPS:
                t=time.perf_counter(); evaluate(step+1); validation_seconds+=time.perf_counter()-t
    torch.cuda.synchronize()
    report['time_breakdown']['recovery_with_VAL_and_checkpoint_selection']=time.perf_counter()-training_started
    report['time_breakdown']['recovery_VAL_and_selection_overhead']=validation_seconds
    report['time_breakdown']['recovery_excluding_VAL_and_selection']=time.perf_counter()-training_started-validation_seconds
    require(successful==800 and attempted==800+skipped,'Every successful recovery update required')
    require(frozen_parameter_hash(student)==frozen_hash,'Recovery modified native frozen parameters')
    report['recovery_training']={'successful_updates':successful,'attempted_updates':attempted,
        'numerical_retries':skipped,'retry_events':retry_events,'trainable_names':names,'trainable_parameters':count,
        'observed_batch_positions_sha256':observed.hexdigest(),'history':history,'native_frozen_weights_unchanged':True}
    student.zero_grad(set_to_none=True)
    student.cpu(); del opt,scaler; torch.cuda.empty_cache()
    student.load_state_dict(best_state,strict=True)
    report['selected_bridge_diagnostics']=[{
        'block_zero_based':i,
        'temporal_weight_L2':float(student.blocks[i].temporal.weight.detach().norm()),
        'temporal_off_center_abs_mean':float(student.blocks[i].temporal.weight.detach()[:,:,[0,2]].abs().mean()),
        'down_weight_L2':float(student.blocks[i].down.weight.detach().norm()),
        'up_weight_L2':float(student.blocks[i].up.weight.detach().norm())} for i in blocks]
    proposed=next(r['metrics'] for r in report['trajectory'] if r['step']==best_step)
    report['proposed_metrics']=proposed; report['final800_metrics']=report['trajectory'][-1]['metrics']
    predictions['proposed']=predictions['step'+str(best_step)]
    np.savez_compressed(args.output/'VAL-predictions.npz',**predictions)
    checkpoint=args.output/'student-selected.pth'
    torch.save({'model':best_state,'selected_step':best_step,'source_audit':source_audit,
                'selected_blocks_zero_based':blocks,'bridge_metadata':bridge_metadata,
                'plan_sha256':digest(plan_path),'model_kind':'TUAB temporal block replacement post-training pilot'},checkpoint)
    report['selected_checkpoint']={'path':str(checkpoint),'sha256':digest(checkpoint)}
    del best_state
    profile_started=time.perf_counter()
    ir,tr,pr=profile_models({'baseline':teacher,'proposed':student},pools['profile'][0],pools['profile'][1],val_waves,chans,bridge_type)
    report['time_breakdown']['resource_profiling']=time.perf_counter()-profile_started
    report['inference_profiles']=ir; report['training_profiles']=tr; report['training_profile_proofs']=pr
    report['inference_summary']=[dict(mode=m,batch_size=b,**summarize_times([r for r in ir if r['mode']==m and r['batch_size']==b]))
                                 for m in MODES for b in (1,32,128)]
    report['training_summary']=[dict(mode=m,batch_size=64,**summarize_times([r for r in tr if r['mode']==m])) for m in MODES]
    a=report['baseline_metrics']; b=report['proposed_metrics']
    times={r['mode']:r['wall_ms_median'] for r in report['inference_summary'] if r['batch_size']==32}
    changes={'BAcc_drop_pp':100*(a['balanced_accuracy']-b['balanced_accuracy']),
             'AUROC_drop':a['roc_auc']-b['roc_auc'],'AP_drop':a['average_precision']-b['average_precision'],
             'inference_batch32_wall_fraction_saved':1-times['proposed']/times['baseline']}
    checks={'BAcc_drop_at_most1pp':changes['BAcc_drop_pp']<=1.,'AUROC_drop_at_most005':changes['AUROC_drop']<=.005,
            'AP_drop_at_most005':changes['AP_drop']<=.005,
            'inference_batch32_at_least5percent_faster':changes['inference_batch32_wall_fraction_saved']>=.05}
    report['screen_decision']={**changes,'checks':checks,'passes_preliminary_screen':all(checks.values()),
        'scope':'Exploratory single-source-seed development allocation, not method-specific ablation or finalTEST evidence'}
    for p,sha in {**own,**protected,**old_artifacts}.items():
        require(digest(p)==sha,'Protected source/prior evidence changed: '+p)
    verify_sources(args.repo,args.protocol.parent,protocol,EXPECTED_PROTOCOL)
    require(hash_state(teacher)==parent_hash and digest(args.registry)==plan['source_registry_sha256'],
            'Teacher source or registry changed')
    report['post_source_guard']={'all_unchanged':True,'checked_files':len(own)+len(protected)+len(old_artifacts),
                                 'native_protocol_verified':True,'teacher_state_unchanged':True}
    report['complete']=True; report['completed_utc']=utc(); report['wall_seconds']=time.perf_counter()-began
    save_report()
    print(json.dumps({'complete':True,'selected_step':best_step,'selected_blocks_zero_based':blocks,
                      'baseline_metrics':a,'proposed_metrics':b,'screen_decision':report['screen_decision'],
                      'wall_seconds':report['wall_seconds']}),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('/workspace/iot/LaBraM'))
    p.add_argument('--registry',type=Path,default=Path('/workspace/iot/LaBraM/outputs/recording-budget-20261203/model-sources/registry.json'))
    p.add_argument('--data-root',type=Path,default=Path('/workspace/iot/data/processed-v3.0.1'))
    p.add_argument('--protocol',type=Path,default=Path('/workspace/iot/LaBraM/outputs/a6000-matrix-seed0-50ep/remote-protocol.json'))
    p.add_argument('--original-study',type=Path,default=Path('/workspace/iot/LaBraM/outputs/token-compaction-20261204-screen'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--rank',type=int,default=16)
    p.add_argument('--local-steps',type=int,default=300); p.add_argument('--recovery-steps',type=int,default=800)
    p.add_argument('--batch-size',type=int,default=64); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--execute',action='store_true')
    return p


if __name__=='__main__':
    args=parser().parse_args()
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]=str(args.threads)
    execute(args)
