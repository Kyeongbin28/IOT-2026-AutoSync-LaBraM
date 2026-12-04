"""Frozen six-arm, three-source TUAB replacement training/VAL ablation matrix.

This executable never opens TEST EEG. Default is CPU provenance audit. Only
--train starts GPU work; final selected-model registry is frozen after all jobs
and common paired resource profiles. Original sources and the pilot are read-only.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_tuab_temporal_replacement as pilot
from export_recording_probabilities import (CHANNELS,check_alignment,file_hash,idle_gpu,
    inventory,verify_model_source)
from run_tuab_paper_priority import digest,read,write,utc,verify_sources
from run_tuab_token_compaction import balanced_orders,binary_metrics,hash_state,summarize_times

VERSION='tuab-replacement-six-arm-three-source-ablation-v1'
MODES=('baseline','continued_lora','delete','pointwise','temporal','permuted_temporal')
SEEDS=(0,1,2)
STEPS=(0,200,400,800)
EXPECTED_TRAINABLE={'baseline':77401,'continued_lora':77401,'delete':64601,
                    'pointwise':78201,'temporal':78297,'permuted_temporal':78297}


def require(ok,message):
    if not ok: raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def first_best(trajectory):
    require([r['step'] for r in trajectory]==list(STEPS),'All fixed checkpoint steps required')
    return max(trajectory,key=lambda r:r['metrics']['balanced_accuracy'])['step']


def construct_model(base,mode,blocks,controls):
    require(mode in MODES,'Unknown frozen ablation mode')
    model=deepcopy(base)
    if mode=='temporal':
        from temporal_block_replacement import replace_blocks
        meta=replace_blocks(model,blocks,rank=16,channels=23,time_patches=10,
                            init_seed=20261204,norm_eps=1e-6)
    else:
        meta=controls.replace_control_blocks(model,blocks,mode,rank=16,channels=23,
            time_patches=10,init_seed=20261204,norm_eps=1e-6)
    return model,meta


def counts(model,mode,bridge_type):
    _,n=pilot.activate_trainables(model,bridge_type)
    require(n==EXPECTED_TRAINABLE[mode],'Wrong trainable parameter count for '+mode)
    return {'total':sum(p.numel() for p in model.parameters()),'trainable':n,
            'native_Transformer_blocks':sum(hasattr(b,'attn') and hasattr(b,'mlp') for b in model.blocks),
            'replacement_bridges':sum(isinstance(b,bridge_type) for b in model.blocks),
            'identity_blocks':sum(not hasattr(b,'attn') and not isinstance(b,bridge_type) for b in model.blocks)}


def reconstruct_selected_model(row,registry_path,native=None):
    """CPU-only strict reconstruction for the separately authorized evaluator.

    registry_path denotes the ORIGINAL six-source checkpoint registry, not the
    selected-model registry. No EEG arrays, GPU calls, or optimizer are used.
    """
    import torch
    registry_path=Path(registry_path).resolve()
    registry=read(registry_path)
    require(digest(registry_path)==row['source_registry_sha256'],'Original source registry changed')
    if native is None:
        native=importlib.import_module('run_class_finetuning')
    controls=importlib.import_module('replacement_ablation_controls')
    source=next(r for r in registry['models'] if r['method']=='lora' and r['seed']==row['seed'])
    model,proof=verify_model_source(registry_path.parent,source,registry,native)
    require(proof==row['source_audit'],'Selected row original source proof differs')
    model.set_attention_backend('sdpa')
    info=row['selected_checkpoint']; path=Path(info['path']).resolve()
    require(digest(path)==info['sha256'],'Selected checkpoint changed')
    if row['mode']=='baseline':
        require(info['format']=='original_lora_source'
                and info['sha256']==source['files']['checkpoint']['sha256'],
                'Baseline must be original source checkpoint')
    else:
        if row['mode']=='temporal':
            from temporal_block_replacement import replace_blocks
            replace_blocks(model,row['selected_blocks_zero_based'],rank=16,channels=23,
                           time_patches=10,init_seed=20261204,norm_eps=1e-6)
        else:
            controls.replace_control_blocks(model,row['selected_blocks_zero_based'],row['mode'],
                rank=16,channels=23,time_patches=10,init_seed=20261204,norm_eps=1e-6)
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        require(checkpoint['selected_step']==row['selected_step']
                and checkpoint['selected_blocks_zero_based']==row['selected_blocks_zero_based']
                and checkpoint['source_audit']==proof,'Selected checkpoint architecture/selection/source mismatch')
        if info['format']=='replacement_ablation_v1':
            require(checkpoint['mode']==row['mode'] and checkpoint['seed']==row['seed']
                    and checkpoint['matrix_plan_sha256']==row['matrix_plan_sha256']
                    and checkpoint['job_plan_sha256']==row['job_plan']['sha256'],
                    'Ablation checkpoint matrix/job proof mismatch')
        else:
            require(info['format']=='pilot_temporal_v1' and row['mode']=='temporal'
                    and row['seed']==0,'Only guarded original temporal seed0 may be reused')
        model.load_state_dict(checkpoint['model'],strict=True)
    model.requires_grad_(False).cpu().eval()
    return model,{'source_audit':proof,'selected_checkpoint_sha256':info['sha256'],
                  'selected_step':row['selected_step'],'mode':row['mode'],'seed':row['seed'],
                  'total_parameters':sum(p.numel() for p in model.parameters())}


def job_definition(plan_sha,source,mode,blocks,registry_path,registry_sha):
    return {'version':VERSION,'matrix_plan_sha256':plan_sha,'mode':mode,'seed':source['seed'],
        'source_audit':source,'source_registry':str(registry_path),'source_registry_sha256':registry_sha,
        'selected_blocks_zero_based':blocks,'recovery_seed':0,
        'successful_recovery_updates':0 if mode=='baseline' else 800,
        'local_updates_per_bridge':300 if mode in ('pointwise','temporal','permuted_temporal') else 0,
        'sampled_VAL_selection':'first maximum balanced_accuracy at0/200/400/800',
        'compression_initialization_seed':20261204,'rank':16,'temperature':2.,'KD_weight':.5,
        'checkpoint_policy':'all0/200/400/800 weights saved for NEW runs; best first maximum remains fixed before fullVAL/TEST'}


def row_from_job(job_dir,result,job_plan_path):
    return {'seed':result['seed'],'mode':result['mode'],'selected_step':result['selected_step'],
        'selected_blocks_zero_based':result['selected_blocks_zero_based'],
        'selected_checkpoint':result['selected_checkpoint'],'final_checkpoint':result.get('final_checkpoint'),
        'source_audit':result['source_audit'],'source_registry':result['source_registry'],
        'source_registry_sha256':result['source_registry_sha256'],
        'matrix_plan_sha256':result['matrix_plan_sha256'],
        'construction':{'mode':result['mode'],'rank':16,'channels':23,'time_patches':10,
                        'init_seed':20261204,'norm_eps':1e-6},
        'job_results':{'path':str(job_dir/'job-results.json'),'sha256':digest(job_dir/'job-results.json')},
        'job_plan':{'path':str(job_plan_path),'sha256':digest(job_plan_path)},
        'sampled_VAL_metrics':result['selected_metrics'],'parameter_counts':result['parameter_counts'],
        'reused':result.get('reused',False)}


def verify_completed_job(job_dir,expected):
    path=job_dir/'job-results.json'; plan_path=job_dir/'job-plan.json'
    require(path.exists() and plan_path.exists(),'Partial job cannot be silently resumed/overwritten: '+str(job_dir))
    require(read(plan_path)==expected,'Complete job frozen definition differs')
    result=read(path)
    require(result.get('complete') is True and result['job_plan_sha256']==digest(plan_path),
            'Only verified complete jobs may be resumed')
    for kind in ('selected_checkpoint','final_checkpoint'):
        info=result.get(kind)
        if info: require(digest(info['path'])==info['sha256'],'Completed checkpoint changed')
    require(digest(job_dir/'VAL-predictions.npz')==result['predictions_sha256'],
            'Completed sampledVAL evidence changed')
    if result['mode']!='baseline':
        require(first_best(result['trajectory'])==result['selected_step']
                and result['recovery_training']['successful_updates']==800,
                'Completed recovery/checkpoint budget differs')
    return result


def create_baseline_job(job_dir,definition,ids,probabilities,source_checkpoint,base,bridge_type):
    job_dir.mkdir(parents=True)
    plan_path=job_dir/'job-plan.json'; write(plan_path,definition)
    info={'path':str(source_checkpoint),'sha256':digest(source_checkpoint),'format':'original_lora_source'}
    np.savez_compressed(job_dir/'VAL-predictions.npz',**ids,selected=probabilities,step0=probabilities)
    result={**definition,'complete':True,'created_utc':utc(),'completed_utc':utc(),
        'job_plan_sha256':digest(plan_path),'selected_step':0,'selected_checkpoint':info,
        'final_checkpoint':info,'selected_metrics':binary_metrics(ids['labels'],probabilities),
        'parameter_counts':counts(deepcopy(base),'baseline',bridge_type),
        'trajectory':[{'step':0,'metrics':binary_metrics(ids['labels'],probabilities)}],
        'recovery_training':{'successful_updates':0,'attempted_updates':0,'numerical_retries':0},
        'predictions_sha256':digest(job_dir/'VAL-predictions.npz'),'reused':False,
        'wall_seconds':0.,'test_arrays_opened':False,'test_evaluated':False}
    write(job_dir/'job-results.json',result)
    return result


def reuse_pilot_job(job_dir,definition,ids,baseline_prob,pilot_dir,base,bridge_type):
    old=read(pilot_dir/'replacement-results.json'); oldplan=read(pilot_dir/'replacement-plan.json')
    require(old.get('complete') is True and old['source_audit']==definition['source_audit']
            and old['selected_blocks_zero_based']==definition['selected_blocks_zero_based']
            and old['selected_step']==first_best(old['trajectory'])
            and old['recovery_training']['successful_updates']==800,
            'Original pilot must match source/site/first-best/800step policy')
    require(oldplan['recovery']['successful_updates']==800 and oldplan['local_fit']['updates_per_bridge']==300,
            'Original pilot training recipe differs')
    for name,sha in {**oldplan['code_sha256'],**oldplan['source_files_sha256'],**oldplan['original_artifacts_sha256']}.items():
        require(digest(name)==sha,'Original pilot evidence/source changed')
    with np.load(pilot_dir/'VAL-predictions.npz') as z:
        require(all(np.array_equal(z[k],v) for k,v in ids.items())
                and np.array_equal(z['baseline'],baseline_prob),'Pilot exact source/cohort/baseline must match')
        payload={k:z[k].copy() for k in ids}
        payload.update({f'step{s}':z[f'step{s}'].copy() for s in STEPS})
        payload['selected']=z['proposed'].copy()
    job_dir.mkdir(parents=True); plan_path=job_dir/'job-plan.json';write(plan_path,definition)
    np.savez_compressed(job_dir/'VAL-predictions.npz',**payload)
    selected={**old['selected_checkpoint'],'format':'pilot_temporal_v1'}
    require(digest(selected['path'])==selected['sha256'],'Pilot selected model changed')
    result={**definition,'complete':True,'created_utc':utc(),'completed_utc':utc(),
        'job_plan_sha256':digest(plan_path),'selected_step':old['selected_step'],
        'selected_checkpoint':selected,'final_checkpoint':None,'selected_metrics':old['proposed_metrics'],
        'final800_metrics':old['final800_metrics'],'parameter_counts':old['parameter_counts']['proposed'],
        'trajectory':old['trajectory'],'recovery_training':old['recovery_training'],
        'localfit':old['localfit'],'selected_bridge_diagnostics':old['selected_bridge_diagnostics'],
        'predictions_sha256':digest(job_dir/'VAL-predictions.npz'),'reused':True,
        'prior_pilot':{'plan':{'path':str(pilot_dir/'replacement-plan.json'),'sha256':digest(pilot_dir/'replacement-plan.json')},
                       'result':{'path':str(pilot_dir/'replacement-results.json'),'sha256':digest(pilot_dir/'replacement-results.json')}},
        'old_time_breakdown':old['time_breakdown'],'prior_pilot_wall_seconds':old['wall_seconds'],
        'phase_checkpoint_limit':'Original pilot only saved selected400 weights; all four probabilities and final800 metrics retained, final800 weights unavailable.',
        'wall_seconds':0.,'test_arrays_opened':False,'test_evaluated':False}
    write(job_dir/'job-results.json',result)
    return result


def train_job(job_dir,definition,ids,base,cache,teacher_logits,pools,val_waves,chans,
              controls,bridge_module):
    import torch
    from torch.nn import functional as F
    from supervised_label_budget_stable import scaled_update
    mode,seed=definition['mode'],definition['seed']; blocks=definition['selected_blocks_zero_based']
    job_dir.mkdir(parents=True);plan_path=job_dir/'job-plan.json';write(plan_path,definition)
    result={**definition,'complete':False,'created_utc':utc(),'job_plan_sha256':digest(plan_path),
        'trajectory':[],'time_breakdown':{},'time_breakdown_unit':'seconds','test_arrays_opened':False,
        'test_evaluated':False,'reused':False}
    path=job_dir/'job-results.json'; started=time.perf_counter()
    student,metadata=construct_model(base,mode,blocks,controls);result['replacement_metadata']=metadata
    if mode in ('pointwise','temporal','permuted_temporal'):
        result['localfit']=pilot.local_fit(student,cache,blocks,bridge_module)
        result['time_breakdown']['local_fit_seconds']=sum(x['wall_seconds'] for x in result['localfit'])
    else:
        result['localfit']=[];result['time_breakdown']['local_fit_seconds']=0.
    result['parameter_counts']=counts(student,mode,bridge_module.TemporalResidualBridge)
    names,count=pilot.activate_trainables(student,bridge_module.TemporalResidualBridge)
    frozen_before=pilot.frozen_parameter_hash(student)
    student.cuda();predictions=dict(ids);best_value=-float('inf');best_step=None;selected_info=None
    def evaluate(step):
        nonlocal best_value,best_step,selected_info
        _,probability,elapsed=pilot.predict_gpu(student,val_waves,chans,batch_size=64)
        metrics=binary_metrics(ids['labels'],probability)
        result['trajectory'].append({'step':step,'metrics':metrics,'cached_VAL_wall_seconds':elapsed})
        predictions['step'+str(step)]=probability
        state={k:v.detach().cpu().clone() for k,v in student.state_dict().items()}
        checkpoint=job_dir/f'checkpoint-step{step}.pth'
        torch.save({'model':state,'selected_step':step,'mode':mode,'seed':seed,
            'selected_blocks_zero_based':blocks,'source_audit':definition['source_audit'],
            'matrix_plan_sha256':definition['matrix_plan_sha256'],'job_plan_sha256':digest(plan_path),
            'model_kind':'TUAB replacement six-arm ablation'},checkpoint)
        info={'path':str(checkpoint),'sha256':digest(checkpoint),'format':'replacement_ablation_v1'}
        result.setdefault('phase_checkpoints',{})[str(step)]=info
        if metrics['balanced_accuracy']>best_value:
            best_value=metrics['balanced_accuracy'];best_step=step;selected_info=info
        result['selected_step']=best_step;result['selected_checkpoint']=selected_info
        np.savez_compressed(job_dir/'VAL-predictions.npz',**predictions)
        write(path,result)
        print(json.dumps({'phase':'ablation_VAL','seed':seed,'mode':mode,'step':step,
                          'BAcc':metrics['balanced_accuracy'],'selected_step':best_step}),flush=True)
    evaluate(0)
    opt=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=1e-4,weight_decay=.05)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.,growth_interval=2000)
    successful=attempted=skipped=0;history=[];retry_events=[];observed=hashlib.sha256();eval_seconds=0.
    recovery_started=time.perf_counter()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(0);torch.cuda.manual_seed(0);student.train()
        for step in range(800):
            positions=pilot.recovery_positions(step);observed.update(positions.astype(np.int64).tobytes())
            x=torch.from_numpy(pools['recovery'][0][positions]).cuda().reshape(64,23,10,200)/100.
            y=torch.as_tensor(pools['recovery'][1][positions],device='cuda',dtype=torch.float32)
            target=torch.from_numpy(teacher_logits[positions]).cuda()
            rate=pilot.learning_rate(step)
            for group in opt.param_groups:group['lr']=rate
            def closure():
                with torch.amp.autocast('cuda',dtype=torch.float16):
                    logits=student(x,input_chans=chans).reshape(-1)
                    return F.binary_cross_entropy_with_logits(logits.float(),y)+.5*pilot.bernoulli_kd(logits,target)
            loss,event=scaled_update(student,opt,scaler,closure,[0],max_retries=8)
            successful+=1;attempted+=event['attempts'];skipped+=event['skipped_attempts']
            if event['skipped_attempts']:
                retry_events.append({'step':step+1,'learning_rate':rate,'batch_positions':positions.tolist(),**event})
            if (step+1)%50==0:
                item={'step':step+1,'loss':float(loss),'learning_rate':rate,
                      'successful_updates':successful,'attempted_updates':attempted,'numerical_retries':skipped}
                history.append(item);result['recovery_progress']=item;write(path,result)
                print(json.dumps({'phase':'ablation_recovery','seed':seed,'mode':mode,**item}),flush=True)
            del x,y,target,loss,event
            if step+1 in STEPS:
                mark=time.perf_counter();evaluate(step+1);eval_seconds+=time.perf_counter()-mark
    torch.cuda.synchronize()
    result['time_breakdown']['recovery_with_VAL_and_checkpoints_seconds']=time.perf_counter()-recovery_started
    result['time_breakdown']['nested_VAL_and_checkpoint_seconds']=eval_seconds
    require(successful==800 and attempted==800+skipped and first_best(result['trajectory'])==best_step,
            'Fixed800 successful updates/first-best policy required')
    require(pilot.frozen_parameter_hash(student)==frozen_before,'Native frozen weights changed')
    result['recovery_training']={'successful_updates':successful,'attempted_updates':attempted,
        'numerical_retries':skipped,'retry_events':retry_events,'history':history,
        'observed_batch_positions_sha256':observed.hexdigest(),'trainable_names':names,
        'trainable_parameters':count,'native_frozen_weights_unchanged':True,'recovery_seed':0}
    student.zero_grad(set_to_none=True);student.cpu();del opt,scaler;torch.cuda.empty_cache()
    selected=torch.load(selected_info['path'],map_location='cpu',weights_only=False)
    student.load_state_dict(selected['model'],strict=True)
    result['selected_metrics']=next(x['metrics'] for x in result['trajectory'] if x['step']==best_step)
    result['final800_metrics']=result['trajectory'][-1]['metrics']
    result['final_checkpoint']=result['phase_checkpoints']['800']
    predictions['selected']=predictions['step'+str(best_step)]
    np.savez_compressed(job_dir/'VAL-predictions.npz',**predictions)
    result['predictions_sha256']=digest(job_dir/'VAL-predictions.npz')
    if mode in ('pointwise','temporal','permuted_temporal'):
        result['selected_bridge_diagnostics']=[]
        for i in blocks:
            b=student.blocks[i]
            row={'block_zero_based':i,'down_weight_L2':float(b.down.weight.detach().norm()),
                 'up_weight_L2':float(b.up.weight.detach().norm())}
            if hasattr(b,'temporal'):
                row.update(temporal_weight_L2=float(b.temporal.weight.detach().norm()),
                    temporal_off_center_abs_mean=float(b.temporal.weight.detach()[:,:,[0,2]].abs().mean()))
            result['selected_bridge_diagnostics'].append(row)
    result['complete']=True;result['completed_utc']=utc();result['wall_seconds']=time.perf_counter()-started
    write(path,result)
    del student,selected;torch.cuda.empty_cache()
    return result


def profile_models(models,pools,val_waves,chans,bridge_type):
    """All six selected sources measured together; one GPU model at a time."""
    import torch
    from torch.nn import functional as F
    from supervised_label_budget_stable import scaled_update
    hashes={m:hash_state(v) for m,v in models.items()};inference=[];training=[];proofs=[]
    for size in (1,32,128):
        x=torch.from_numpy(val_waves[:size]).cuda().reshape(size,23,10,200)/100.
        for round_index,order in enumerate(balanced_orders(MODES,3,seed=20261204)):
            for mode in order:
                model=deepcopy(models[mode]).cuda().eval()
                with torch.inference_mode():
                    for _ in range(2):
                        with torch.amp.autocast('cuda',dtype=torch.float16):z=model(x,input_chans=chans)
                    torch.cuda.synchronize()
                    for trial in range(5):
                        torch.cuda.reset_peak_memory_stats();allocated=torch.cuda.memory_allocated()/1024**2
                        first,last=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize();started=time.perf_counter();first.record()
                        with torch.amp.autocast('cuda',dtype=torch.float16):z=model(x,input_chans=chans)
                        last.record();torch.cuda.synchronize();wall=1000*(time.perf_counter()-started)
                        peak=torch.cuda.max_memory_allocated()/1024**2
                        require(bool(torch.isfinite(z).all()),'Nonfinite inference profile')
                        inference.append({'mode':mode,'batch_size':size,'round':round_index,'trial':trial,
                            'wall_ms':wall,'cuda_ms':float(first.elapsed_time(last)),
                            'peak_allocated_MiB':peak,'incremental_peak_allocated_MiB':max(0.,peak-allocated)})
                del model,z;torch.cuda.empty_cache()
        del x;torch.cuda.empty_cache()
    x=torch.from_numpy(pools['profile'][0]).cuda().reshape(64,23,10,200)/100.
    y=torch.as_tensor(pools['profile'][1],device='cuda',dtype=torch.float32)
    for round_index,order in enumerate(balanced_orders(MODES,2,seed=20261205)):
        for mode in order:
            model=deepcopy(models[mode]).cpu()
            names,count=pilot.activate_trainables(model,bridge_type)
            require(count==EXPECTED_TRAINABLE[mode] and hash_state(model)==hashes[mode],
                    'Fresh selected model and correct profile parameter mask required')
            model.cuda().train();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.05)
            scaler=torch.amp.GradScaler('cuda',init_scale=1024.,growth_interval=2000)
            successful=attempted=skipped=0
            def update():
                nonlocal successful,attempted,skipped
                def closure():
                    with torch.amp.autocast('cuda',dtype=torch.float16):
                        z=model(x,input_chans=chans).reshape(-1)
                        return F.binary_cross_entropy_with_logits(z.float(),y)
                loss,event=scaled_update(model,opt,scaler,closure,[0],max_retries=8)
                successful+=1;attempted+=event['attempts'];skipped+=event['skipped_attempts']
                return loss,event
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(0);torch.cuda.manual_seed(0)
                for _ in range(5):loss,event=update()
                torch.cuda.synchronize()
                for trial in range(10):
                    torch.cuda.reset_peak_memory_stats();allocated=torch.cuda.memory_allocated()/1024**2
                    first,last=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize();started=time.perf_counter();first.record()
                    loss,event=update();last.record();torch.cuda.synchronize();wall=1000*(time.perf_counter()-started)
                    peak=torch.cuda.max_memory_allocated()/1024**2
                    training.append({'mode':mode,'batch_size':64,'round':round_index,'trial':trial,
                        'wall_ms':wall,'cuda_ms':float(first.elapsed_time(last)),'peak_allocated_MiB':peak,
                        'incremental_peak_allocated_MiB':max(0.,peak-allocated),'successful_updates':1,
                        'attempted_updates':event['attempts'],'numerical_retries':event['skipped_attempts']})
            require(successful==15 and attempted==15+skipped,'All profile updates must succeed')
            proofs.append({'mode':mode,'round':round_index,'trainable_parameters':count,'trainable_names':names,
                'successful_updates':successful,'attempted_updates':attempted,'skipped_attempts':skipped,
                'fresh_optimizer':True,'profile_weights_discarded':True,'persistent_model_saved':False,
                'training_data_split':'train','objective':'BCE only, common all arms'})
            del model,opt,scaler,loss,event;torch.cuda.empty_cache()
    del x,y;torch.cuda.empty_cache()
    require(all(hash_state(models[m])==h for m,h in hashes.items()),'Profile changed selected CPU model sources')
    return {'complete':True,'inference_profiles':inference,'training_profiles':training,'training_profile_proofs':proofs,
        'inference_summary':[dict(mode=m,batch_size=b,**summarize_times([r for r in inference if r['mode']==m and r['batch_size']==b])) for m in MODES for b in (1,32,128)],
        'training_summary':[dict(mode=m,batch_size=64,**summarize_times([r for r in training if r['mode']==m])) for m in MODES],
        'selected_sources_unchanged':True,'test_arrays_opened':False,'test_evaluated':False}


def validate_config(args):
    require(args.seeds==list(SEEDS) and args.modes==list(MODES),'All frozen3sources×6arms required')
    require(args.threads==4,'Frozen four-thread CPU setting required')
    for protected in (args.data_root,args.registry.parent,args.original_study,args.pilot_study):
        require(args.output!=protected and protected not in args.output.parents and args.output not in protected.parents,
                'Output cannot contain/overwrite protected data/source/previous study')
    require(args.output!=args.repo and args.output not in args.repo.parents,'Output cannot overwrite repo root')


def execute(args):
    for name in ('repo','registry','data_root','protocol','output','original_study','pilot_study'):
        setattr(args,name,getattr(args,name).resolve())
    validate_config(args)
    registry,protocol=read(args.registry),read(args.protocol)
    verify_sources(args.repo,args.protocol.parent,protocol,pilot.EXPECTED_PROTOCOL)
    require(registry.get('complete') is True and registry['dataset']=='TUAB','Complete original TUAB registry required')
    require(digest(args.data_root/'tuab_manifest.json')==registry['manifest_sha256'],'Data manifest changed')
    for name,sha in registry['inference_code_sha256'].items():
        require(digest(args.repo/name)==sha,'Original native registry code changed')
    sys.path.insert(0,str(args.repo));import torch
    native=importlib.import_module('run_class_finetuning');utils=importlib.import_module('utils')
    bridge_module=importlib.import_module('temporal_block_replacement')
    controls=importlib.import_module('replacement_ablation_controls')
    require(Path(native.__file__).resolve().parent==args.repo
            and Path(controls.__file__).resolve().parent==HERE,'Wrong owned source/module')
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
    cohorts=pilot.training_cohorts(train_files)
    oldplan=read(args.original_study/'compaction-plan.json')
    prior=read(args.pilot_study/'replacement-plan.json'); prior_result=read(args.pilot_study/'replacement-results.json')
    require(oldplan['batch_size']==64 and prior_result.get('complete') is True,
            'Exact64batch original cohort and completed temporal pilot required')
    require(prior['TRAIN_cohorts']=={k:{'native_indices':v,'window_ids':[hashlib.sha256(train_files[i].encode()).hexdigest() for i in v]} for k,v in cohorts.items()},
            'Matrix TRAIN cohorts must equal guarded pilot cohorts')
    val_indices=np.asarray(oldplan['selected_VAL_native_indices'],dtype=np.int64)
    selected=[val_windows[i] for i in val_indices]
    ids={'source_native_indices':val_indices,'window_ids':np.asarray([hashlib.sha256(w['filename'].encode()).hexdigest() for w in selected]),
        'patient_ids':np.asarray([w['patient_id'] for w in selected]),'recording_ids':np.asarray([w['recording_id'] for w in selected]),
        'labels':np.asarray([w['label'] for w in selected],dtype=np.int64)}
    require(len(val_indices)==2048 and len(set(ids['patient_ids']))==416
            and ids['window_ids'].tolist()==oldplan['selected_VAL_window_ids'],'Exact original2048VAL/416patients required')
    sources=[next(r for r in registry['models'] if r['method']=='lora' and r['seed']==seed) for seed in SEEDS]
    audits=[verify_model_source(args.registry.parent,row,registry,native,load_model=False)[1] for row in sources]
    own_files=[Path(__file__),Path(controls.__file__),Path(bridge_module.__file__),Path(pilot.__file__),
        HERE/'export_recording_probabilities.py',HERE/'run_tuab_paper_priority.py',HERE/'run_tuab_token_compaction.py',
        HERE/'supervised_label_budget_stable.py']
    own={str(p.resolve()):digest(p) for p in own_files}
    protected={str((args.registry.parent/v['path']).resolve()):v['sha256'] for row in sources for v in row['files'].values()}
    old_files=[args.original_study/'compaction-plan.json',args.pilot_study/'replacement-plan.json',
        args.pilot_study/'replacement-results.json',args.pilot_study/'VAL-predictions.npz',
        Path(prior_result['selected_checkpoint']['path'])]
    old_files += [args.original_study/f'lora-seed{s}-VAL-predictions.npz' for s in SEEDS]
    old_hashes={str(p):digest(p) for p in old_files}
    core={'version':VERSION,'dataset':'TUABv3.0.1','source_seeds':list(SEEDS),'modes':list(MODES),
        'root_research_scope_sha256':'66b3d7f2374af781e41f15ec4784e0cde586e17e79b0b919d3448094fdfefdae',
        'source_registry':str(args.registry),'source_registry_sha256':digest(args.registry),'source_audits':audits,
        'protocol':{'path':str(args.protocol),'canonical_sha256':pilot.EXPECTED_PROTOCOL},
        'manifest_sha256':registry['manifest_sha256'],'native_code_sha256':protocol['code_sha256'],
        'code_sha256':own,'source_files_sha256':protected,'prior_artifacts_sha256':old_hashes,
        'selected_VAL_native_indices':val_indices.tolist(),'selected_VAL_window_ids':ids['window_ids'].tolist(),
        'selected_VAL_patient_ids':ids['patient_ids'].tolist(),'VAL_sample_count':2048,'VAL_patient_count':416,
        'TRAIN_cohorts':prior['TRAIN_cohorts'],'block_selection':prior['block_selection'],
        'local_fit':prior['local_fit'],'recovery':{**prior['recovery'],'recovery_seed':0},
        'bridge':prior['bridge'],'permuted_temporal':{'permutation':[0,2,4,6,8,1,3,5,7,9],
            'same_capacity_as_temporal':True,'scope':'Permute only time-convolution input, inverse its output; originalskip andCLS unchanged; per-electrode boundaries retained; indexing cost included'},
        'expected_trainable_parameters':EXPECTED_TRAINABLE,
        'reuse':{'seed0_temporal_only':True,'policy':'Exact old source/cohorts/recipe/fourVALcheckpoints; use oldselected400 model, no rerun; final800weights unavailable'},
        'profile':prior['profile'],'precision':{'source_checkpoint_backend':'manual','common_runtime_backend':'sdpa',
            'autocast':'float16','TF32':False,'cudnn_benchmark':False,'deterministic_algorithms':True},
        'planned_new_recovery_jobs':14,'successful_updates_per_new_job':800,
        'primary_contrast':'temporal vs pointwise','secondary_contrasts':['temporal vs permuted_temporal','temporal vs continued_lora','temporal vs delete','temporal vs frozenbaseline'],
        'test_arrays_opened':False,'test_evaluated':False,'manuscript_modified':False,
        'selection_policy':'First maximum sampled2048VAL BAcc atsteps0/200/400/800; fixed BEFORE fullVAL/TEST. No fullVAL-based retuning.',
        'limits':'Post-training compression; original50epoch teacher cost prepaid. Three original source seeds, common recoveryRNG0 and paired batch order; not three independent recoveryinitializations. '
            'All positive/negative arms retained. SampledVAL is reused for checkpointselection; finalTEST must be separately frozen and executed only afteralltraining/profiling. '
            'Common recovery800steps does not give allarms identicalFLOPs; bridge localfit preparation cost is counted separately. '
            'Permuted temporal has identicalparametercount butadditional indexing cost. Runtime trials are not additional trainingseeds.'}
    config_sha=canonical(core);plan_path=args.output/'ablation-plan.json'
    if plan_path.exists():
        plan=read(plan_path)
        require(plan['configuration_sha256']==config_sha and {k:v for k,v in plan.items() if k not in ('created_utc','configuration_sha256')}==core,
                'Existing matrix plan/configuration differs; no unsafe resume')
    else:
        plan={**core,'created_utc':utc(),'configuration_sha256':config_sha}
    if not args.train:
        print(json.dumps({'CPU_audit_only':True,'GPU_started':False,'plan':plan}),flush=True);return plan
    require(HERE==Path('/workspace/iot/cross_task') and args.repo==Path('/workspace/iot/LaBraM'),
            'GPU only exact owned original authorized workspace workspace')
    registry_out=args.output/'selected-models-registry.json';report_path=args.output/'ablation-results.json'
    if registry_out.exists():
        completed=read(registry_out)
        require(completed.get('complete') and completed.get('frozen') and completed['ablation_plan']['sha256']==digest(plan_path),
                'Partial/changed final registry may not be overwritten')
        require(digest(completed['ablation_report']['path'])==completed['ablation_report']['sha256'],
                'Completed matrix report changed')
        for row in completed['models']:
            for key in ('selected_checkpoint','final_checkpoint','job_results','job_plan'):
                info=row.get(key)
                if info: require(digest(info['path'])==info['sha256'],'Completed model/job evidence changed')
        for info in completed['resource_profiles']:
            require(digest(info['path'])==info['sha256'],'Completed resource evidence changed')
        print(json.dumps({'already_complete':True,'registry':str(registry_out),'sha256':digest(registry_out)}));return
    require(shutil.disk_usage(args.repo).free>3*1024**3,'At least3GiB free required for phase checkpoints')
    idle_gpu();args.output.mkdir(parents=True,exist_ok=True)
    if not plan_path.exists():write(plan_path,plan)
    matrix_sha=digest(plan_path)
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    report={'version':VERSION,'complete':False,'created_utc':utc(),'plan_sha256':matrix_sha,'configuration_sha256':config_sha,
        'models':[],'source_seeds':list(SEEDS),'modes':list(MODES),'resource_profiles':[],
        'test_arrays_opened':False,'test_evaluated':False,'manuscript_modified':False,'limits':core['limits']}
    began=time.perf_counter()
    def load_rows(dataset,windows,indices):
        waves=np.empty((len(indices),23,2000),dtype=np.float32);labels=np.empty(len(indices),dtype=np.int64)
        for row,index in enumerate(indices):
            x,y=dataset[int(index)];waves[row]=x.numpy();labels[row]=y
            require(y==windows[int(index)]['label'] and np.isfinite(waves[row]).all(),'Native data/label alignment failed')
        return waves,labels
    val_waves,val_y=load_rows(val_ds,val_windows,val_indices)
    require(np.array_equal(val_y,ids['labels']),'VAL target alignment failed')
    pools={k:load_rows(train_ds,train_windows,v) for k,v in cohorts.items()};chans=utils.get_input_chans(CHANNELS)
    for source,audit in zip(sources,audits):
        seed=source['seed'];seed_root=args.output/f'seed{seed}';seed_root.mkdir(exist_ok=True)
        base,proof=verify_model_source(args.registry.parent,source,registry,native)
        require(proof==audit,'Runtime original source audit changed')
        base.set_attention_backend('sdpa');base.requires_grad_(False).eval();source_hash=hash_state(base)
        base.cuda();_,baseline_prob,base_elapsed=pilot.predict_gpu(base,val_waves,chans,batch_size=64)
        with np.load(args.original_study/f'lora-seed{seed}-VAL-predictions.npz') as old:
            require(all(np.array_equal(old[k],v) for k,v in ids.items()) and np.array_equal(old['none'],baseline_prob),
                    'Original same-batch SDPA baseline must remain bitexact for every source')
        scores=pilot.teacher_scores(base,pools['local_fit'][0],chans);blocks=pilot.choose_blocks(scores)
        selection={'matrix_plan_sha256':matrix_sha,'seed':seed,'source_audit':audit,'scores':scores,
                   'selected_blocks_zero_based':blocks,'TRAIN_only':True,'calibration_count':512,
                   'baseline_VAL_wall_seconds':base_elapsed}
        selection_path=seed_root/'TRAIN-selection.json'
        if selection_path.exists():
            prior_selection=read(selection_path)
            require(all(prior_selection[k]==selection[k] for k in ('matrix_plan_sha256','seed','source_audit','scores','selected_blocks_zero_based','TRAIN_only','calibration_count')),
                    'Resumed TRAIN selection differs')
        else:write(selection_path,selection)
        definitions={m:job_definition(matrix_sha,audit,m,blocks,args.registry,digest(args.registry)) for m in MODES}
        pending=[m for m in MODES if not (seed_root/m).exists() and m!='baseline' and not (m=='temporal' and seed==0)]
        cache=pilot.teacher_block_cache(base,pools['local_fit'][0],chans,blocks) if any(m in pending for m in ('pointwise','temporal','permuted_temporal')) else None
        teacher_logits=pilot.predict_gpu(base,pools['recovery'][0],chans,batch_size=64)[0] if pending else None
        base.cpu();torch.cuda.empty_cache();require(hash_state(base)==source_hash,'Teacher extraction changed source')
        print(json.dumps({'phase':'ablation_source_ready','seed':seed,'selected_blocks_zero_based':blocks,'pending':pending}),flush=True)
        for mode in MODES:
            job_dir=seed_root/mode;definition=definitions[mode]
            if job_dir.exists():
                result=verify_completed_job(job_dir,definition)
            elif mode=='baseline':
                source_checkpoint=(args.registry.parent/source['files']['checkpoint']['path']).resolve()
                result=create_baseline_job(job_dir,definition,ids,baseline_prob,source_checkpoint,base,bridge_module.TemporalResidualBridge)
            elif mode=='temporal' and seed==0:
                result=reuse_pilot_job(job_dir,definition,ids,baseline_prob,args.pilot_study,base,bridge_module.TemporalResidualBridge)
            else:
                result=train_job(job_dir,definition,ids,base,cache,teacher_logits,pools,val_waves,chans,controls,bridge_module)
            row=row_from_job(job_dir,result,job_dir/'job-plan.json');report['models'].append(row)
            write(report_path,report)
            print(json.dumps({'phase':'ablation_job_complete','seed':seed,'mode':mode,'reused':result.get('reused',False),
                'selected_step':result['selected_step'],'BAcc':result['selected_metrics']['balanced_accuracy']}),flush=True)
        del cache,teacher_logits;torch.cuda.empty_cache()
        resource_path=seed_root/'resource-profiles.json'
        rows=[r for r in report['models'] if r['seed']==seed]
        source_refs={r['mode']:r['selected_checkpoint']['sha256'] for r in rows}
        if resource_path.exists():
            resources=read(resource_path)
            require(resources.get('complete') and resources['matrix_plan_sha256']==matrix_sha
                    and resources['selected_checkpoint_hashes']==source_refs,'Complete common resource evidence changed')
        else:
            models={r['mode']:reconstruct_selected_model(r,args.registry,native)[0] for r in rows}
            resources=profile_models(models,pools,val_waves,chans,bridge_module.TemporalResidualBridge)
            resources.update(seed=seed,matrix_plan_sha256=matrix_sha,selected_checkpoint_hashes=source_refs)
            write(resource_path,resources);del models;torch.cuda.empty_cache()
        report['resource_profiles'].append({'seed':seed,'path':str(resource_path),'sha256':digest(resource_path)})
        require(hash_state(base)==source_hash,'Source CPU teacher changed across jobs/profiles')
        del base;torch.cuda.empty_cache();write(report_path,report)
    require(len(report['models'])==18 and {(r['seed'],r['mode']) for r in report['models']}=={(s,m) for s in SEEDS for m in MODES},
            'All six arms and three sources required before freezing')
    for p,sha in {**own,**protected,**old_hashes}.items():require(digest(p)==sha,'Protected source/evidence changed: '+p)
    verify_sources(args.repo,args.protocol.parent,protocol,pilot.EXPECTED_PROTOCOL)
    require(digest(args.registry)==plan['source_registry_sha256'],'Original source registry changed')
    report['complete']=True;report['resources_complete']=True;report['completed_utc']=utc()
    report['wall_seconds']=time.perf_counter()-began;report['new_recovery_jobs']=sum(not r['reused'] and r['mode']!='baseline' for r in report['models'])
    report['reused_recovery_jobs']=sum(r['reused'] for r in report['models'])
    report['post_source_guard']={'all_unchanged':True,'native12_verified':True}
    report['selected_registry_path']=str(registry_out);write(report_path,report)
    selected_registry={'version':VERSION,'complete':True,'frozen':True,'resources_complete':True,'created_utc':utc(),
        'models':report['models'],'modes':list(MODES),'source_seeds':list(SEEDS),
        'source_registry':{'path':str(args.registry),'sha256':digest(args.registry)},
        'protocol':core['protocol'],'native_code_sha256':core['native_code_sha256'],
        'code_sha256':core['code_sha256'],'source_files_sha256':core['source_files_sha256'],
        'ablation_plan':{'path':str(plan_path),'sha256':digest(plan_path)},
        'ablation_report':{'path':str(report_path),'sha256':digest(report_path)},
        'resource_profiles':report['resource_profiles'],'test_arrays_opened':False,'test_evaluated':False,
        'model_selection':'Frozen sampledVAL first best at0/200/400/800. FullVAL/TEST cannot change any selection.',
        'limits':core['limits']}
    write(registry_out,selected_registry)
    print(json.dumps({'complete':True,'models':18,'new_recovery_jobs':report['new_recovery_jobs'],
        'reused_recovery_jobs':report['reused_recovery_jobs'],'registry':str(registry_out),
        'registry_sha256':digest(registry_out),'wall_seconds':report['wall_seconds']}),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('/workspace/iot/LaBraM'))
    p.add_argument('--registry',type=Path,default=Path('/workspace/iot/LaBraM/outputs/recording-budget-20261203/model-sources/registry.json'))
    p.add_argument('--data-root',type=Path,default=Path('/workspace/iot/data/processed-v3.0.1'))
    p.add_argument('--protocol',type=Path,default=Path('/workspace/iot/LaBraM/outputs/a6000-matrix-seed0-50ep/remote-protocol.json'))
    p.add_argument('--original-study',type=Path,default=Path('/workspace/iot/LaBraM/outputs/token-compaction-20261204-screen'))
    p.add_argument('--pilot-study',type=Path,default=Path('/workspace/iot/LaBraM/outputs/temporal-replacement-20261204-main-first'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    p.add_argument('--modes',nargs='+',default=list(MODES));p.add_argument('--threads',type=int,default=4)
    p.add_argument('--train','--execute',dest='train',action='store_true')
    return p


if __name__=='__main__':
    args=parser().parse_args()
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]=str(args.threads)
    execute(args)
