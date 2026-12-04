"""CPU-only paper tables and figures from the complete frozen six-arm study.

Never loads models, EEG, optimizers, or a GPU. Requires all eighteen selected
models, both full evaluation cohorts, and completed paired patient bootstrap.
All six methods are retained irrespective of whether the temporal method wins.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


MODES = ('baseline', 'continued_lora', 'delete', 'pointwise', 'temporal', 'permuted_temporal')
SEEDS = (0, 1, 2)
SPLITS = ('val', 'test')
STEPS = (0, 200, 400, 800)
CONTRASTS = ('pointwise', 'permuted_temporal', 'continued_lora', 'delete')
METRICS = ('accuracy', 'balanced_accuracy', 'roc_auc', 'average_precision', 'pr_auc')
TIMING = ('wall_ms', 'cuda_ms', 'peak_allocated_MiB', 'incremental_peak_allocated_MiB')
TRAINABLE = dict(baseline=77401, continued_lora=77401, delete=64601,
                 pointwise=78201, temporal=78297, permuted_temporal=78297)
LABELS = dict(baseline='Frozen LoRA', continued_lora='LoRA + recovery', delete='Block deletion',
              pointwise='Pointwise bridge', temporal='Temporal bridge', permuted_temporal='Permuted-time bridge')
KOREAN = dict(baseline='기존 LoRA', continued_lora='LoRA 추가 복구 학습', delete='단순 블록 삭제',
              pointwise='시간 처리 없는 대체 모듈', temporal='제안 시간축 대체 모듈',
              permuted_temporal='고정 순열 시간축 대조군')
COLORS = dict(baseline='#39424E', continued_lora='#FFD400', delete='#D0D4DC',
              pointwise='#959DA8', temporal='#EA3680', permuted_temporal='#626B78')
MARKERS = dict(baseline='o', continued_lora='s', delete='^', pointwise='D',
               temporal='o', permuted_temporal='P')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same(a, b):
    return bool(np.isclose(a, b, rtol=1e-10, atol=1e-12))


def local_artifact(remote, remote_root, local_root):
    """Map a frozen remote artifact into a downloaded evidence subtree safely."""
    try:
        relative = PurePosixPath(remote).relative_to(PurePosixPath(remote_root))
    except ValueError as error:
        raise ValueError('Artifact is outside its frozen evidence root: '+str(remote)) from error
    require('..' not in relative.parts, 'Parent traversal in artifact path')
    root = Path(local_root).resolve()
    result = root.joinpath(*relative.parts).resolve()
    require(root in result.parents and result.is_file(), 'Missing local frozen evidence: '+str(result))
    return result


def array_hash(array):
    x = np.ascontiguousarray(array)
    require(x.dtype.kind != 'O', 'Object-array evidence is not accepted')
    digest = hashlib.sha256()
    digest.update(str(x.dtype).encode())
    digest.update(json.dumps(list(x.shape)).encode())
    digest.update(x.tobytes())
    return digest.hexdigest()


def metrics(labels, scores):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score,
        average_precision_score, confusion_matrix, precision_recall_curve, auc)
    y, p = np.asarray(labels), np.asarray(scores)
    require(y.shape == p.shape and y.ndim == 1 and set(y.tolist()) == {0, 1}
            and np.isfinite(p).all() and bool(((p >= 0) & (p <= 1)).all()),
            'Finite paired binary predictions required')
    prediction = p >= .5
    precision, recall, _ = precision_recall_curve(y, p)
    return dict(accuracy=float(accuracy_score(y, prediction)),
        balanced_accuracy=float(balanced_accuracy_score(y, prediction)),
        roc_auc=float(roc_auc_score(y, p)), average_precision=float(average_precision_score(y, p)),
        pr_auc=float(auc(recall, precision)), confusion=confusion_matrix(y, prediction, labels=[0, 1]).tolist())


def timing_summary(records):
    require(bool(records), 'Missing timing trials')
    output = {'trials': len(records)}
    for key in TIMING:
        values = np.asarray([row[key] for row in records], dtype=np.float64)
        require(np.isfinite(values).all() and bool((values >= 0).all()), 'Invalid time/memory values')
        for name, value in [('median', np.median(values)), ('q25', np.quantile(values, .25)),
                            ('q75', np.quantile(values, .75))]:
            output[key+'_'+name] = float(value)
    return output


def freeze_keys(rows):
    keys = [(row['seed'], row['mode']) for row in rows]
    require(len(keys) == len(set(keys)) == 18 and set(keys) == {(s, m) for s in SEEDS for m in MODES},
            'Every fixed source parent and all six methods must be present')
    return {key: row for key, row in zip(keys, rows)}


def audit(training_root, evaluation_root):
    """Recompute paired metrics/statistics without reading raw EEG or models."""
    training_root, evaluation_root = Path(training_root), Path(evaluation_root)
    registry_path = training_root/'selected-models-registry.json'
    registry = read(registry_path)
    matrix_plan_path, matrix_report_path = training_root/'ablation-plan.json', training_root/'ablation-results.json'
    matrix_plan, matrix_report = read(matrix_plan_path), read(matrix_report_path)
    eval_plan_path, eval_report_path = evaluation_root/'evaluation-plan.json', evaluation_root/'evaluation-results.json'
    plan, report = read(eval_plan_path), read(eval_report_path)
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        require(checks[name], 'Evidence audit failed: '+name)

    for name, data in [('registry', registry), ('matrix_plan', matrix_plan),
                       ('matrix_report', matrix_report), ('evaluation_plan', plan), ('evaluation_report', report)]:
        check(name+'_not_fixture', not data.get('execution_fixture', False))
    check('registry_complete_frozen_resources', all(registry.get(k) is True for k in ('complete','frozen','resources_complete')))
    check('matrix_complete', matrix_report.get('complete') is True and matrix_report.get('resources_complete') is True)
    check('matrix_plan_binding', matrix_report['plan_sha256'] == sha(matrix_plan_path)
          == registry['ablation_plan']['sha256'])
    check('matrix_report_binding', registry['ablation_report']['sha256'] == sha(matrix_report_path))
    check('evaluation_complete', all(report.get(k) is True for k in ('complete','predictions_complete','test_evaluated')))
    check('evaluation_plan_binding', report['plan_sha256'] == sha(eval_plan_path))
    check('selected_registry_binding', plan['training_registry_sha256'] == sha(registry_path)
          == report['source_training_registry_sha256'])
    check('selection_frozen_before_evaluation', plan.get('all_model_selection_complete_before_evaluation') is True
          and report.get('model_selection_completed_before_evaluation') is True
          and report.get('no_training_or_model_selection') is True)
    check('no_TEST_during_training', registry.get('test_evaluated') is False
          and registry.get('test_arrays_opened') is False and matrix_report.get('test_evaluated') is False)
    rows = freeze_keys(registry['models'])
    check('matrix_rows_match_registry', matrix_report['models'] == registry['models'])
    check('new14_reused1', matrix_report['new_recovery_jobs'] == 14 and matrix_report['reused_recovery_jobs'] == 1)
    matrix_remote = str(PurePosixPath(registry['ablation_plan']['path']).parent)
    evaluation_remote = plan['output']
    job_evidence = {}
    local_fit_rows = []
    cost_rows = []
    for (seed, mode), row in rows.items():
        prefix = f'source{seed}_{mode}'
        job_path = local_artifact(row['job_results']['path'], matrix_remote, training_root)
        job_plan_path = local_artifact(row['job_plan']['path'], matrix_remote, training_root)
        check(prefix+'_job_result_hash', sha(job_path) == row['job_results']['sha256'])
        check(prefix+'_job_plan_hash', sha(job_plan_path) == row['job_plan']['sha256'])
        job, job_plan = read(job_path), read(job_plan_path)
        check(prefix+'_job_complete', job.get('complete') is True and job['job_plan_sha256'] == sha(job_plan_path))
        check(prefix+'_source_and_mode', job['mode'] == mode and job['seed'] == seed
              and job['source_audit'] == row['source_audit'] and row['source_audit']['seed'] == seed)
        check(prefix+'_selected_weight_binding', job['selected_checkpoint'] == row['selected_checkpoint']
              and job['selected_step'] == row['selected_step'])
        check(prefix+'_trainable_count', row['parameter_counts']['trainable'] == TRAINABLE[mode]
              == job['parameter_counts']['trainable'])
        expected_native = 12 if mode in ('baseline','continued_lora') else 10
        check(prefix+'_native_block_count', row['parameter_counts']['native_Transformer_blocks'] == expected_native)
        check(prefix+'_no_TEST_in_job', job.get('test_evaluated') is False and job.get('test_arrays_opened') is False)
        if mode == 'baseline':
            check(prefix+'_no_recovery', job['recovery_training']['successful_updates'] == 0 and row['selected_step'] == 0)
        else:
            trajectory = job['trajectory']
            check(prefix+'_four_fixed_evaluations', [r['step'] for r in trajectory] == list(STEPS))
            first = max(trajectory, key=lambda r:r['metrics']['balanced_accuracy'])['step']
            check(prefix+'_first_best_VAL', first == row['selected_step'])
            proof = job['recovery_training']
            check(prefix+'_800_successful', proof['successful_updates'] == 800
                  and proof['attempted_updates'] == 800+proof['numerical_retries'])
            check(prefix+'_recipe', job_plan['recovery_seed'] == 0
                  and job_plan['successful_recovery_updates'] == 800)
        check(prefix+'_only_guarded_reuse', row['reused'] == (seed == 0 and mode == 'temporal'))
        job_evidence[(seed,mode)] = job
        breakdown = job.get('old_time_breakdown',job.get('time_breakdown',{}))
        paid_recovery = breakdown.get('recovery_with_VAL_and_checkpoints_seconds',
                          breakdown.get('recovery_with_VAL_and_checkpoint_selection',0.))
        cost_rows.append(dict(source_parent_seed=seed, mode=mode, method=LABELS[mode],
            selected_recovery_step=row['selected_step'],
            paid_successful_recovery_updates=job['recovery_training']['successful_updates'],
            paid_attempted_recovery_updates=job['recovery_training']['attempted_updates'],
            reused_prior_pilot=row['reused'], new_job_execution_wall_seconds=job['wall_seconds'],
            paid_local_bridge_fit_seconds=sum(f['wall_seconds'] for f in job.get('localfit',[])),
            paid_recovery_including_sampled_VAL_and_checkpoint_seconds=paid_recovery,
            historical_prior_pilot_total_wall_seconds=job.get('prior_pilot_wall_seconds',''),
            scope='All800 recovery updates are paid regardless of selected step. Historical reused-pilot wall includes different shared preparation/profiling and is not directly matched to a new per-job wall. Shared source feature/logit extraction is outside per-job wall; nested cost fields must not be summed.'))
        for fit in job.get('localfit', []):
            local_fit_rows.append(dict(source_parent_seed=seed, mode=mode, method=LABELS[mode],
                block_one_based=fit['block_zero_based']+1,
                successful_updates=fit['successful_updates'],
                TRAIN_calibration_first64_initial_normalized_residual_MSE=fit['initial_first64_normalized_residual_MSE'],
                TRAIN_calibration_first64_final_normalized_residual_MSE=fit['final_first64_normalized_residual_MSE'],
                fit_wall_seconds=fit['wall_seconds'],
                scope='TRAIN calibration fit diagnostic, not held-out reconstruction or physiological evidence'))

    all_evaluations = report['runs']
    check('all36_evaluations', len(all_evaluations) == 36 and len({(r['split'],r['seed'],r['mode']) for r in all_evaluations}) == 36)
    per_source, metric_maps, split_ids = [], {}, {}
    for split in SPLITS:
        current_rows = [r for r in all_evaluations if r['split'] == split]
        freeze_keys(current_rows)
        signature = plan['split_signatures'][split]
        check(split+'_full_cohort', signature['windows'] == {'val':72180,'test':36945}[split]
              and signature['patients'] == {'val':416,'test':253}[split])
        metric_maps[split] = {}
        for current in current_rows:
            seed,mode = current['seed'],current['mode']; selected = rows[(seed,mode)]
            prefix = f'{split}_source{seed}_{mode}'
            prediction_path = local_artifact(current['prediction_file']['path'], evaluation_remote, evaluation_root)
            check(prefix+'_export_hash', sha(prediction_path) == current['prediction_file']['sha256'])
            check(prefix+'_frozen_checkpoint', current['selected_checkpoint'] == selected['selected_checkpoint']
                  and current['selected_step'] == selected['selected_step'])
            check(prefix+'_retained_attention_count', current['retained_native_attention_blocks']
                  == (12 if mode in ('baseline','continued_lora') else 10))
            with np.load(prediction_path, allow_pickle=False) as z:
                ids = {k:np.array(z[k],copy=True) for k in signature['identifier_arrays_sha256']}
                for name,value in ids.items():
                    check(prefix+'_'+name+'_frozen_ids', array_hash(value) == signature['identifier_arrays_sha256'][name])
                if split not in split_ids:
                    split_ids[split] = ids
                else:
                    check(prefix+'_paired_windows', all(np.array_equal(v,split_ids[split][k]) for k,v in ids.items()))
                probability = np.array(z['probabilities'],copy=True)
            actual = metrics(ids['labels'],probability)
            check(prefix+'_all_windows', len(probability) == signature['windows'] == current['window_count'])
            for name in METRICS:
                check(prefix+'_'+name+'_replay', same(actual[name],current['window_metrics'][name]))
            check(prefix+'_confusion_replay', actual['confusion'] == current['window_metrics']['confusion'])
            metric_maps[split][(seed,mode)] = actual
            item = dict(split=split, source_parent_seed=seed, mode=mode, method=LABELS[mode],
                selected_recovery_step=selected['selected_step'], total_parameters=selected['parameter_counts']['total'],
                trainable_parameters=selected['parameter_counts']['trainable'],
                selected_blocks_one_based=json.dumps([i+1 for i in selected['selected_blocks_zero_based']]),
                original_teacher_selected_epoch=selected['source_audit']['selected_epoch'],
                windows=signature['windows'], patients=signature['patients'], **{k:actual[k] for k in METRICS})
            item['balanced_accuracy_percent'] = actual['balanced_accuracy']*100
            item['confusion'] = json.dumps(actual['confusion'])
            record = current['supplementary_recording_mean']
            recording_ids, recording_inverse = np.unique(ids['recording_ids'],return_inverse=True)
            recording_counts = np.bincount(recording_inverse)
            recording_positive = np.bincount(recording_inverse,weights=ids['labels'])
            check(prefix+'_recording_label_consistency', np.all((recording_positive == 0)
                  | (recording_positive == recording_counts)))
            recording_actual = metrics((recording_positive > 0).astype(np.int64),
                np.bincount(recording_inverse,weights=probability)/recording_counts)
            check(prefix+'_recording_count', len(recording_ids) == record['recordings'])
            for name in METRICS:
                check(prefix+'_recording_'+name+'_replay', same(recording_actual[name],record['metrics'][name]))
            item.update(recordings=record['recordings'], supplementary_recording_BAcc=record['metrics']['balanced_accuracy'])
            per_source.append(item)
            del probability

    summaries = []
    contrast_rows = []
    for split in SPLITS:
        stored = {r['mode']:r for r in report['summaries'][split]}
        check(split+'_all_six_summaries', set(stored) == set(MODES))
        for mode in MODES:
            summary = {'split':split, 'mode':mode, 'method':LABELS[mode], 'source_parents':3,
                       'source_parent_seeds':'0;1;2','recovery_RNG_seed':0}
            for name in METRICS:
                values = np.asarray([metric_maps[split][(s,mode)][name] for s in SEEDS])
                summary[name+'_mean'],summary[name+'_SD'] = float(values.mean()),float(values.std(ddof=1))
                check(f'{split}_{mode}_{name}_mean', same(summary[name+'_mean'],stored[mode][name+'_mean']))
                check(f'{split}_{mode}_{name}_SD', same(summary[name+'_SD'],stored[mode][name+'_SD_across_three_source_parents']))
            summaries.append(summary)
        bootstrap = report['patient_cluster_bootstrap'][split]
        check(split+'_paired_bootstrap_budget', bootstrap['resamples'] == 2000 and bootstrap['RNG_seed'] == 5701
              and bootstrap['patient_clusters'] == plan['split_signatures'][split]['patients'])
        n = bootstrap['patient_clusters'];rng = np.random.default_rng(5701)
        draws = rng.integers(0,n,size=(2000,n)); draw_counts = np.zeros((2000,n),dtype=np.int32)
        np.add.at(draw_counts,(np.arange(2000)[:,None],draws),1)
        check(split+'_paired_draw_hash', array_hash(draw_counts) == bootstrap['paired_patient_draw_counts_SHA256'])
        for other in CONTRASTS:
            entries = bootstrap['contrasts']['temporal_minus_'+other]
            for name in ('balanced_accuracy','roc_auc','average_precision'):
                values = np.asarray([metric_maps[split][(s,'temporal')][name]-metric_maps[split][(s,other)][name] for s in SEEDS])
                point = float(values.mean()); entry = entries[name]; low,high = entry['patient_cluster_percentile_CI95']
                check(f'{split}_{other}_{name}_paired_point', same(point,entry['mean_paired_difference']))
                check(f'{split}_{other}_{name}_valid_CI', np.isfinite([low,high]).all() and low <= high
                      and 1900 < entry['valid_resamples'] <= 2000)
                factor = 100 if name == 'balanced_accuracy' else 1
                contrast_rows.append(dict(split=split, comparator=other, metric=name,
                    units='percentage_points' if factor == 100 else 'score_difference',
                    temporal_minus_comparator_mean=point*factor, source_parent_SD=float(values.std(ddof=1))*factor,
                    patient_cluster_CI95_low=low*factor, patient_cluster_CI95_high=high*factor,
                    patient_clusters=n, valid_resamples=entry['valid_resamples'], source_parent_models=3,
                    source_parent_seeds='0;1;2', recovery_RNG_seed=0,
                    primary=other == 'pointwise' and name == 'balanced_accuracy'))

    resource_rows = []
    for info in registry['resource_profiles']:
        seed = info['seed']; path = local_artifact(info['path'],matrix_remote,training_root)
        check(f'resource_source{seed}_hash', sha(path) == info['sha256'])
        data = read(path)
        check(f'resource_source{seed}_complete', data.get('complete') is True
              and data.get('selected_sources_unchanged') is True and data['matrix_plan_sha256'] == sha(matrix_plan_path))
        check(f'resource_source{seed}_selected_models', data['selected_checkpoint_hashes'] == {
            m:rows[(seed,m)]['selected_checkpoint']['sha256'] for m in MODES})
        for phase,batches,rounds,trials in [('inference',(1,32,128),3,5),('training',(64,),2,10)]:
            records = data[phase+'_profiles']
            keys = [(r['mode'],r['batch_size'],r['round'],r['trial']) for r in records]
            expected = {(m,b,r,t) for m in MODES for b in batches for r in range(rounds) for t in range(trials)}
            check(f'resource_source{seed}_{phase}_trials', len(keys) == len(set(keys)) and set(keys) == expected)
            stored = {(r['mode'],r['batch_size']):r for r in data[phase+'_summary']}
            for mode in MODES:
                for batch in batches:
                    chosen = [r for r in records if r['mode'] == mode and r['batch_size'] == batch]
                    summary = timing_summary(chosen)
                    for name,value in summary.items():
                        check(f'resource_{seed}_{phase}_{mode}_{batch}_{name}',
                              value == stored[(mode,batch)][name] if name == 'trials' else same(value,stored[(mode,batch)][name]))
                    resource_rows.append(dict(source_parent_seed=seed, phase=phase, mode=mode,
                        method=LABELS[mode], batch_size=batch, **summary))
        proofs = data['training_profile_proofs']
        check(f'resource_source{seed}_profile_copies', len(proofs) == 12 and {
            (r['mode'],r['round']) for r in proofs} == {(m,r) for m in MODES for r in range(2)})
        for proof in proofs:
            check(f'resource_{seed}_{proof["mode"]}_round{proof["round"]}_discarded_updates',
                  proof['trainable_parameters'] == TRAINABLE[proof['mode']]
                  and proof['successful_updates'] == 15
                  and proof['attempted_updates'] == 15+proof['skipped_attempts']
                  and proof['fresh_optimizer'] is True and proof['profile_weights_discarded'] is True
                  and proof['persistent_model_saved'] is False and proof['training_data_split'] == 'train')
    resource_summaries = []
    for phase,batches in [('inference',(1,32,128)),('training',(64,))]:
        for mode in MODES:
            for batch in batches:
                chosen = [r for r in resource_rows if r['phase'] == phase and r['mode'] == mode and r['batch_size'] == batch]
                check(f'{phase}_{mode}_{batch}_three_sources', len(chosen) == 3 and {r['source_parent_seed'] for r in chosen} == set(SEEDS))
                row = dict(phase=phase, mode=mode, method=LABELS[mode], batch_size=batch,
                           source_parents=3, statistic='mean and SD of three per-source timing medians')
                for name in TIMING:
                    values = np.asarray([r[name+'_median'] for r in chosen])
                    row[name+'_mean_of_medians'] = float(values.mean())
                    row[name+'_SD_of_medians'] = float(values.std(ddof=1))
                resource_summaries.append(row)
    evidence = dict(training_registry_SHA256=sha(registry_path), matrix_plan_SHA256=sha(matrix_plan_path),
        matrix_report_SHA256=sha(matrix_report_path), evaluation_plan_SHA256=sha(eval_plan_path),
        evaluation_report_SHA256=sha(eval_report_path), execution_fixture=False,
        checks=checks, checks_passed=len(checks), all_checks_passed=all(checks.values()),
        all_six_methods_retained=True, original_teacher_adaptation_source_seeds=list(SEEDS), recovery_RNG_seed=0,
        scope='Post-training compression. Source-parent SD and timing-IQR describe different variation. Patient bootstrap conditional on the three frozen source-parent models; no independently randomized recovery-seed or multiplicity-adjusted confirmatory claim.',
        pointwise_capacity_note='Two pointwise bridges have96 fewer parameters than temporal; permuted-temporal matches all learned parameter counts exactly, with additional indexing overhead included in timing.',
        manuscript_modified=False, GPU_used_by_this_report=False)
    return dict(evidence=evidence, registry=registry, evaluation=report, rows=rows, per_source=per_source,
                summaries=summaries, contrasts=contrast_rows, resources=resource_rows,
                resource_summaries=resource_summaries, metrics=metric_maps,
                local_fit_rows=local_fit_rows, cost_rows=cost_rows)


def csv_write(path, rows):
    require(bool(rows), 'No rows for '+str(path))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9.5,
        'axes.labelsize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':8,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})


def draw_quality_pareto(data, output, fixture=False):
    style(); summary = {(r['split'],r['mode']):r for r in data['summaries']}
    resources = {(r['phase'],r['mode'],r['batch_size']):r for r in data['resource_summaries']}
    fig, axes = plt.subplots(2,2,figsize=(7.6,5.8),layout='constrained')
    for ax,metric,title,factor in zip(axes.flat[:3],('balanced_accuracy','roc_auc','average_precision'),
            ('(a) TEST balanced accuracy','(b) TEST AUROC','(c) TEST average precision'),(100,1,1)):
        for index,mode in enumerate(MODES):
            row = summary[('test',mode)]
            ax.errorbar(row[metric+'_mean']*factor,index,xerr=row[metric+'_SD']*factor,
                fmt=MARKERS[mode],mfc=COLORS[mode],mec='#343A40',ecolor='#666D77',
                markersize=5.7,capsize=2,elinewidth=.9,zorder=3)
        ax.set_yticks(range(6),[LABELS[m] for m in MODES]);ax.invert_yaxis()
        ax.set_title(title,loc='left',fontweight='bold');ax.grid(axis='x',alpha=.24)
        ax.set_xlabel('Mean ± SD across source parents'+(' (%)' if factor == 100 else ''))
        ax.margins(x=.18,y=.13)
    ax = axes[1,1]
    for mode in MODES:
        row = summary[('test',mode)];cost = resources[('inference',mode,32)]
        ax.errorbar(cost['wall_ms_mean_of_medians'],row['balanced_accuracy_mean']*100,
            xerr=cost['wall_ms_SD_of_medians'],yerr=row['balanced_accuracy_SD']*100,
            fmt=MARKERS[mode],mfc=COLORS[mode],mec='#343A40',ecolor='#8A9099',
            markersize=6.4,capsize=2,elinewidth=.8,label=LABELS[mode])
    ax.set_title('(d) TEST quality versus inference cost',loc='left',fontweight='bold')
    ax.set_xlabel('Model inference, batch 32 (ms)');ax.set_ylabel('Balanced accuracy (%)')
    ax.grid(alpha=.24);ax.margins(x=.2,y=.2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=7,loc='lower center',bbox_to_anchor=(.5,-.05),
               ncol=3,frameon=False)
    fig.suptitle('All six frozen methods — full TEST',fontsize=10,fontweight='bold')
    if fixture:fig.text(.5,.5,'SYNTHETIC FIXTURE — NOT RESULTS',ha='center',rotation=25,color='crimson',alpha=.7,fontsize=16)
    for suffix in ('png','pdf'):fig.savefig(output/f'01-full-TEST-quality-and-cost.{suffix}',dpi=600,bbox_inches='tight')
    plt.close(fig)


def draw_primary_contrast(data, output, fixture=False):
    style(); fig,axes = plt.subplots(1,2,figsize=(7.6,3.45),layout='constrained')
    ax = axes[0]; line_styles = ('-','--',':')
    for seed,line_style in zip(SEEDS,line_styles):
        values = [100*data['metrics']['test'][(seed,m)]['balanced_accuracy'] for m in ('pointwise','temporal')]
        ax.plot((0,1),values,color='#767E89',linestyle=line_style,linewidth=1,label=f'Source seed {seed}')
        ax.scatter(0,values[0],s=28,color=COLORS['pointwise'],edgecolor='#343A40',zorder=4)
        ax.scatter(1,values[1],s=32,color=COLORS['temporal'],edgecolor='#343A40',zorder=4)
    ax.set_xticks((0,1),('Pointwise bridge','Temporal bridge'));ax.set_xlim(-.25,1.25)
    ax.set_ylabel('Full TEST balanced accuracy (%)');ax.grid(axis='y',alpha=.24)
    ax.set_title('(a) Paired source-parent results',loc='left',fontweight='bold')
    handles,labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,fontsize=7,loc='lower center',bbox_to_anchor=(.5,-.055),
               ncol=3,frameon=False)
    ax = axes[1]; ax.axvline(0,color='#737B86',linestyle='--',linewidth=.9)
    for index,other in enumerate(CONTRASTS):
        row = next(r for r in data['contrasts'] if r['split']=='test' and r['comparator']==other and r['metric']=='balanced_accuracy')
        point,low,high = (row[k] for k in ('temporal_minus_comparator_mean','patient_cluster_CI95_low','patient_cluster_CI95_high'))
        color = COLORS['temporal'] if other=='pointwise' else '#737B86'
        ax.plot((low,high),(index,index),color=color,linewidth=1.5)
        ax.plot((low,low),(index-.06,index+.06),color=color,linewidth=1)
        ax.plot((high,high),(index-.06,index+.06),color=color,linewidth=1)
        ax.scatter(point,index,s=32,color=color,edgecolor='#343A40',zorder=4)
    ax.set_yticks(range(4),('vs Pointwise (primary)','vs Permuted time','vs LoRA + recovery','vs Block deletion'))
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.margins(x=.18,y=.2)
    ax.set_xlabel('Temporal minus comparator\nBalanced accuracy difference (pp)')
    ax.set_title('(b) Paired differences (95% CI)',loc='left',fontweight='bold')
    fig.suptitle('Primary temporal-module comparison',fontsize=10,fontweight='bold')
    if fixture:fig.text(.5,.5,'SYNTHETIC FIXTURE — NOT RESULTS',ha='center',rotation=25,color='crimson',alpha=.7,fontsize=16)
    for suffix in ('png','pdf'):fig.savefig(output/f'02-temporal-module-paired-comparison.{suffix}',dpi=600,bbox_inches='tight')
    plt.close(fig)


def write_korean(data, output):
    summary = {(r['split'],r['mode']):r for r in data['summaries']}
    resources = {(r['phase'],r['mode'],r['batch_size']):r for r in data['resource_summaries']}
    def formatted(row,metric,factor=1):
        decimals = 2 if factor == 100 else 4
        return f'{row[metric+"_mean"]*factor:.{decimals}f} ± {row[metric+"_SD"]*factor:.{decimals}f}'
    lines = ['전체 시험 자료 결과 — 학습 후 모델 압축',
        '원래 교사 미세조정 시드 0·1·2의 세 모델을 사용했다. 대체 모듈 초기화와 복구 학습 난수는 고정했으므로, 독립적인 복구 난수를 세 번 반복한 실험은 아니다.',
        '모든 방법의 체크포인트와 분석 계획을 고정한 후 전체 검증 자료 72,180개와 시험 자료 36,945개를 평가했다. 검증 자료는 개발용이며, 기존 LoRA의 과거 시험 성능은 이미 확인한 이력이 있다.',
        '', '방법\t시험 균형 정확도(%)\tAUROC\tAP\t전체 파라미터\t학습 대상 파라미터\t추론 시간·배치32(ms)\t학습 최대 할당 메모리·배치64(MiB)']
    for mode in MODES:
        row = summary[('test',mode)]; counts = data['rows'][(0,mode)]['parameter_counts']
        inference = resources[('inference',mode,32)]; training = resources[('training',mode,64)]
        lines.append('\t'.join([KOREAN[mode],formatted(row,'balanced_accuracy',100),formatted(row,'roc_auc'),
            formatted(row,'average_precision'),f'{counts["total"]:,}',f'{counts["trainable"]:,}',
            f'{inference["wall_ms_mean_of_medians"]:.3f}',f'{training["peak_allocated_MiB_mean_of_medians"]:.1f}']))
    lines += ['', '메인 메소드에 대한 관찰']
    for other in CONTRASTS:
        row = next(r for r in data['contrasts'] if r['split']=='test' and r['comparator']==other and r['metric']=='balanced_accuracy')
        point,low,high = (row[k] for k in ('temporal_minus_comparator_mean','patient_cluster_CI95_low','patient_cluster_CI95_high'))
        lines.append(f'제안 방법 - {KOREAN[other]}: 균형 정확도 평균 차이 {point:+.3f}%p, 환자 단위 재표집 95% 구간 [{low:+.3f}, {high:+.3f}]%p.')
    primary = next(r for r in data['contrasts'] if r['split']=='test' and r['comparator']=='pointwise' and r['metric']=='balanced_accuracy')
    p,low = primary['temporal_minus_comparator_mean'],primary['patient_cluster_CI95_low']
    if p > 0 and low > 0:
        interpretation = '시간 처리가 없는 대체 모듈보다 시험 균형 정확도가 높았고, 조건부 환자 재표집 구간도 양수였다. 이 결과는 해당 학습·압축 조건에서 전극별 시간축 처리의 이점을 뒷받침한다.'
    elif p > 0:
        interpretation = '시간 처리가 없는 대체 모듈보다 평균 시험 균형 정확도는 높았지만, 환자 재표집 구간이 0을 포함하므로 일관된 우월성으로 단정하기 어렵다.'
    else:
        interpretation = '시간 처리가 없는 대체 모듈에 대한 평균 시험 균형 정확도 우위는 확인되지 않았다. 계산 비용 절감과 시간축 처리 자체의 추가 이점은 분리하여 해석해야 한다.'
    lines += [interpretation, '', '복사할 수 있는 결과 문단']
    temporal,pointwise = summary[('test','temporal')],summary[('test','pointwise')]
    lines += [f'동일한 블록 선택 및 복구 학습 조건에서 제안 시간축 대체 모듈과 시간 처리가 없는 대체 모듈의 시험 균형 정확도는 각각 {formatted(temporal,"balanced_accuracy",100)}%와 {formatted(pointwise,"balanced_accuracy",100)}%였다. 두 방법의 평균 차이는 {p:+.3f}%p로 나타났다. {interpretation}',
        '', '측정과 해석의 범위',
        '품질 표의 ±는 원래 교사 미세조정 시드가 다른 세 모델 간 표준편차다. 자원 표의 평균과 표준편차는 세 원본 모델별 반복 측정 중앙값을 집계한 기술 통계다. 반복 시간 측정이나 부트스트랩 반복을 독립 학습 횟수로 세지 않는다.',
        '환자 단위 재표집 구간은 고정된 세 모델에 조건부인 환자 표본 변동성을 나타낸다. 여러 보조 비교에 대한 다중 비교 보정이나 독립 복구 난수의 불확실성까지 포함한 확증적 유의성 주장은 하지 않는다.',
        '시간 처리가 없는 모듈은 제안 모듈보다 학습 파라미터가 전체 96개 적다. 고정 순열 대조군은 학습 파라미터 수가 같지만 순열 인덱싱의 실제 실행 비용이 추가되며 측정에 포함된다.',
        '기존 교사의 최초 50에포크 미세조정 비용은 이미 발생했다. 본 실험은 학습 후 압축과 추가 복구 학습 비교이며 최초 미세조정 비용이 줄었다는 뜻이 아니다.',
        '모든 복구 학습 조건은 선택된 체크포인트 시점과 관계없이 800회 성공 업데이트를 끝까지 수행했다. 선택 시점이 200회나 400회라고 총 학습 비용을 줄여 계산하지 않는다. 재사용된 최초 시간축 실험의 비용도 이미 발생한 비용으로 별도 기록했다.',
        '교체 블록 두 개는 원본 교사 모델별 TRAIN 입출력 특징으로 선택하였으므로 원본 시드마다 위치가 다를 수 있다. 구체적 위치는 모델별 결과 CSV에 기록하였다.',
        '환자 단위 재표집을 사용했지만 주 평가 지표는 전체 뇌파 구간의 균형 정확도이며, 환자별 정확도를 먼저 계산해 평균한 지표가 아니다.',
        '추론 자원 비교는 같은 사전 적재 입력과 같은 SDPA·FP16 조건의 모델 계산을 측정했다. 학습 자원 비교는 모든 방법에 같은 분류 손실을 적용한 별도 측정이며, 교사 기반 실제 복구 학습의 총비용과 구분한다.',
        '', '그림 1 캡션',
        '전체 시험 자료에서 여섯 가지 고정 방법의 분류 성능 및 추론 시간 비교. 품질 오차 막대는 원래 교사 미세조정 시드가 다른 세 모델 간 표준편차이며, 추론 시간은 각 모델별 반복 측정 중앙값을 집계하였다.',
        '', '그림 2 캡션',
        '시간 처리가 없는 대체 모듈과 제안 모듈의 원본 교사 모델별 대응 결과 및 환자 단위 재표집에 따른 균형 정확도 차이의 95% 구간. 첫 번째 비교가 사전에 정한 주 비교이며 나머지는 보조 비교다.']
    (output/'paper-results-Korean.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-root',type=Path,required=True)
    parser.add_argument('--evaluation-root',type=Path,required=True)
    parser.add_argument('--outputdir',type=Path,required=True)
    args = parser.parse_args()
    require(not args.outputdir.exists(),'Fresh report output directory required')
    data = audit(args.training_root,args.evaluation_root)
    args.outputdir.mkdir(parents=True)
    csv_write(args.outputdir/'full-split-per-source.csv',data['per_source'])
    csv_write(args.outputdir/'full-split-summary.csv',data['summaries'])
    csv_write(args.outputdir/'temporal-method-contrasts.csv',data['contrasts'])
    csv_write(args.outputdir/'resource-per-source.csv',data['resources'])
    csv_write(args.outputdir/'resource-summary.csv',data['resource_summaries'])
    csv_write(args.outputdir/'paid-recovery-training-cost.csv',data['cost_rows'])
    if data['local_fit_rows']:
        csv_write(args.outputdir/'TRAIN-calibration-local-fit.csv',data['local_fit_rows'])
    draw_quality_pareto(data,args.outputdir)
    draw_primary_contrast(data,args.outputdir)
    write_korean(data,args.outputdir)
    data['evidence']['report_source_SHA256'] = sha(__file__)
    (args.outputdir/'paper-report-audit.json').write_text(json.dumps(data['evidence'],ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'complete':True,'execution_fixture':False,'checks_passed':data['evidence']['checks_passed'],
                      'all_methods':list(MODES),'output':str(args.outputdir.resolve()),'GPU_used':False},ensure_ascii=False))


if __name__ == '__main__':
    main()
