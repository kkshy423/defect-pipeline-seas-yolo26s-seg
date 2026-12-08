"""Frozen checkpoint reuse and deterministic, bounded structural candidate selection."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil

METHOD = "seas_utility_recovery_v1_coarse_occupancy_capped120"
MAX_ROUNDS = 3


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition: raise ValueError(message)


def checkpoint_manifest(directory):
    directory = Path(directory).resolve(strict=True)
    files = {}
    for path in sorted(directory.rglob('*')):
        if path.is_file():
            require(not path.is_symlink() and directory in path.resolve().parents, 'Checkpoint escapes frozen source')
            files[path.relative_to(directory).as_posix()] = {'size': path.stat().st_size, 'sha256': sha(path)}
    require(files, 'Empty reusable checkpoint')
    return {'path': str(directory), 'files': files}


def recovery_plan(old, output, request, support):
    old, output = Path(old).resolve(strict=True), Path(output).resolve(strict=True)
    require(old != output and old not in output.parents and output not in old.parents, 'Recovery output overlaps old event')
    prior = read(old/'manifest.json'); old_request = read(old/'request.json'); frozen = read(old/'support_manifest.json')
    require(old_request == request, 'Recovery requires the exact same request object, including support roles and event boundary')
    require(prior.get('request_sha256') == sha(old/'request.json'), 'Old request hash changed')
    require(prior.get('support_manifest_sha256') == sha(old/'support_manifest.json'), 'Old support manifest hash changed')
    require(prior.get('status') == 'failed' and prior.get('phase') in {'inference','quality_audit','candidate_selection'},
            'Only completed-training structural generation failures are recoverable here')
    for stage in ('generation','mask','inference'):
        matches = [row for row in prior.get('stages',[]) if row['phase'] == stage]
        require(len(matches) == 1 and matches[0]['returncode'] == 0, 'Missing successful old '+stage+' stage')
        require(sha(matches[0]['log']) == matches[0]['log_sha256'], 'Old successful-stage log changed')
    require(support['generation_config'] == frozen['generation_config'] and support['roi'] == frozen['roi'], 'Recovery config/ROI changed')
    for group in ('records','excluded'):
        new_rows = {r['source']['sample_id']:r for r in support.get(group,[])}
        old_rows = {r['source']['sample_id']:r for r in frozen.get(group,[])}
        require(new_rows.keys() == old_rows.keys(), 'Recovery support membership changed')
        for sample, row in old_rows.items():
            require(row['source'] == new_rows[sample]['source'], 'Recovery support provenance changed')
            for key in ('image','mask'):
                if key in row:
                    require(row[key+'_sha256'] == new_rows[sample][key+'_sha256'] == sha(old/row[key]), 'Recovery prepared support changed')
    audit = read(old/'mask_preflight.json')
    missing = []
    for row in audit['masks']:
        bad = [v for v in row['variants'] if v['counts']['64']['equal_one'] == 0]
        if bad: missing.append({'image':row['image'],'variants_without_focal_foreground':len(bad),'variants':len(row['variants'])})
    require(audit.get('passed') is True, 'Old support preflight did not pass')
    generation = checkpoint_manifest(old/'generation-checkpoint')
    mask = checkpoint_manifest(old/'mask-checkpoint')
    require('rmp' in mask['files'], 'Old RMP checkpoint missing')
    return {'method_version':METHOD, 'source_event':str(old), 'source_manifest_sha256':sha(old/'manifest.json'),
            'source_request_sha256':sha(old/'request.json'), 'source_support_manifest_sha256':sha(old/'support_manifest.json'),
            'source_preflight_sha256':sha(old/'mask_preflight.json'), 'generation_checkpoint':generation, 'mask_checkpoint':mask,
            'generator_reused':True, 'mask_retrain':bool(missing), 'mask_retrain_steps':800 if missing else 0,
            'coarse_target_evidence':missing, 'decision_rule':'retrain mask only if frozen old64 target.long positives absent in at least one variant',
            'old_cost':prior.get('cost'), 'old_elapsed_seconds':prior.get('elapsed_seconds'), 'old_stage_costs':prior.get('stages',[])}


def copy_old_candidates(old, destination, expected):
    old, destination = Path(old).resolve(strict=True), Path(destination)
    require(not destination.exists(), 'Candidate copy target already exists')
    proof=[]
    for kind in ('image','mask'):
        source = old/'generated'/kind
        paths = sorted(source.glob('*.png'))
        require([p.name for p in paths] == [f'{i:03}.png' for i in range(expected)], 'Old raw candidates have unexpected names/count')
        target = destination/kind; target.mkdir(parents=True)
        for path in paths:
            require(not path.is_symlink(), 'Raw candidate symlink is unsupported')
            value=sha(path); copied=target/path.name; shutil.copyfile(path,copied)
            require(sha(copied)==value, 'Old raw candidate changed during copy')
            proof.append({'source':str(path),'path':str(copied),'sha256':value})
    return proof


def append_candidates(ledger, items, candidate_offset, pixel_hashes, required):
    """Choose the earliest structurally valid, nonduplicate pairs; never inspect evaluation."""
    for index, item in enumerate(items):
        candidate = candidate_offset+index
        row=dict(item, candidate_index=candidate, candidate_id=f'{candidate:03}', selected_for_training=False)
        image_pixel= row.pop('_decoded_image_sha256')
        if image_pixel in pixel_hashes:
            row['selection_status']='rejected_structure'
            row['selection_reasons']=list(row['selection_reasons'])+['exact_duplicate_generated_image_across_candidates']
        else: pixel_hashes.add(image_pixel)
        row['decoded_image_sha256']=image_pixel
        selected_so_far=sum(r['selected_for_training'] for r in ledger)
        if row['selection_status']=='structurally_valid_unreviewed':
            row['selected_for_training']=selected_so_far<required
            row['candidate_disposition']='selected_first_valid' if row['selected_for_training'] else 'valid_beyond_required_budget'
        else: row['candidate_disposition']='rejected_structure'
        row['sample_id']=row['source_event_id']+':'+row['candidate_id']
        ledger.append(row)
    return [r for r in ledger if r['selected_for_training']]
