#!/usr/bin/env python3
'''
Author: Yuankai He
Correspondence: yh464@cam.ac.uk
Version 1: 2026-11-04

Pipelines to identify gene programmes from scATAC-seq data
'''

import os
import pandas as pd
from _utils.logger import logger
log = logger()
from _utils.path import project, toolbox
proj = project()
tool = toolbox()

from _utils.slurm import array_submitter, add_slurm_args_dec
from atac_programmes import add_cmd_args, check_cistopic_complete, check_scopen_complete
add_cmd_args = add_slurm_args_dec(add_cmd_args)
from _utils.adatatools import select_metadata_cols, check_atac

def check_metadata_index(metadata, id_mismatch):
    if not id_mismatch: return metadata
    # if there is a mismatch, an example barcode is passed to the id_mismatch variable
    # try a few common tweaks to the cell ID column to match the fragments file 
    # first find the row (cell) that corresponds to the example barcode

    print(id_mismatch)
    metadata = metadata.reset_index(names = 'orig_id').copy(); metadata.index = metadata['orig_id']
    example_row = metadata.loc[metadata.index.str.contains(id_mismatch), :]
    print(example_row.T)
    if example_row.shape[0] != 1: return None
    example_row = example_row.iloc[0, :].T.astype(str).to_frame().T

    # find a column that exactly matches the example barcode
    exact_match = [col for col in metadata.columns if example_row.loc[example_row.index[0], col] == id_mismatch]
    print(exact_match)
    if len(exact_match) > 0:
        metadata = metadata.set_index(exact_match[0])
        metadata.index.name = 'cell_id'
        return metadata

    # try to find a column that looks like (subject_id)(separator)(barcode) or (barcode)(separator)(subject_id), or with more components linked by separators
    nonexact_match = [col for col in metadata.columns if example_row.loc[example_row.index[0], col].find(id_mismatch) > -1]
    print(nonexact_match)
    for col in nonexact_match:
        # find the character before and after the example barcode in the metadata column
        example_id = example_row.loc[example_row.index[0], col]
        idx = example_id.find(id_mismatch)
        if idx == -1: raise RuntimeError('Unexpected error in check_metadata_index, check code')
        prefix = example_id[:idx]
        suffix = example_id[idx+len(id_mismatch):]
        
        separator_before = prefix[-1] if prefix != '' else ''
        separator_after = suffix[0] if suffix != '' else ''
        if separator_before == separator_after: test_id_df = metadata[:, col].str.split(separator_before, expand = True)
        else: test_id_df = metadata[col].str.split(f'[{separator_before}{separator_after}]', expand = True)

        for i in range(test_id_df.shape[1]):
            test_id = test_id_df.iloc[:, i].astype(str)
            if id_mismatch in test_id.values:
                metadata = metadata.set_index(test_id) 
                metadata.index.name = 'cell_id'
                return metadata
    else: return None

def main(args):
    cistopic_prep_submitter = array_submitter(name = 'cistopic_prep_batch_' + '_'.join(args.datasets),
        partition = 'icelake-himem', n_cpu = 32, timeout = 720, env = tool['scenicplus'])
    cistopic_submitter = array_submitter(name = 'cistopic_batch_' + '_'.join(args.datasets)+'_'+str(max(args.cistopic_components)),
        partition = 'icelake-himem', n_cpu = 32, timeout = 720, env = tool['scenicplus'], dependency = cistopic_prep_submitter)
    scopen_prep_submitter = array_submitter(name = 'scopen_prep_batch_' + '_'.join(args.datasets),
        partition = 'icelake-himem', n_cpu = 32, timeout = 720, env = tool['scopen'])
    scopen_submitter = array_submitter(name = 'scopen_batch_' + '_'.join(args.datasets)+'_'+str(max(args.scopen_components)),
        partition = 'icelake-himem', n_cpu = 32, timeout = 720, env = tool['scopen'], dependency = scopen_prep_submitter)
    cicero_submitter = array_submitter(name = 'cicero_batch_' + '_'.join(args.datasets),
        partition = 'icelake-himem', n_cpu = 32, timeout = 720, env = 'sctoolsr')
    scprinter_prep_submitter = array_submitter(name = 'scprinter_prep_batch_' + '_'.join(args.datasets),
        partition = 'icelake-himem', n_cpu = 32, timeout = 720, env = tool['scprinter'])
    scprinter_submitter = array_submitter(name = 'scprinter_batch_' + '_'.join(args.datasets), modules = ['cuda/12.1'],
        partition = 'ampere', n_gpu = 1, timeout = 720, env = tool['scprinter'], dependency = scprinter_prep_submitter)
    
    h5ad = proj.find_h5ad(args.datasets, normalised = False)
    frag = proj.find_atac_fragments(args.datasets)

    cistopic_outdir = 'programmes/cistopic/$dataset/$prefix'
    proj.register('atac_programmes_cistopic',f'{cistopic_outdir}/$prefix.cistopic.k_$k.topic_loadings.txt.gz')
    proj.register('atac_programmes_cistarget',f'{cistopic_outdir}/$prefix.cistopic.k_$k.cistarget_ctx.h5')
    proj.register('atac_programmes_dem', f'{cistopic_outdir}/$prefix.cistopic.k_$k.cistarget_dem.h5')
    scopen_outdir = 'programmes/scopen/$dataset/$prefix'
    proj.register('atac_programmes_scopen',f'{scopen_outdir}/$prefix.scopen.k_$k.weights.txt')
    cicero_outdir = 'programmes/cicero/$dataset/$prefix'
    proj.register('atac_programmes_cicero',f'{cicero_outdir}/$prefix.cicero.ccans.txt')
    scprinter_outdir = 'programmes/scprinter/$dataset/$prefix'
    proj.register('atac_programmes_scprinter',f'{scprinter_outdir}/$prefix.scprinter.tfbs.h5ad')

    tmpdir = f'{proj.project_root}/temp'
    os.makedirs(tmpdir, exist_ok = True)

    for dataset, prefix in h5ad:
        if not check_atac(dataset, prefix): continue
        
        # if cell type is set as default
        if args.cell_type == ['cell_type']: selected_cell_types = select_metadata_cols(dataset, prefix, args.cell_type)
        else: selected_cell_types = args.cell_type
        if args.time_key == ['pseudotime', 'age', 'time']: selected_time_keys = select_metadata_cols(dataset, prefix, args.time_key, input_string = 'time-related variable')
        else: selected_time_keys = args.time_key

        flags = []
        for key in ['cistopic_components', 'cistopic_alpha', 'cistopic_eta', # 'mallet', 'scenic_db',
                    'scopen_components', 'downsample', 'niter', 'top']:
            flags.append(f'--{key}')
            if type(getattr(args, key)) in [list, range, tuple]: flags.extend([str(x) for x in getattr(args, key)])
            else: flags.append(str(getattr(args, key)))
        flags.extend(['--cell_type'] + selected_cell_types + ['--time_key'] + selected_time_keys + ['--embedding'] + args.embedding)
        if getattr(args, 'force'): flags.append('--force')
        if getattr(args, 'magma'): flags.extend(['--magma', '--magma_out', args.magma_out])

        cmd = f'python atac_programmes.py {dataset} {prefix} '+ ' '.join(flags)

        if args.cistopic: 
            cmds = []
            for i in (incomplete := check_cistopic_complete(dataset, prefix, niter = args.niter,
                n_components = range(args.cistopic_components[0], args.cistopic_components[1]+1, args.cistopic_components[2])
                ) if len(args.cistopic_components) == 3 else [0]):
                cmds.append(cmd + f' --cistopic --worker {i}')
            if len(incomplete) == 0:
                cmds.append(cmd + f' --cistopic --worker 0')

            cistopic_dir = os.path.dirname(
                proj.to_pathname('atac_programmes_cistopic', dataset = dataset, prefix = prefix, k = args.cistopic_components[0]))
            if not os.path.isfile(f'{cistopic_dir}/temp/corpus.mallet'):
                log.log(f'Pre-processed corpus file not found for {dataset} {prefix}, submitting pre-processing job')
                cistopic_prep_submitter.add(cmds.pop(0))
                for c in cmds: cistopic_submitter.add(c)
            else:
                for c in cmds: cistopic_submitter.add(c)

        if args.scopen:
            cmds = []
            for i in (incomplete := check_scopen_complete(dataset, prefix, 
                n_components = range(args.scopen_components[0], args.scopen_components[1]+1, args.scopen_components[2])
                ) if len(args.scopen_components) == 3 else [0]):
                cmds.append(cmd + f' --scopen --worker {i}')
            if len(incomplete) == 0:
                cmds.append(cmd + f' --scopen --worker 0')

            scopen_dir = os.path.dirname(
                proj.to_pathname('atac_programmes_scopen', dataset = dataset, prefix = prefix, k = args.scopen_components[0]))
            if not os.path.isfile(f'{scopen_dir}/temp/{prefix}.tfidf.h5ad'):
                log.log(f'Pre-processed TF-IDF file not found for {dataset} {prefix}, submitting pre-processing job')
                scopen_prep_submitter.add(cmds.pop(0))
                for c in cmds: scopen_submitter.add(c)
            else:
                for c in cmds: scopen_submitter.add(c)

        if args.cicero:
            all_cicero_cmds = []
            if args.downsample != 0:
                input_file = f'{tmpdir}/{dataset}_{prefix}_downsampled.h5ad'
                prep = ['python', 'atac_programmes.py', dataset, prefix, '--downsample_only', input_file, '--downsample', str(args.downsample), 
                        '--cell_type'] + selected_cell_types
                all_cicero_cmds.append(' '.join(prep))
            else: input_file = proj.to_pathname('raw', dataset = dataset, prefix = prefix)
            cmd = ['Rscript', 'atac_programmes.r', '--in', input_file, 
                '--out', os.path.dirname(proj.to_pathname('atac_programmes_cicero', dataset = dataset, prefix = prefix)) + f'/{prefix}', '--cicero',
                '--downsample', str(args.downsample), '--cell_type'] + selected_cell_types
            all_cicero_cmds.append(' '.join(cmd))
            if getattr(args, 'force'): all_cicero_cmds = [x + ' --force' for x in all_cicero_cmds]
            cicero_submitter.add(*all_cicero_cmds)

    for dataset, prefix, metadata_h5ad, id_mismatch in frag:
        # convert metadata into a txt file with the same prefix as the fragments file
        if not os.path.isfile(f'{proj.project_root}/raw/{dataset}/{prefix}.metadata.txt'):
            if metadata_h5ad is None:
                log.warn(f'Metadata file not found for {dataset}/{prefix}, skipping', calling_file = 'atac_programmes_batch')
                continue
            import scanpy as sc
            metadata_adata = sc.read_h5ad(metadata_h5ad, 'r')
            metadata = pd.concat([metadata_adata.obs] + 
                [
                    pd.DataFrame(metadata_adata.obsm[key], 
                                index = metadata_adata.obs_names, 
                                columns = [key + '_' + str(i) for i in range(metadata_adata.obsm[key].shape[1])])
                    for key in metadata_adata.obsm.keys()
                ], axis = 1)
            metadata.columns = metadata.columns.str.lower()
            metadata = check_metadata_index(metadata, id_mismatch)
            if metadata is None:
                log.warn(f'ID mismatch cannot be resolved for {dataset}/{prefix} metadata, skipping', calling_file = 'atac_programmes_batch')
                continue
            metadata.to_csv(f'{proj.project_root}/raw/{dataset}/{prefix}.metadata.txt', sep = '\t')
        else: metadata = pd.read_csv(f'{proj.project_root}/raw/{dataset}/{prefix}.metadata.txt', sep = '\t', index_col = 0)

        if args.cell_type == ['cell_type']: selected_cell_types = select_metadata_cols(default = args.cell_type, df = metadata)
        else: selected_cell_types = args.cell_type

        if not any([metadata.columns.str.contains(embedding).any() for embedding in ['X_umap', 'X_tsne'] + args.embedding]):
            for col in metadata.columns: log.log(f'    {col}')
            embedding = [input('Please manually enter the name of the embedding from the above: ')]
        else: embedding = args.embedding + ['X_umap', 'X_tsne']   

        if args.scprinter:
            cmd = ['python', 'atac_programmes.py', dataset, prefix, '--scprinter', '--cell_type'] + selected_cell_types + ['--embedding'] + embedding
            cmd = ' '.join(cmd)
            scprinter_outdir = os.path.dirname(proj.to_pathname('atac_programmes_scprinter', dataset = dataset, prefix = prefix))
            out_prefix = prefix.replace('_fragments', '')
            if not os.path.isfile(f'{scprinter_outdir}/{out_prefix}.scprinter.h5ad') or \
                not os.path.isfile(f'{scprinter_outdir}/{out_prefix}.scprinter.seq2print_peaks.bed') or \
                not os.path.isfile(f'{scprinter_outdir}/{out_prefix}.scprinter.chromvar_peaks.bed') or \
                not os.path.isfile(f'{scprinter_outdir}/{out_prefix}.scprinter.chromvar_matrix.h5ad') or \
                not os.path.isfile(f'{scprinter_outdir}/{out_prefix}.config.fold4.json') or \
                not os.path.isfile(f'{scprinter_outdir}/{out_prefix}.lora_config.fold4.json') or \
                args.force:
                scprinter_prep_submitter.add(cmd + ' --worker -1')
            for worker_id in range(args.niter + 1): scprinter_submitter.add(cmd + f' --worker {worker_id}')

    cistopic_submitter.submit()
    scopen_submitter.submit()
    cicero_submitter.submit()
    scprinter_submitter.submit()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description = 'Batch run ATAC-seq programme identification across multiple datasets')
    parser.add_argument('datasets', nargs = '+', help = 'List of dataset names / prefixes to process')
    parser = add_cmd_args(parser)
    args = parser.parse_args()
    if not args.cistopic and not args.scopen and not args.cicero and not args.scprinter:
        log.warn('No method selected, defaults to cistopic')
        args.cistopic = True
    if args.scprinter: args.niter = 5 # default to 5-fold validation for seq2PRINT

    from _utils import cmdhistory
    log.splash(args)
    cmdhistory.log()
    try: main(args)
    except: cmdhistory.errlog()