#!/usr/bin/env python3
'''
Author: Yuankai He
Correspondence: yh464@cam.ac.uk
Version 1: 2026-11-04

Python pipelines to identify gene programmes from scATAC-seq data
'''

# scanpy takes long to import so needs to be imported in each sub-function
import os, time, pickle, glob, re, gc, subprocess
from multiprocessing import Pool
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
# import matplotlib as mpl
# import seaborn as sns
# from _plots.corr_heatmap import corr_heatmap, corr_heatmap_wide_format
# from _plots.colourcode_scatterplot import scatterplot_noaxis, scatterplot_adata
# from _plots.regplot import temporal_regplot
# sns.set_theme(style = 'ticks', font_scale = 1.2, palette = 'colorblind')
# mpl.rcParams['font.family'] = 'Arial'

from _utils.adatatools import downsample_adata, downsample_h5ad
from _utils.slurm import get_slurm_config
n_cpu, mem = get_slurm_config() # memory in MB
from _utils.logger import logger
log = logger()
from _utils.path import project, toolbox
proj = project()
tool = toolbox()

# region: greatpy enrichment of sets of peaks
def _load_go_df():
    # target format: id, name, symbol (one symbol per row, multiple genes in the same GO term will be split into multiple rows)
    # source file name is just the database name e.g. GOBP_2026
    # source file format: name (contains spaces), gene, gene, etc. separated by tabs
    go_files = os.listdir(tool['go'])
    out_df = []
    for file in go_files:
        dataset = file.split('.')[0]
        f = open(os.path.join(tool['go'], file)).read().splitlines()
        for line in f:
            line = line.split('\t')
            name = line[0]
            if name.find('(GO:') > -1:
                _id = f'{dataset}:' + re.search(r'\((GO:\d+)\)', name).group(1)
                # drop the id from the name
                name = re.sub(r'\s*\(GO:\d+\)', '', name)
            else: _id = f'{dataset}:{name}'
            genes = line[1:]
            out_df.append(pd.DataFrame({'database': dataset, 'id': _id, 'name': name, 'symbol': genes}))
    
    go_df = pd.concat(out_df, ignore_index = True)
    go_df = go_df.drop_duplicates().dropna()
    go_df = go_df.loc[go_df.symbol.str.strip() != '', :].copy() # drop rows with empty gene symbols
    return go_df

def _greatpy_enrichment_single_set(args):
    from scipy.stats import binom, hypergeom
    try: import pyranges as pr
    except: import pyranges1 as pr

    blank = pd.DataFrame(
            index = [],
            columns = ['database', 'set_name', 'n_peaks', 'id', 'go_term', 'binom_p_value', 'binom_fold_enrichment',
                'hypergeom_p_value', 'hypergeom_fold_enrichment', 'intersection_size', 'recall'],
            dtype = object
        )

    name, peak_df, regdom_df, size_df, go_df = args
    go_df = go_df.drop_duplicates().dropna()
    go_df = go_df.loc[go_df.symbol.str.strip() != '', :].copy() # drop rows with empty gene symbols

    # local implementation of GREATpy since the original package takes FOREVER
    # below implementation should be more than 1000 times faster

    # input conversion
    # peak_df must either be a pandas DataFrame or PyRanges object, with chromosome, start and end columns
    if isinstance(peak_df, pr.PyRanges): peak_df = peak_df.as_df().copy()
    else: peak_df = peak_df.copy()
    if peak_df.shape[0] == 0: return blank
    peak_df.columns = ['Chromosome', 'Start', 'End']
    peak_df['peak_id'] = peak_df['Chromosome'].astype(str) + ':' + peak_df['Start'].astype(str) + '-' + peak_df['End'].astype(str)
    peak_pr = pr.PyRanges(peak_df)

    # regdom_df must be a pandas DataFrame containing chromosome, start, end, gene name, TSS and starnd columns
    regdom_df_orig = regdom_df; regdom_df = regdom_df.copy()
    regdom_df.columns = ['Chromosome', 'Start', 'End', 'gene', 'tss', 'strand']
    regdom_pr = pr.PyRanges(regdom_df)

    # find names of genes associated with at least one genomic region
    overlap = peak_pr.join(regdom_pr); overlap_df = overlap.as_df()
    if len(overlap) == 0: 
        log.warn(f'Input test set {name} does not overlap with any regulatory domains of the genome')
        return blank
    overlap_genes = overlap_df['gene'].drop_duplicates().dropna().tolist() # same as 'asso' variable in greatpy

    # reduce the regulatory domain universe
    ann_red = go_df.loc[go_df['symbol'].isin(overlap_genes), :].copy()
    ann = go_df.loc[go_df['id'].isin(ann_red['id']), :].copy() # find all GO terms that have at least one gene in the overlap_genes list
    keep_genes = set(ann['symbol'])
    regdom_df = regdom_df[regdom_df['gene'].isin(keep_genes)]
    regdom_pr = pr.PyRanges(regdom_df)
    regdom_df['length'] = regdom_df['End'] - regdom_df['Start']

    # stats
    # number of overlapping peaks for each gene
    gene_to_peaks = overlap_df.groupby('gene')['peak_id'].apply(set).to_dict()
    # NB the original GREATpy implementation has a bug, it determines the overlap in the stage above (finding overlap_genes)
    # requiring any interval overlap, but in the number_of_hits functions it requires the peaks to be completely within the regulatory domain
    # this behaviour is not consistent with the original GREAT implementation or the rGREAT package
    # using the same definition of peak - regulatory domain overlap throughout this script
    go_to_genes = ann.groupby('id')['symbol'].apply(set).to_dict()
    go_to_terms = ann.groupby('id')['name'].first().to_dict()
    go_to_db = ann.groupby('id')['database'].first().to_dict()
    go_to_peaks = {go_id: set().union(*[gene_to_peaks.get(gene, set()) for gene in genes]) for go_id, genes in go_to_genes.items()}

    # quantities for global use
    n_genome = len(regdom_df_orig) # total number of genes for hypergeometric test, should be equal to len(keep_genes)
    n_binom = len(peak_pr) # total number of peaks in the test set for binomial test
    total_nu = size_df.iloc[:,1].sum() # total number of bases in the genome for binomial test

    out = []
    for go_id in ann['id'].unique():
        go_term = go_to_terms[go_id]
        K_hypergeom = len(go_to_genes[go_id]) # number of genes associated with the GO term
        current_regdom_df = regdom_df[regdom_df['gene'].isin(go_to_genes[go_id])]
        k_hypergeom = len(set(current_regdom_df['gene']).intersection(overlap_genes)) # number of genes in the test set associated with the GO term

        k_binom = len(go_to_peaks[go_id]) # number of peaks in the test set associated with the GO term
        nb_binom = current_regdom_df['length'].sum() # total number of bases in the regulatory domains associated with the GO term

        out.append(pd.DataFrame(dict(
            database = [go_to_db[go_id]], set_name = [name], n_peaks = n_binom, id = go_id, go_term = go_term,
            binom_p_value = binom.sf(k_binom - 1, n_binom, nb_binom / total_nu), # survival function = 1 - cdf
            binom_fold_enrichment = (k_binom * total_nu) / nb_binom if nb_binom > 0 else 2**63-1,
            hypergeom_p_value = hypergeom.sf(k_hypergeom - 1, n_genome, K_hypergeom, len(overlap_genes)), # survival function = 1 - cdf
            hypergeom_fold_enrichment = (k_hypergeom * n_genome) / (K_hypergeom * len(overlap_genes)) if K_hypergeom > 0 else 2**63-1,
            intersection_size = k_binom, recall = k_binom / K_hypergeom if K_hypergeom > 0 else np.nan
        )))

    out = pd.concat(out, ignore_index = True)
    out = out.loc[(out.binom_p_value < 0.05) | (out.hypergeom_p_value < 0.05)].sort_values(['binom_p_value', 'hypergeom_p_value']).reset_index(drop = True)
    # out = great.tl.enrichment(peak_df, regdom_file = regdom_df, chr_size_file = size_df, annotation_file = go_df)
    return out

def greatpy_enrichment_batch(peak_dict, species = 'hg38', go_df = None):
    import greatpy as great

    if species in ['hg19', 'hg38']: species = 'human/' + species
    regdom_file = os.path.join(tool['greatpy'], 'data', species, 'regulatory_domain.bed')
    chr_size_file = os.path.join(tool['greatpy'], 'data', species, 'chr_size.bed')
    if go_df is None: go_df = _load_go_df()
    # go_df.insert(2, 'dummy', pd.NA) # add a dummy column to match the expected format of greatpy
    _, regdom_df, size_df, _ = great.tl.loader(None, regdom_file, chr_size_file, None)

    args_list = [(name, peak_set, regdom_df, size_df, go_df) for name, peak_set in peak_dict.items()]

    with Pool(processes = min(len(peak_dict), n_cpu)) as pool:
        results = list(log.tqdm(pool.imap(_greatpy_enrichment_single_set, args_list), 
            total = len(peak_dict), desc = 'Running GREAT enrichment', calling_file = 'greatpy_enrichment'))

    results = pd.concat(results, ignore_index = True)
    return results
# endregion

# region: cisTopic pipeline
def check_cistopic_complete(dataset, prefix, n_components = range(25, 501, 25), niter = 100):
    outdir = os.path.dirname(proj.to_pathname('atac_programmes_cistopic', dataset, prefix))
    os.makedirs(f'{outdir}/temp', exist_ok = True)
    incomplete_idx = []
    for i, n_topics in enumerate(n_components):
        if not os.path.isfile(f'{outdir}/temp/{prefix}.cistopic.k_{n_topics}.{niter}iter.model.pkl'):
            incomplete_idx.append(i)
    return incomplete_idx

def _cistopic_select_k(k_selection_metrics):
    k_selection_metrics = k_selection_metrics.copy()
    k_selection_metrics[['arun_2010', 'cao_juan_2009']] *= -1
    k_selection_metrics_scaled = k_selection_metrics.copy()
    for col in ['arun_2010', 'cao_juan_2009', 'mimno_2011', 'loglikelihood']:
        k_selection_metrics_scaled[col] = (k_selection_metrics[col] - k_selection_metrics[col].min()) / (k_selection_metrics[col].max() - k_selection_metrics[col].min())
    # compare using just mimno and loglikelihood
    k_selection_metrics_scaled['score'] = k_selection_metrics_scaled[['mimno_2011', 'loglikelihood']].mean(axis = 1)
    k_optim = k_selection_metrics_scaled.loc[k_selection_metrics_scaled['score'].idxmax(), 'k']
    return k_optim

def _plot_cistopic_k_selection_metrics(prefix, outdir, k_selection_metrics, n_components = None):
    # region: plot scaled metrics, similar to gene_programmes.py lines 423-447
    k_selection_metrics = k_selection_metrics.copy()
    k_selection_metrics[['arun_2010', 'cao_juan_2009']] *= -1 # needed for plotting as these metrics are inverted
    if n_components is not None:
        k_selection_metrics = k_selection_metrics.loc[k_selection_metrics.k.isin(n_components)] # only plot the requested n_components
    fig, ax0 = plt.subplots(figsize = (5,2))
    ax1 = ax0.twinx(); ax2 = ax0.twinx(); ax3 = ax0.twinx()
    for plot_ax, stat, label, colour, style in zip(
        [ax0, ax1, ax2, ax3],
        ['arun_2010', 'cao_juan_2009', 'mimno_2011', 'loglikelihood'],
        ['Arun (2010)', 'Cao (2009)', 'Mimno (2011)', 'Log-likelihood'],
        ['#1f78b4','#33a02c', '#6a3d9a','#000000'],
        ['--', '-', '-.', ':']
    ):
        plot_ax.plot(k_selection_metrics.k, k_selection_metrics[stat], label = label, c = colour, linestyle = style, marker = 'none', linewidth = 2)
        plot_ax.spines[['top', 'right', 'bottom']].set_visible(False)
        plot_ax.set_xticks(np.arange(k_selection_metrics.k.min(), k_selection_metrics.k.max() + 1, 
            max(int((k_selection_metrics.k.max() - k_selection_metrics.k.min()) / 8), 5))) # max 9 ticks, min gap between ticks = 5
        plot_ax.tick_params(axis = 'x', bottom = True, labelbottom = True)
        plot_ax.yaxis.set_label_position('left')
        plot_ax.yaxis.tick_left()
        plot_ax.spines['left'].set_color(colour)
        plot_ax.tick_params(axis = 'y', colors = colour)
        plot_ax.set_ylabel('')
    ax0.grid(True, 'both','x')
    ax1.spines['left'].set_position(('outward', 40))
    ax2.spines['left'].set_position(('outward', 80))
    ax3.spines['left'].set_position(('outward', 120))
    ax0.set_xlabel('Number of components (k)', fontsize = 14)
    lines = ax0.get_lines() + ax1.get_lines() + ax2.get_lines() + ax3.get_lines()
    ax1.legend(lines[:4], ['Arun (2010) inverted', 'Cao (2009) inverted', 'Mimno (2011)', 'Log-likelihood'], loc = 'upper center', frameon = False,
        bbox_to_anchor = (0.3, -0.3), ncol = 2, columnspacing = 0.5, fontsize = 12)
    fig.savefig(f'{outdir}/{prefix}.cistopic.k_selection_metrics.pdf', bbox_inches = 'tight')
    # endregion

def _generate_cistopic_bin_topics(dataset, prefix, outdir, n_components = range(25, 501, 25), worker = 0, niter = 100, 
    alpha = 50, eta = 0.1, mallet = '/rds/project/rds-Nl99R8pHODQ/toolbox/mallet', downsample = -1,
    cell_type = ['cell_type'], embedding = ['X_umap', 'X_tsne'], time_key = ['pseudotime', 'age', 'time'],
    seed = 19260817, force = False, savedir = None):

    # check progress
    if len(n_components) == 1: k_optim = n_components[0]
    elif os.path.isfile(f'{outdir}/{prefix}.cistopic.k_selection_metrics.txt'):
        k_selection_metrics = pd.read_csv(f'{outdir}/{prefix}.cistopic.k_selection_metrics.txt', sep = '\t')
        k_selection_metrics = k_selection_metrics.loc[k_selection_metrics.k.isin(n_components)].copy() # only consider the requested n_components
        k_optim = _cistopic_select_k(k_selection_metrics)
        _plot_cistopic_k_selection_metrics(prefix, outdir, k_selection_metrics, n_components = n_components)
        # new n_components may not overlap with previous runs, need to check all runs are complete
        if len(check_cistopic_complete(dataset, prefix, n_components = n_components)) > 0: k_optim = None
    else: k_optim = None
    
    if k_optim is not None and \
        os.path.isfile(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.pkl') and \
        os.path.isfile(f'{outdir}/{prefix}.cistopic.dar.{cell_type[0]}.pkl') and \
        not force:
        log.log(f'Binarised topics for {dataset}/{prefix} already exist, skipping cistopic model fitting', calling_file = 'run_cistopic')
        log.log(f'Loading binarised topics from {outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.pkl', calling_file = 'run_cistopic')
        log.log(f'Loading DARs from {outdir}/{prefix}.cistopic.dar.{cell_type[0]}.pkl', calling_file = 'run_cistopic')
        with open(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.pkl', 'rb') as f: binarised_topics = pickle.load(f)
        with open(f'{outdir}/{prefix}.cistopic.dar.{cell_type[0]}.pkl', 'rb') as f: dar = pickle.load(f)
        return binarised_topics, dar, k_optim

    import scanpy as sc
    from scipy import sparse
    from pycisTopic.cistopic_class import create_cistopic_object
    from pycisTopic.lda_models import run_cgs_models_mallet
    
    n_topics = n_components[worker]
    if len(n_components) == 1 and niter < 200:
        log.warn(f'n_iter < 200 is usually suitable only for model screening, consider increasing n_iter for final model fitting', calling_file = 'run_cistopic')
    os.makedirs(f'{outdir}/temp', exist_ok = True)

    # downsample cells if requested
    adata = sc.read_h5ad(proj.to_pathname('raw', dataset, prefix), 'r')
    adata = downsample_adata(adata, group_by = cell_type[0] if len(cell_type) > 0 else None, downsample = downsample, seed = seed)

    if adata.shape[0] > 150000:
        log.warn(f'Number of cells in {dataset}/{prefix} is {adata.shape[0]}. This may take a long time to run and may require more memory. Consider downsampling.', calling_file = 'run_cistopic')
    X = sparse.csr_matrix(adata.X.T)
    cell_names = adata.obs_names.tolist()
    peak_names = adata.var_names.tolist()
    cistopic_obj = create_cistopic_object(X, cell_names, peak_names)
    cistopic_obj.add_cell_data(adata.obs)

    # run cistopic model
    if not os.path.isfile(f'{outdir}/temp/{prefix}.cistopic.k_{n_topics}.{niter}iter.model.pkl') or force:
        log.log(f'Running cistopic model for {dataset}/{prefix} with {n_topics} topics', calling_file = 'run_cistopic')
        os.environ['MALLET_MEMORY'] = f'{mem*0.9/1024:.0f}G'
        
        models = run_cgs_models_mallet(cistopic_obj, n_topics = [n_topics], n_iter = niter, n_cpu = n_cpu,
            alpha = alpha, eta = eta, alpha_by_topic = True, eta_by_topic = False,
            random_state = seed, save_path = f'{outdir}/temp', mallet_path = mallet,
            reuse_corpus = True, tmp_path = f'{outdir}/temp'
            )
        with open(f'{outdir}/temp/{prefix}.cistopic.k_{n_topics}.{niter}iter.model.pkl', 'wb') as f: pickle.dump(models[0], f)

    if len(check_cistopic_complete(dataset, prefix, n_components = n_components)) > 0:
        log.log('Waiting for other workers to finish cistopic model fitting', calling_file = 'run_cistopic')
        return None, None, None

    # compare models
    if len(n_components) > 1:
        log.log(f'Comparing cistopic models for {dataset}/{prefix}', calling_file = 'run_cistopic')
        metrics_list = []
        for n_topics in n_components:
            with open(f'{outdir}/temp/{prefix}.cistopic.k_{n_topics}.{niter}iter.model.pkl', 'rb') as f: 
                model = pickle.load(f)
                metrics_list.append(model.metrics.assign(k = model.n_topic).set_index('k'))

        k_selection_metrics = pd.concat(metrics_list).sort_index().reset_index()
        k_selection_metrics.columns = k_selection_metrics.columns.str.lower()
        k_optim = _cistopic_select_k(k_selection_metrics) # need to select k_optim within the range of input n_components
        log.log(f'Automatically selecting {k_optim} topics for {dataset}/{prefix} based on mimno and loglikelihood', calling_file = 'run_cistopic')
        log.warn(f'Please check {outdir}/{prefix}.cistopic.k_selection_metrics.pdf for details', calling_file = 'run_cistopic')

        if os.path.isfile(f'{outdir}/{prefix}.cistopic.k_selection_metrics.txt'): # append new metrics to existing file if it exists
            k_selection_metrics = pd.concat([pd.read_csv(f'{outdir}/{prefix}.cistopic.k_selection_metrics.txt', sep = '\t'), k_selection_metrics]
                ).drop_duplicates(subset = 'k').sort_values('k').reset_index(drop = True)
        k_selection_metrics.columns = ['k','arun_2010', 'cao_juan_2009', 'mimno_2011', 'loglikelihood']
        k_selection_metrics.to_csv(f'{outdir}/{prefix}.cistopic.k_selection_metrics.txt', index = False, sep = '\t')
        _plot_cistopic_k_selection_metrics(prefix, outdir, k_selection_metrics, n_components = n_components)
    else: 
        k_optim = n_components[0]

    # export best model loadings and binarised sets
    with open(f'{outdir}/temp/{prefix}.cistopic.k_{k_optim}.{niter}iter.model.pkl', 'rb') as f:
        best_model = pickle.load(f)
    if not os.path.isfile(f'{outdir}/{prefix}.cistopic.k_{k_optim}.topic_loadings.txt.gz') or force:
        best_model.topic_region.T.to_csv(f'{outdir}/{prefix}.cistopic.k_{k_optim}.topic_loadings.txt.gz', sep = '\t')
    if not os.path.isfile(f'{outdir}/{prefix}.cistopic.k_{k_optim}.topic_scores.txt') or force:
        cell_topic = best_model.cell_topic.T # rows are now cells, columns are topics
        # normalise such that each cell sums to one
        cell_topic = cell_topic.div(cell_topic.sum(axis = 1), axis = 0)
        cell_topic.to_parquet(f'{outdir}/{prefix}.cistopic.k_{k_optim}.cell_topic.parquet', compression = 'gzip')
    log.log(f'Region weights are saved to {outdir}/{prefix}.cistopic.k_{k_optim}.topic_loadings.txt.gz', calling_file = 'run_cistopic')
    log.log(f'Cell-level scores are saved to {outdir}/{prefix}.cistopic.k_{k_optim}.cell_topic.parquet', calling_file = 'run_cistopic')
    cistopic_obj.add_LDA_model(best_model)

    # identify DARs for each cell type annotation
    if not all([os.path.isfile(f'{outdir}/{prefix}.cistopic.dar.{ct}.pkl') for ct in cell_type]) or force:
        from pycisTopic.diff_features import impute_accessibility, normalize_scores, find_highly_variable_features, find_diff_features
        log.log(f'Identifying differentially accessible regions for {dataset}/{prefix}', calling_file = 'run_cistopic')
        # this step is memory intensive, need to subset cells if the dataset is large
        free_bytes = mem * 1024**2 * 0.15 # use 15% of the available memory per matrix
        n_cells = int(free_bytes / (adata.shape[1] * 4)) # 4 bytes per float32
        n_peaks = int(free_bytes / (adata.shape[0] * 4)) # 4 bytes per float32
        if adata.shape[0] > n_cells:
            selected_cells = downsample_adata(adata, downsample = int(n_cells/adata.obs[cell_type[0]].nunique()) if cell_type else n_cells, 
                group_by = cell_type[0] if cell_type else None, seed = seed, index_only = True) + '___cisTopic'
            selected_cells = selected_cells.tolist()
            log.log(f'Subsetting to {len(selected_cells)} cells for HVP identification which uses dense matrices', calling_file = 'run_cistopic')
            memory_constraint = True
            log.log(f'Limiting to {n_peaks} highly variable peaks for HVP identification', calling_file = 'run_cistopic')
        else: selected_cells = None; memory_constraint = False
        imputed_acc_obj = impute_accessibility(cistopic_obj, selected_cells = selected_cells, selected_regions = None, scale_factor = 1e6)
        gc.collect()
        norm_imputed_obj = normalize_scores(imputed_acc_obj, scale_factor = 1e6)
        hvp = find_highly_variable_features(norm_imputed_obj, min_disp = 0.05, min_mean = 0.0125, max_mean = 3, max_disp = np.inf, 
            n_bins = 20, n_top_features = n_peaks if memory_constraint else None, plot = False)
        del norm_imputed_obj, imputed_acc_obj; gc.collect()
        # re-impute using just HVPs to save memory
        imputed_acc_obj = impute_accessibility(cistopic_obj, selected_cells = None, selected_regions = hvp, scale_factor = 1e6)
        
        log.log(f'Found {len(hvp)} highly variable peaks for {dataset}/{prefix}', calling_file = 'run_cistopic')
        for ct in log.tqdm(cell_type, desc = f'Identifying DARs for {dataset}/{prefix}', calling_file = 'run_cistopic'):
            if os.path.isfile(f'{outdir}/{prefix}.cistopic.dar.{ct}.pkl') and not force: continue
            log.log(f'Identifying DARs for {ct} in {dataset}/{prefix}', calling_file = 'run_cistopic')
            os.environ['RAY_memory_usage_threshold'] = '0.97'
            markers_dict = find_diff_features(cistopic_obj, imputed_acc_obj, # the imputed_acc_obj only contains HVPs, no need to specify var_features
                variable = ct, n_cpu = max(int(n_cpu/2), 1), split_pattern = '-',
                _temp_dir = '/rds/user/yh464/hpc-work/temp/ray') # must use a short path name as ray has a limit of 107 bytes for the tmpdir
            with open(f'{outdir}/{prefix}.cistopic.dar.{ct}.pkl', 'wb') as f: pickle.dump(markers_dict, f)
    dar = pickle.load(open(f'{outdir}/{prefix}.cistopic.dar.{cell_type[0]}.pkl', 'rb'))
    log.log(f'DARs for {cell_type[0]} in {dataset}/{prefix} are saved to {outdir}/{prefix}.cistopic.dar.{cell_type[0]}.pkl', calling_file = 'run_cistopic')

    # binarise topics and annotate topics with cell types
    from pycisTopic.topic_binarization import binarize_topics
    from pycisTopic.topic_qc import topic_annotation
    binarised_topics = binarize_topics(cistopic_obj, method = 'otsu') 
    bin_topics_cells = binarize_topics(cistopic_obj, method = 'otsu', target = 'cell')

    # returns a dict of f'Topic {i}': pd.DataFrame(topic_score, index = region_names, columns = [f'Topic {i}'])
    # convert to MAGMA format: Topic_{i} region_1 region_2 ... region_n
    
    if not os.path.isfile(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.pkl') or force:
        with open(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.pkl', 'wb') as f: pickle.dump(binarised_topics, f)
    if not os.path.isfile(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics_cells.pkl') or force:
        with open(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics_cells.pkl', 'wb') as f: pickle.dump(bin_topics_cells, f)
    log.log(f'Binarised topics for {dataset}/{prefix} with {k_optim} topics are saved to {outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.pkl', 
        calling_file = 'run_cistopic')

    with open(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.txt', 'w') as f:
        for topic, peaks in binarised_topics.items():
            topic = topic.replace(' ', '_').lower()
            f.write(f'{prefix}.k_{k_optim}.{topic} ' + ' '.join(peaks.index.tolist()) + '\n')

            if len(peaks.index) < 1000: log.warn(
                f'{topic} in {dataset}/{prefix} has only {len(peaks.index)} peaks after binarization, consider using a lower number of topics', 
                calling_file = 'run_cistopic')

    if not os.path.isfile(f'{outdir}/{prefix}.cistopic.k_{k_optim}.topic_annotation.txt') or force:
        log.log(f'Annotating topics for {dataset}/{prefix} with {k_optim} topics', calling_file = 'run_cistopic')
        for ct in cell_type: cistopic_obj.cell_data[ct] = cistopic_obj.cell_data[ct].astype(str) # ensure cell type is string
        topic_annot = pd.concat([
            topic_annotation(cistopic_obj, annot_var = ct, binarized_cell_topic = bin_topics_cells, general_topic_thr = 0.2
                ).reset_index(names = 'topic').rename(columns = {ct: 'cell_type'}).assign(annotation = ct).iloc[:, [0,5,1,2,3,4]]
            for ct in cell_type
        ])
        topic_annot.to_csv(f'{outdir}/{prefix}.cistopic.k_{k_optim}.topic_annotation.txt', sep = '\t', index = False)
        log.log(f'Cell type annotation for binarised topics is saved to {outdir}/{prefix}.cistopic.k_{k_optim}.topic_annotation.txt', calling_file = 'run_cistopic')

    return binarised_topics, dar, k_optim

def _run_cistarget_ctx(dataset, prefix, outdir, cell_type, binarised_topics_pr, dar_pr, ctx_db_path, motif_annot_path,
    species = 'homo_sapiens', auc_threshold = 0.005, nes_threshold = 3.0, rank_threshold = 0.05, annot_version = 'v10nr_clust', 
    annotation_to_use = ['Direct_annot','Motif_similarity_annot','Orthology_annot','Motif_similarity_and_Orthology_annot',], 
    motif_similarity_fdr = 0.001, orthologous_identity_threshold = 0.0, motifs_to_use = None, force = False, no_return = True):
    # default arguments are copied from pycistarget package default

    import h5py
    try: import pyranges as pr
    except: import pyranges1 as pr
    from pycistarget.input_output import read_hdf5
    
    topics_outfile = f'{outdir}/{prefix}.cistopic.k_{len(binarised_topics_pr)}.cistarget_ctx.h5'
    dar_outfile = f'{outdir}/{prefix}.cistopic.dar.{cell_type}.cistarget_ctx.h5'
    if os.path.isfile(topics_outfile) and force: os.remove(topics_outfile)
    if os.path.isfile(dar_outfile) and force: os.remove(dar_outfile)
    if os.path.isfile(topics_outfile):
        with h5py.File(topics_outfile, 'r') as file: topics_completed = list(file.keys())
    else: topics_completed = []
    if os.path.isfile(dar_outfile):
        with h5py.File(dar_outfile, 'r') as file: dar_completed = list(file.keys())
    else: dar_completed = []
    log.log(f'{len(topics_completed)} / {len(binarised_topics_pr)} topics completed pycisTarget for {dataset}/{prefix}', calling_file = 'run_cistopic')
    log.log(f'{len(dar_completed)} / {len(dar_pr)} DARs completed pycisTarget for {dataset}/{prefix}', calling_file = 'run_cistopic')

    if all([topic in topics_completed for topic in binarised_topics_pr.keys()]) and all([ct in dar_completed for ct in dar_pr.keys()]):
        log.log(f'pycisTarget results for {dataset}/{prefix} already exist, skipping pycisTarget', calling_file = 'run_cistopic')
        if no_return: return None, None
        topics_results = read_hdf5(topics_outfile)
        dar_results = read_hdf5(dar_outfile)
        return topics_results, dar_results
    
    from pycistarget.motif_enrichment_cistarget import cisTargetDatabase, cisTarget
    log.log(f'Reading cisTarget database for {dataset}/{prefix}', calling_file = 'run_cistopic')
    all_regions = pr.concat(list(binarised_topics_pr.values()) + list(dar_pr.values()))
    ctx_db = cisTargetDatabase(fname = ctx_db_path,region_sets = all_regions)

    log.log(f'Running pycisTarget for {dataset}/{prefix} using {len(binarised_topics_pr)} topics', calling_file = 'run_cistopic')
    metadata = dict(species = species,
        auc_threshold = auc_threshold, nes_threshold = nes_threshold, rank_threshold = rank_threshold, path_to_motif_annotations = motif_annot_path,
        annotation_version = annot_version, annotation_to_use = annotation_to_use, motif_similarity_fdr = motif_similarity_fdr,
        orthologous_identity_threshold = orthologous_identity_threshold, motifs_to_use = motifs_to_use)

    for topic, peaks in log.tqdm(binarised_topics_pr.items(), desc = f'Running pycisTarget for {dataset}/{prefix} topics',
        total = len(binarised_topics_pr), calling_file = 'run_cistopic'):
        if topic in topics_completed: continue
        try:
            ctx_obj = cisTarget(region_set = peaks, name = topic, **metadata)
            ctx_obj.run_ctx(ctx_db)
            ctx_obj.write_hdf5(topics_outfile, mode = 'a')
        except:
            log.warn(f'Topic {topic} only has {len(peaks)} peaks, pycistarget failed')

    log.log(f'Running pycisTarget for {dataset}/{prefix} using {len(dar_pr)} DARs across {cell_type}', calling_file = 'run_cistopic')
    for ct, peaks in log.tqdm(dar_pr.items(), desc = f'Running pycisTarget for {dataset}/{prefix} DARs', total = len(dar_pr), calling_file = 'run_cistopic'):
        if ct in dar_completed: continue
        try:
            ctx_obj = cisTarget(region_set = peaks, name = ct, **metadata)
            ctx_obj.run_ctx(ctx_db)
            ctx_obj.write_hdf5(dar_outfile, mode = 'a')
        except:
            log.warn(f'DAR {ct} only has {len(peaks)} peaks, pycistarget failed', calling_file = 'run_cistopic')

    if no_return: return None, None
    topics_results = read_hdf5(topics_outfile)
    dar_results = read_hdf5(dar_outfile)
    return topics_results, dar_results

def _run_cistarget_dem(dataset, prefix, outdir, cell_type, binarised_topics_pr, dar_pr, background_pr, dem_db_path, motif_annot_path,
    species = 'homo_sapiens', adjpval_thr = 0.05, log2fc_thr = 1.0, mean_fg_thr = 0.0, motif_hit_thr = None, annot_version = 'v10nr_clust',
    annotation_to_use = ['Direct_annot','Motif_similarity_annot','Orthology_annot','Motif_similarity_and_Orthology_annot'],
    motif_similarity_fdr = 0.001, orthologous_identity_threshold = 0.5, motifs_to_use = None, seed = 19260817, force = False, no_return = True):
    # default arguments are copied from pycistarget package default

    import h5py
    try: import pyranges as pr
    except: import pyranges1 as pr
    from pycistarget.input_output import read_hdf5

    topics_outfile = f'{outdir}/{prefix}.cistopic.k_{len(binarised_topics_pr)}.cistarget_dem.h5'
    dar_outfile = f'{outdir}/{prefix}.cistopic.dar.{cell_type}.cistarget_dem.h5'

    if os.path.isfile(topics_outfile) and force: os.remove(topics_outfile)
    if os.path.isfile(dar_outfile) and force: os.remove(dar_outfile)
    if os.path.isfile(topics_outfile):
        with h5py.File(topics_outfile, 'r') as file: topics_completed = list(file.keys())
    else: topics_completed = []
    if os.path.isfile(dar_outfile):
        with h5py.File(dar_outfile, 'r') as file: dar_completed = list(file.keys())
    else: dar_completed = []
    log.log(f'{len(topics_completed)} / {len(binarised_topics_pr)} topics completed pycisTarget DEM for {dataset}/{prefix}', calling_file = 'run_cistopic')
    log.log(f'{len(dar_completed)} / {len(dar_pr)} DARs completed pycisTarget DEM for {dataset}/{prefix}', calling_file = 'run_cistopic')

    if all([topic in topics_completed for topic in binarised_topics_pr.keys()]) and all([ct in dar_completed for ct in dar_pr.keys()]):
        log.log(f'pycisTarget DEM results for {dataset}/{prefix} already exist, skipping pycisTarget DEM', calling_file = 'run_cistopic')
        if no_return: return None, None
        topics_results = read_hdf5(topics_outfile)
        dar_results = read_hdf5(dar_outfile)
        return topics_results, dar_results

    from pycistarget.motif_enrichment_dem import DEMDatabase, DEM
    log.log(f'Reading DEM database from {dem_db_path}', calling_file = 'run_cistopic')
    dem_db = DEMDatabase(dem_db_path)
    _, dem_scores = dem_db.get_scores( # merge all regions to read scores from memory
        pr.concat(list(binarised_topics_pr.values()) + list(dar_pr.values()) + [background_pr]))
    
    log.log(f'Running pycisTarget DEM for {dataset}/{prefix} using {len(binarised_topics_pr)} topics', calling_file = 'run_cistopic')
    metadata = dict(species = species, adjpval_thr = adjpval_thr, log2fc_thr = log2fc_thr, mean_fg_thr = mean_fg_thr, motif_hit_thr = motif_hit_thr,
        path_to_motif_annotations = motif_annot_path, annotation_version = annot_version, annotation_to_use = annotation_to_use,
        motif_similarity_fdr = motif_similarity_fdr, orthologous_identity_threshold = orthologous_identity_threshold, motifs_to_use = motifs_to_use)

    for topic, peaks in log.tqdm(binarised_topics_pr.items(), desc = f'Running pycisTarget DEM for {dataset}/{prefix} topics',
        total = len(binarised_topics_pr), calling_file = 'run_cistopic'):
        if topic in topics_completed: continue
        try:
            # remove foreground from background
            # fg, bg = get_foreground_and_background_regions(peaks, background_pr, 
            #     # default pycistarget DEM parameters, see https://github.com/aertslab/pycistarget/blob/main/src/pycistarget/cli/commands.py
            #     balance_number_of_promoters = False, seed = seed) # automatically removes foreground from background
            fg = peaks; bg = background_pr.subtract(peaks) # remove foreground from background
            dem_obj = DEM(foreground_regions = fg, background_regions = bg, name = topic, **metadata)
            dem_obj.run(dem_db, dem_scores) # run(dem_db) for pycistarget 1.1.0, current version manually edited for 1.2.0
            dem_obj.write_hdf5(topics_outfile, mode = 'a')
        except:
            log.warn(f'Topic {topic} only has {len(peaks)} peaks, pycistarget DEM failed')

    log.log(f'Running pycisTarget DEM for {dataset}/{prefix} using {len(dar_pr)} DARs across {cell_type}', calling_file = 'run_cistopic')
    for ct, peaks in log.tqdm(dar_pr.items(), desc = f'Running pycisTarget DEM for {dataset}/{prefix} DARs', total = len(dar_pr), calling_file = 'run_cistopic'):
        if ct in dar_completed: continue
        try:
            # remove foreground from background
            fg = peaks
            bg = background_pr.subtract(peaks) # automatically removes foreground from background
            dem_obj = DEM(foreground_regions = fg, background_regions = bg, name = ct, **metadata)
            dem_obj.run(dem_db, dem_scores)
            dem_obj.write_hdf5(dar_outfile, mode = 'a')
        except:
            log.warn(f'DAR {ct} only has {len(peaks)} peaks, pycistarget DEM failed')

    if no_return: return None, None
    topics_results = read_hdf5(topics_outfile)
    dar_results = read_hdf5(dar_outfile)
    return topics_results, dar_results

def run_cistopic(dataset, prefix, outdir, n_components = range(25, 501, 25), 
    worker = 0, niter = 100, top = 3000, downsample = -1, alpha = 50, eta = 0.1, 
    scenic_db = tool['scenic_db'], 
    mallet = tool['mallet'],
    cell_type = ['cell_type'], embedding = ['X_umap', 'X_tsne'], time_key = ['pseudotime', 'age', 'time'],
    seed = 19260817, force = False, savedir = None):

    try: import pyranges as pr
    except: import pyranges1 as pr
    binarised_topics, dar, k_optim = _generate_cistopic_bin_topics(dataset, prefix, outdir, n_components = n_components, worker = worker, niter = niter,
        alpha = alpha, eta = eta, mallet = mallet, downsample = downsample, cell_type = cell_type, embedding = embedding, time_key = time_key, 
        seed = seed, force = force, savedir = savedir)
    if binarised_topics is None: return

    # binarise topics using top peaks if requested
    log.log(f'Binarising topics using top {top} peaks for {dataset}/{prefix}', calling_file = 'run_cistopic')
    if top > 0 and (not os.path.isfile(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.top{top}.pkl') or force):
        peak_scores = pd.read_table(f'{outdir}/{prefix}.cistopic.k_{k_optim}.topic_loadings.txt.gz', index_col = 0)
        with open(f'{outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.top{top}.pkl', 'wb') as f:
            pickle.dump({topic: peaks.sort_values(ascending = False).head(top) for topic, peaks in peak_scores.items()}, f)
    log.log(f'Binarised topics using top {top} peaks are saved to {outdir}/{prefix}.cistopic.k_{k_optim}.binarised_topics.top{top}.pkl', calling_file = 'run_cistopic')

    # convert the binarized topics to a dict of pyRanges objects
    def ct_set_to_pr(peak_dict):
        return {re.sub('[^A-Za-z0-9]+', '_', str(ct)): pr.PyRanges(
            chromosomes = peaks.index.str.split(':|-').str[0],
            starts = peaks.index.str.split(':|-').str[1].astype(int),
            ends = peaks.index.str.split(':|-').str[2].astype(int)
        ) for ct, peaks in peak_dict.items()}
    binarised_topics_pr = ct_set_to_pr(binarised_topics)
    dar_pr = ct_set_to_pr(dar)

    # pyGREAT pipeline
    # convert the binarized topics to a dict of pyRanges objects
    # currently not implemented because the pyGREAT server http://great.stanford.edu/public/cgi-bin/greatWeb.php is down
    # from pycisTopic.pyGREAT import pyGREAT
    # topics_pygreat = pyGREAT(binarised_topics_pr, species = 'hg38')
    # # returns a dict {Topic i: {ontology: pd.DataFrame()}}
    # topics_pygreat_df = pd.concat([
    #     pd.concat([df.assign(ontology = ontology) for ontology, df in topic_dict.items()]
    #     ).assign(topic = topic) for topic, topic_dict in topics_pygreat.items()])
    # topics_pygreat_df.to_csv(f'{outdir}/{prefix}.cistopic.k_{k_optim}.pyGREAT.txt', sep = '\t', index = False)

    # alternative pipeline: greatpy (using locally built databases)
    if not os.path.isfile(f'{outdir}/{prefix}.cistopic.k_{k_optim}.greatpy.txt') or force:
        topics_greatpy = greatpy_enrichment_batch(binarised_topics_pr, species = 'hg38')
        topics_greatpy.to_csv(f'{outdir}/{prefix}.cistopic.k_{k_optim}.greatpy.txt', sep = '\t', index = False)
    if not os.path.isfile(f'{outdir}/{prefix}.cistopic.dar.{cell_type[0]}.greatpy.txt') or force:
        dar_greatpy = greatpy_enrichment_batch(dar_pr, species = 'hg38')
        dar_greatpy.to_csv(f'{outdir}/{prefix}.cistopic.dar.{cell_type[0]}.greatpy.txt', sep = '\t', index = False)
    if len(cell_type) > 1:
        for ct in cell_type[1:]:
            if os.path.isfile(f'{outdir}/{prefix}.cistopic.dar.{ct}.greatpy.txt') and not force: continue
            dar_ct = pickle.load(open(f'{outdir}/{prefix}.cistopic.dar.{ct}.pkl', 'rb'))
            dar_ct_pr = ct_set_to_pr(dar_ct)
            dar_greatpy = greatpy_enrichment_batch(dar_ct_pr, species = 'hg38')
            dar_greatpy.to_csv(f'{outdir}/{prefix}.cistopic.dar.{ct}.greatpy.txt', sep = '\t', index = False)

    # pycisTarget pipeline
    _run_cistarget_ctx(dataset, prefix, outdir, cell_type[0], binarised_topics_pr, dar_pr,
        ctx_db_path = f'{scenic_db}/hg38_screen_v10_clust.regions_vs_motifs.rankings.feather',
        motif_annot_path = f'{scenic_db}/motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl',
        force = force, no_return = True) # use default arguments for pycisTarget, which are copied from pycistarget package default

    # background regions are all peaks in the dataset
    import h5py
    with h5py.File(proj.to_pathname('raw', dataset, prefix), 'r') as f:
        var_names = pd.Series(f['var'][f['var'].attrs['_index']][:].astype(str))
        background_pr = pr.PyRanges(
            chromosomes = var_names.str.split(':|-').str[0],
            starts = var_names.str.split(':|-').str[1].astype(int),
            ends = var_names.str.split(':|-').str[2].astype(int)
        )
    _run_cistarget_dem(dataset, prefix, outdir, cell_type[0], binarised_topics_pr, dar_pr, background_pr,
        dem_db_path = f'{scenic_db}/hg38_screen_v10_clust.regions_vs_motifs.scores.feather',
        motif_annot_path = f'{scenic_db}/motifs-v10nr_clust-nr.hgnc-m0.001-o0.0.tbl',
        seed = seed, force = force, no_return = True) # use default arguments for pycisTarget, which are copied from pycistarget package default

    # if all workers have finished, clean cache files that cannot be reused
    for x in glob.glob(f'{outdir}/temp/*state.mallet.gz') + glob.glob(f'{outdir}/temp/*inferencer.mallet') + \
        glob.glob(f'{outdir}/temp/*doctopics.txt') + glob.glob(f'{outdir}/temp/*topickeys.txt') + glob.glob(f'{outdir}/temp/Topic*.pkl'):
        if os.path.isfile(x): os.remove(x)
# endregion

# region: scOpen pipeline
def check_scopen_complete(dataset, prefix, n_components = range(25, 501, 25)):
    outdir = os.path.dirname(proj.to_pathname('atac_programmes_scopen', dataset, prefix))
    os.makedirs(f'{outdir}/temp', exist_ok = True)
    incomplete_idx = []
    for i, n_topics in enumerate(n_components):
        if not os.path.isfile(f'{outdir}/temp/{prefix}.scopen.k_{n_topics}.weights.txt'):
            incomplete_idx.append(i)
    return incomplete_idx

def run_scopen(dataset, prefix, outdir, n_components = range(25, 501, 25), n_peaks = 100000, top = 3000, worker = 0,
    downsample = -1, cell_type = ['cell_type'], embedding = ['X_umap', 'X_tsne'], time_key = ['pseudotime', 'age', 'time'],
    seed = 19260817, force = False, savedir = None):

    import scanpy as sc
    import anndata as ad
    from kneed import KneeLocator
    from scopen.Main import tf_idf_transform, run_nmf
    from _utils.gadgets import mv_symlink
    try: import pyranges as pr
    except: import pyranges1 as pr

    os.makedirs(f'{outdir}/temp', exist_ok = True)

    # downsample cells if requested
    temp_h5ad_path = f'{outdir}/temp/{prefix}.hvp.h5ad'
    tfidf_path = f'{outdir}/temp/{prefix}.tfidf.h5ad'
    if worker == 0 and (not os.path.isfile(tfidf_path) or force):
        adata = sc.read_h5ad(proj.to_pathname('raw', dataset, prefix), 'r')
        adata = downsample_adata(adata, group_by = cell_type[0] if len(cell_type) > 0 else None, downsample = downsample, seed = seed)
        adata.X.data[:] = 1 # convert to binary matrix
        adata.X = adata.X.astype('int8')
        sc.pp.filter_cells(adata, min_counts = 1)
        sc.pp.filter_genes(adata, min_cells = 1)

        # select highly variable peaks
        sc.pp.highly_variable_genes(adata, n_top_genes = n_peaks, flavor = 'seurat_v3')
        adata_hvp = adata[:, adata.var['highly_variable']].copy()
        sc.write(temp_h5ad_path, adata_hvp)
        del adata

        # run tf-idf transformation
        adata_tfidf = ad.AnnData(X = tf_idf_transform(adata_hvp.X.T).T, obs = adata_hvp.obs.copy(), var = adata_hvp.var.copy())
        sc.write(tfidf_path, adata_tfidf)
        del adata_hvp

    elif os.path.isfile(tfidf_path):
        adata_tfidf = sc.read_h5ad(tfidf_path)
    else:
        log.warn('TF-IDF transformation not complete, please run again after worker 0 completes.', calling_file = 'run_scopen')
        return

    # run NMF decomposition based on TF-IDF transformed matrix
    k = n_components[worker]
    if not os.path.isfile(f'{outdir}/temp/{prefix}.scopen.k_{k}.weights.txt') or force:
        log.log(f'Running scOpen model for {dataset}/{prefix} with {k} components', calling_file = 'run_scopen')
        nmf_output = run_nmf((adata_tfidf.X.T, k, 1, 200, 1, seed, 'nndsvd')) # alpha = 1, 200 iters, verbose = 1
        W = pd.DataFrame(nmf_output[0], index = adata_tfidf.var_names, columns = [f'F{i}' for i in range(1, k + 1)])
        H = pd.DataFrame(nmf_output[1].T, index = adata_tfidf.obs_names, columns = [f'F{i}' for i in range(1, k + 1)])
        error = nmf_output[2]
        W.to_csv(f'{outdir}/temp/{prefix}.scopen.k_{k}.weights.txt', sep = '\t')
        H.to_csv(f'{outdir}/temp/{prefix}.scopen.k_{k}.scores.txt', sep = '\t')
        with open(f'{outdir}/temp/{prefix}.scopen.k_{k}.error.txt', 'w') as f: print(error, file = f)
    log.log(f'scOpen model for {dataset}/{prefix} with {k} components completed', calling_file = 'run_scopen')
    log.log(f'Output saved to {outdir}/temp/{prefix}.scopen.k_{k}.weights.txt', calling_file = 'run_scopen')

    # compare all values of k
    if len(check_scopen_complete(dataset, prefix, n_components = n_components)) > 0:
        log.log('Waiting for other workers to finish scOpen model fitting', calling_file = 'run_scopen')
        return

    df = pd.DataFrame(dict(n_components = n_components, 
        error = [float(open(f'{outdir}/temp/{prefix}.scopen.k_{k}.error.txt').read().strip()) for k in n_components], knee = False))
    kl = KneeLocator(df.n_components, df.error, curve = 'convex', direction = 'decreasing')
    df.loc[df.n_components == kl.knee, 'knee'] = True
    df.to_csv(f'{outdir}/{prefix}.scopen.k_selection_metrics.txt', index = False, sep = '\t')
    if not os.path.islink(f'{outdir}/temp/{prefix}.scopen.k_{kl.knee}.weights.txt'):
        mv_symlink(f'{outdir}/temp/{prefix}.scopen.k_{kl.knee}.weights.txt', f'{outdir}/{prefix}.scopen.k_{kl.knee}.weights.txt')
    if not os.path.islink(f'{outdir}/temp/{prefix}.scopen.k_{kl.knee}.scores.txt'):
        mv_symlink(f'{outdir}/temp/{prefix}.scopen.k_{kl.knee}.scores.txt', f'{outdir}/{prefix}.scopen.k_{kl.knee}.scores.txt')
    log.log(f'Automatically selecting {kl.knee} components for {dataset}/{prefix} based on knee point of reconstruction error', calling_file = 'run_scopen')

    # extract top 3000 peaks per factor and run greatpy
    if top > 0 and (not os.path.isfile(f'{outdir}/{prefix}.scopen.k_{kl.knee}.top{top}.greatpy.txt') or force):
        W = pd.read_table(f'{outdir}/{prefix}.scopen.k_{kl.knee}.weights.txt', index_col = 0)
        top_peaks = {f'F{i}': W[f'F{i}'].sort_values(ascending = False).head(top) for i in range(1, kl.knee + 1)}
        top_peaks_df = {topic: pr.PyRanges(
            chromosomes = peaks.index.str.split(':|-').str[0],
            starts = peaks.index.str.split(':|-').str[1].astype(int),
            ends = peaks.index.str.split(':|-').str[2].astype(int))
            for topic, peaks in top_peaks.items()}
        greatpy_results = greatpy_enrichment_batch(top_peaks_df, species = 'hg38')
        greatpy_results.to_csv(f'{outdir}/{prefix}.scopen.k_{kl.knee}.top{top}.greatpy.txt', sep = '\t', index = False)
# endregion

# region: scPrinter pipeline
def _scprinter_import_single_file(args):
    (
        path,
        barcode,
        genome,
        output_path,
        sample_name,
        force,
        snap_kwargs,
    ) = args

    import snapatac2 as snap
    from scprinter.shift_detection import detect_shift

    try:
        if force: raise RuntimeError()
        if not os.path.isfile(output_path): raise FileNotFoundError()
        data = snap.read(output_path)
        n_cells = len(data.obs_names)
        if n_cells == 0:
            data.close()
            log.error(f'No cells found in {output_path}, re-importing from {path}', calling_file = 'run_scprinter')
            raise RuntimeError()
        log.log(f'Found existing snap file for {path}, skipping import', calling_file = 'run_scprinter')
    except:
        data = snap.pp.import_fragments(
            path,
            file=output_path,
            whitelist=barcode,
            chrom_sizes=genome.chrom_sizes,
            **snap_kwargs,
        )
        n_cells = len(data.obs_names)

    if all([data.obs.__contains__(x) for x in ['frag_path', 'frag_sample_name', 'plus_shift', 'minus_shift', 'tsse']]) and not force:
        data.close()
        log.log(f'Found existing metadata for {path}, skipping metadata addition', calling_file = 'run_scprinter')
        return output_path
    
    plus_shift, minus_shift = detect_shift(path, genome = genome)
    log.log(f'Detected plus_shift = {plus_shift}, minus_shift = {minus_shift} for {path}', calling_file = 'run_scprinter')
    data.obs['frag_path'] = [str(path)] * n_cells
    data.obs['frag_sample_name'] = [sample_name] * n_cells
    data.obs['plus_shift'] = [plus_shift] * n_cells
    data.obs['minus_shift'] = [minus_shift] * n_cells
    if not data.obs.__contains__('tsse') or force: # data.obs.columns does not work for snap objects, use __contains__ instead
        snap.metrics.tsse(data, genome.fetch_gff())
        log.log(f'Calculated TSSE for {path}', calling_file = 'run_scprinter')
    data.close()
    return output_path

def _scprinter_frag2insertions(args):
    (path, batch_id, row_start, row_end, chrom_names, chrom_starts, chrom_ends, output_dir) = args
    if all([os.path.isfile(f'{output_dir}/{chrom}_batch_{batch_id:06d}.npz') for chrom in chrom_names]):
        return batch_id

    import snapatac2 as snap
    import h5py, hdf5plugin # required to read h5ad files for scprinter
    from scipy.sparse import csr_array, save_npz

    # data = snap.read(path, backed = 'r')
    data = h5py.File(path, 'r')
    n_cells = row_end - row_start

    try:
        if 'fragment_paired' in data['obsm'].keys():
            x = data['obsm']['fragment_paired']
            paired = True

        elif 'fragment_single' in data['obsm'].keys():
            x = data['obsm']['fragment_single']
            paired = False

        else:
            raise ValueError('No fragment matrix found')

        xb_indptr = x['indptr'][row_start:row_end + 1].astype(np.int64, copy=False)
        xb_indices = x['indices'][xb_indptr[0]:xb_indptr[-1]].astype(np.int64, copy=False)
        xb_values = x['data'][xb_indptr[0]:xb_indptr[-1]].astype(np.int64, copy=False)
        xb_indptr -= int(xb_indptr[0]) # make indptr start from 0

        plus_shift = data['obs']['plus_shift'][row_start:row_end]
        minus_shift = data['obs']['minus_shift'][row_start:row_end]
        assert np.all(plus_shift == plus_shift[0]), 'plus_shift should be the same for all cells in the batch'
        assert np.all(minus_shift == minus_shift[0]), 'minus_shift should be the same for all cells in the batch'
        plus_shift = plus_shift[0]
        minus_shift = minus_shift[0]
        extra_plus_shift = 4 - plus_shift
        extra_minus_shift = -5 - minus_shift

        if paired:
            left = xb_indices.astype(np.int64, copy=False) + extra_plus_shift
            right = xb_indices.astype(np.int64, copy=False) + xb_values.astype(np.int64, copy=False) + extra_minus_shift

            positions = np.empty(len(left) * 2, dtype=np.int64)
            positions[0::2] = left
            positions[1::2] = right
            indptr = xb_indptr.astype(np.int64) * 2

        else:
            positions = xb_indices.astype(np.int64, copy=True)
            mask = xb_values > 0
            positions[mask] += extra_plus_shift
            positions[~mask] += 1 + extra_minus_shift
            indptr = xb_indptr

        row_ids = np.repeat(
            np.arange(n_cells, dtype=np.int32),
            np.diff(indptr),
        )

        for chrom, chrom_start, chrom_end in zip(
            chrom_names,
            chrom_starts,
            chrom_ends,
        ):
            chrom_length = int(chrom_end - chrom_start)

            keep = (
                (positions >= chrom_start)
                & (positions < chrom_end)
            )

            local_positions = positions[keep] - chrom_start
            local_rows = row_ids[keep]

            matrix = csr_array(
                (
                    np.ones(
                        len(local_positions),
                        dtype=np.int8,
                    ),
                    (local_rows, local_positions),
                ),
                shape=(n_cells, chrom_length),
                dtype=np.int8,
            )

            matrix.sum_duplicates()
            save_npz(f'{output_dir}/{chrom}_batch_{batch_id:06d}.npz', matrix)
            del matrix, keep, local_positions, local_rows

        return batch_id

    finally: data.close()

def _scprinter_import_data(path, barcodes, genome, savename, sample_names = None, force = False, **kwargs):
    import snapatac2 as snap
    import h5py
    from scipy import sparse
    import scprinter as scp
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    
    if len(path) != len(barcodes):
        log.error(f'Number of fragment files ({len(path)}) does not match number of barcode files ({len(barcodes)})', calling_file = 'run_scprinter')
        raise RuntimeError()
    if sample_names is None: sample_names = [''] * len(path)
    if len(sample_names) != len(path):
        log.error(f'Number of sample names ({len(sample_names)}) does not match number of fragment files ({len(path)})', calling_file = 'run_scprinter')
        raise RuntimeError()

    outdir = os.path.dirname(savename)
    os.makedirs(outdir, exist_ok = True)
    tmpdir = f'{outdir}/temp'
    os.makedirs(tmpdir, exist_ok = True)

    # import fragments
    if len(path) > 1:
        # try loading the entire combined dataset if present
        try:
            if force: raise RuntimeError()
            if not os.path.isfile(savename):
                raise FileNotFoundError()
            data = snap.read(savename)
            if len(data.obs_names) == 0 or 'reference_sequences' not in data.uns.keys() or (
                'fragment_paired' not in data.obsm.keys() and 'fragment_single' not in data.obsm.keys()):
                data.close()
                log.error(f'Existing combined dataset {savename} is invalid, re-importing', calling_file = 'run_scprinter')
                raise RuntimeError()
            log.log(f'Found existing combined dataset {savename}, skipping import', calling_file = 'run_scprinter')
            data.close()
        except:
            # run in parallel, writing to temporary files and merging later
            log.log(f'Importing {len(path)} fragment files in parallel using {n_cpu} CPUs', calling_file = 'run_scprinter')
            tasks = []
            outputs = []
            for file, barcode, sample_name in zip(path, barcodes, sample_names):
                prefix = os.path.basename(file).replace('.tsv.gz','').replace('.tsv','')
                output_path = f'{tmpdir}/{prefix}.fragments.h5ad'
                tasks.append((file, barcode, genome, output_path, sample_name, force, kwargs))
                outputs.append((prefix, output_path))
            ctx = mp.get_context('spawn')
            results = []
            with ProcessPoolExecutor(max_workers = n_cpu, mp_context = ctx) as pool:
                futures = [pool.submit(_scprinter_import_single_file, task) for task in tasks]
                for future in log.tqdm(as_completed(futures), total = len(futures), desc = 'Importing fragment files', calling_file = 'run_scprinter'):
                    results.append(future.result())
            
            # combine into one file
            dataset = snap.AnnDataSet(adatas = outputs, filename = f'{tmpdir}/combined.fragments.h5ad')
            data = snap.AnnData(filename = savename)
            data.obs = dataset.adatas.obs[:]
            data.obs_names = dataset.obs_names[:] if all([x == '' for x in sample_names]) else [
                f'{sample}_{cell}' for sample, cell in zip(dataset.adatas.obs[:]['frag_sample_name'], dataset.obs_names[:])]
            for key in dataset.adatas.obsm.keys():
                if key.startswith('fragment_'):
                    data.obsm[key] = dataset.adatas.obsm[key]

            data.uns['reference_sequences'] = dataset.uns['reference_sequences']
            dataset.close(); data.close()
    else:
        _scprinter_import_single_file((path[0], barcodes[0], genome, savename, sample_names[0], force, kwargs))

    # change the original frags_to_insertions bit
    log.log(f'Converting fragments to insertions for {savename}', calling_file = 'run_scprinter')
    data = snap.read(savename, backed = 'r')
    refs = data.uns['reference_sequences']
    chrom_names = refs['reference_seq_name'].to_numpy()
    if all([f'insertion_{chrom}' in data.obsm.keys() for chrom in chrom_names]) and not force:
        log.log(f'Found existing insertion matrices for {savename}, skipping fragments to insertions conversion', calling_file = 'run_scprinter')
        data.close()
        return scp.load_printer(savename, genome = genome)
    chrom_lengths = refs['reference_seq_length'].to_numpy()

    chrom_ends = np.cumsum(chrom_lengths, dtype=np.int64)
    chrom_starts = np.concatenate(([0], chrom_ends[:-1]))
    n_cells = len(data.obs_names)
    data.close()

    # convert fragments to insertions, batch by batch
    tasks = []
    batch_size = 2000
    for batch_id, row_start in enumerate(range(0, n_cells, batch_size)):
        row_end = min(row_start + batch_size, n_cells)
        tasks.append((savename, batch_id, row_start, row_end, chrom_names, chrom_starts, chrom_ends, tmpdir))
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes = min(n_cpu, len(tasks))) as pool:
        for _ in log.tqdm(pool.imap_unordered(_scprinter_frag2insertions, tasks), total = len(tasks), 
            desc = 'Converting fragments to insertions', calling_file = 'run_scprinter'):
            pass

    # collect temp files and write to the same dataset
    data = h5py.File(savename, 'r+')
    for chrom in chrom_names:
        if f'insertion_{chrom}' in data['obsm'].keys() and not force:
            log.log(f'Found existing insertion matrix for {chrom} in {savename}, skipping', calling_file = 'run_scprinter')
            continue
        matrices = []
        for batch_id in log.tqdm(range(len(tasks)), desc = f'Combining batches for {chrom}', calling_file = 'run_scprinter'):
            matrices.append(sparse.load_npz(f'{tmpdir}/{chrom}_batch_{batch_id:06d}.npz'))
        matrices = sparse.vstack(matrices, format = 'csr').tocsc()
        g = data['obsm'].create_group(f'insertion_{chrom}')
        g.attrs['encoding-type'] = 'csc_matrix'
        g.attrs['encoding-version'] = '0.1.0'
        g.attrs['shape'] = np.asarray(matrices.shape, dtype=np.int64)
        for field in ['data', 'indices', 'indptr']:
            g.create_dataset(field, data=getattr(matrices, field), compression='gzip')
        # data.obsm[f'insertion_{chrom}'] = sparse.csc_matrix(sparse.vstack(matrices, format = 'csr').tocsc())
        # writing using the snap rust backend is very slow, writing directly to h5py backend
        del matrices
        gc.collect()
    if 'genome' not in data['uns'].keys():
        ds = data['uns'].create_dataset('genome', data = genome.name.encode('utf-8'), dtype = h5py.string_dtype(encoding='utf-8'))
        ds.attrs['encoding-type'] = 'string'
        ds.attrs['encoding-version'] = '0.2.0'
    if 'unique_string' not in data['uns'].keys():
        prefix = os.path.basename(savename).replace('.h5ad','')
        ds = data['uns'].create_dataset('unique_string', data = prefix.encode('utf-8'), dtype = h5py.string_dtype(encoding='utf-8'))
        ds.attrs['encoding-type'] = 'string'
        ds.attrs['encoding-version'] = '0.2.0'
    data.close()
    return scp.load_printer(savename, genome = genome)

def run_scprinter(dataset, prefix, outdir, worker = 0, cell_type = ['cell_type'], embedding = ['X_umap'], seed = 19260817, force = False, savedir = None, **kwargs):
    # region: check input files and environment
    files = glob.glob(f'{proj.project_root}/raw/{dataset}/{prefix}.tsv*')
    if os.path.isdir(f'{proj.project_root}/raw/{dataset}/{prefix}'):
        files += glob.glob(f'{proj.project_root}/raw/{dataset}/{prefix}/*.tsv*')
    files = [f for f in files if not f.endswith('.tbi')] # remove index files
    files.sort()
    # require files to be gzipped tsv files
    for i, f in enumerate(files):
        if f.find('.tsv') == -1:
            log.error(f'scPrinter only supports TSV formatted fragment files as input, check data for {dataset}/{prefix}', calling_file = 'run_scprinter')
            raise RuntimeError()
        if not f.endswith('.gz') and not f.endswith('.bgz'):
            log.log(f'Gzipping fragment file {f} for scPrinter', calling_file = 'run_scprinter')
            os.system(f'bgzip -@ {n_cpu} {f}') # block gzip supports multithreading
            files[i] = f'{f}.gz'
    metadata = pd.read_table(f'{proj.project_root}/raw/{dataset}/{prefix}.metadata.txt', index_col = 0)
    test_row = pd.read_table(files[0], nrows = 1, header = None, comment = '#')
    if test_row.iloc[0,3] not in metadata.index:
        log.error(f'Barcode in fragment file {files[0]} does not match metadata for {dataset}/{prefix}', calling_file = 'run_scprinter')
        raise RuntimeError()

    log.log(f'Found {len(files)} fragment files for {dataset}/{prefix}', calling_file = 'run_scprinter')
    for f in files: log.log(f'    {f}', calling_file = 'run_scprinter')
    if len(files) == 0: files = glob.glob(f'{proj.project_root}/raw/{dataset}/{prefix}/*.tsv*')
    if len(files) == 0: 
        log.error(f'scPrinter only supports TSV formatted fragment files as input, check data for {dataset}/{prefix}', calling_file = 'run_scprinter')
    
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', None) is not None
    # endregion

    # preprocessing step: only CPU is needed
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
    import scprinter as scp
    import scanpy as sc
    import snapatac2 as snap
    import hdf5plugin # required to read h5ad files for scprinter

    out_prefix = prefix.replace('_fragments','')
    printer_file = f'{outdir}/{out_prefix}.scprinter.h5ad'
    peaks_file = f'{outdir}/{out_prefix}.scprinter.seq2print_peaks.bed'
    peaks_filtered = f'{outdir}/{out_prefix}.scprinter.filtered_peaks.bed'
    cv_file = f'{outdir}/{out_prefix}.scprinter.chromvar_peaks.bed'
    cv_matrix = f'{outdir}/{out_prefix}.scprinter.chromvar_matrix.h5ad'
    os.makedirs(outdir, exist_ok = True)

    seq2print_outdir = f'{outdir}/seq2print'
    tmpdir = f'{outdir}/temp'
    os.makedirs(seq2print_outdir, exist_ok=True)
    os.makedirs(tmpdir, exist_ok=True)

    if not os.path.isfile(printer_file) or not os.path.isfile(peaks_file) or not os.path.isfile(cv_file) or not os.path.isfile(cv_matrix) or force:
        if gpu: log.error('Preprocessing should be run on CPU, please specify worker = -1', calling_file = 'run_scprinter')

        log.log(f'Creating the scPrinter object at {printer_file}', calling_file = 'run_scprinter')
        # replacing the original scPrinter import_fragments which is very slow
        printer = _scprinter_import_data(
            path = files,
            barcodes = [None]*len(files),
            genome = scp.genome.hg38,
            savename = printer_file,
            sample_names = None,
            force = force,
        )

        log.log(f'Calling peaks for seq2PRINT {dataset}/{out_prefix}', calling_file = 'run_scprinter')
        if not os.path.isfile(peaks_file) or force:
            scp.pp.call_peaks(printer = printer, frag_file = files, cell_grouping = [None], group_names = ['all'], 
                preset = 'seq2PRINT', n_jobs = n_cpu, overwrite = not force)
            cleaned_peaks = pd.DataFrame(printer.uns['peak_calling']['all_cleaned'][:])
            cleaned_peaks.to_csv(peaks_file, sep = '\t', index = False, header = False)

        log.log(f'Calling peaks for chromVAR {dataset}/{out_prefix}', calling_file = 'run_scprinter')
        if not os.path.isfile(cv_file) or not os.path.isfile(peaks_filtered) or not os.path.isfile(cv_matrix) or force:
            if not os.path.isfile(cv_file) or force:
                scp.pp.call_peaks(printer = printer, frag_file = files, cell_grouping = [None], group_names = ['chromvar_all'], 
                    preset = 'chromvar', n_jobs = n_cpu, overwrite = not force)
                cleaned_peaks = pd.DataFrame(printer.uns['peak_calling']['chromvar_all_cleaned'][:])
                cleaned_peaks.to_csv(cv_file, sep = '\t', index = False, header = False)
            else: cleaned_peaks = pd.read_table(cv_file, header = None)

            if not os.path.isfile(cv_matrix) or force:
                cv_adata = scp.pp.make_peak_matrix(printer, regions = cv_file)
                # filter out peaks with zero counts across all cells
                cv_adata = cv_adata[:, cv_adata.X.count_nonzero(axis = 0) > 0]
                scp.chromvar.sample_bg_peaks(cv_adata, genome=scp.genome.hg38, method='chromvar', niterations=250)
                sc.write(cv_matrix, cv_adata)
            else: cv_adata = sc.read(cv_matrix)

            # filter peaks
            if not os.path.isfile(peaks_filtered) or force:
                coverage = np.array(cv_adata.X.sum(axis = 0)).flatten()
                filtered_peaks = cleaned_peaks.loc[coverage > 200, :]
                filtered_peaks.to_csv(peaks_filtered, sep = '\t', index = False, header = False)

    if not all(os.path.isfile(f'{seq2print_outdir}/{out_prefix}.config.fold{w}.json') for w in range(5)) or \
        not all(os.path.isfile(f'{seq2print_outdir}/{out_prefix}.lora_config.fold{w}.json') for w in range(5)) or force:

        if gpu: log.error('Preprocessing should be run on CPU, please specify worker = -1', calling_file = 'run_scprinter')

        log.log(f'Preparing seq2PRINT configuration files for {dataset}/{out_prefix}', calling_file = 'run_scprinter')
        grouping = metadata.loc[:, [cell_type[0]]].copy().reset_index(names = 'barcode').rename(columns = {cell_type[0]: 'group'})
        cell_grouping, group_names = scp.utils.df2cell_grouping(printer, grouping)
        embedding_df = embedding_df.loc[:, embedding_df.columns.str.contains(rf'{embedding[0]}_\d+')].copy()
        for w in range(5):
            if not os.path.isfile(f'{outdir}/{out_prefix}.config.fold{w}.json'):
                log.log(f'Configuring seq2PRINT for all cells, fold {w}', calling_file = 'run_scprinter')
                model_config = scp.tl.seq_model_config(printer, region_path = peaks_file,
                    cell_grouping = [printer.obs_names],
                    group_names = ['all'],
                    genome = printer.genome,
                    fold = w,
                    overwrite_bigwig = False,
                    model_name = f'{out_prefix}_all_cells',
                    config_save_path = f'{seq2print_outdir}/{out_prefix}.config.fold{w}.json'
                )

            if not os.path.isfile(f'{outdir}/{out_prefix}.lora_config.fold{w}.json'):
                log.log(f'Configuring seq2PRINT LoRA fine-tuning based on {cell_type[0]}', calling_file = 'run_scprinter')
                lora_config = scp.tl.seq_lora_model_config(
                    printer,
                    region_path = peaks_file,
                    cell_grouping = cell_grouping,
                    group_names = group_names,
                    embeddings = embedding_df,
                    genome = printer.genome,
                    pretrain_model = pretrained_model_path,
                    overwrite_barcode = False,
                    model_name = f'{out_prefix}_lora',
                    fold = w,
                    model_config = f'{seq2print_outdir}/{out_prefix}.config.fold{w}.json',
                    additional_lora_config = {'lr': 3e-5},
                    config_save_path = f'{seq2print_outdir}/{out_prefix}.lora_config.fold{w}.json'
                )

    if worker < 0:
        log.log(f'Preprocessing completed for {dataset}/{out_prefix}. Specify worker = 0 for chromVAR and worker > 0 for seq2PRINT', calling_file = 'run_scprinter')
        return

    # GPU setup
    import cupy as cp
    import cupyx as cpx
    import rmm
    from rmm.allocators.cupy import rmm_cupy_allocator
    cuda_visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if cuda_visible_devices is None:
        log.warn('CUDA_VISIBLE_DEVICES is not set by environment, initialisation may fail; consider using --gres:gpu:4 for exclusive node access', calling_file = 'run_scprinter')
    else:
        cuda_visible_devices = [int(x) for x in cuda_visible_devices.split(',')]
        log.log(f'Using GPU devices {cuda_visible_devices} for scPrinter / chromVAR', calling_file = 'run_scprinter')
    rmm.reinitialize(
        managed_memory=True, # Allows oversubscription
        pool_allocator=True, # default is False
        devices=[0]
    )
    cp.cuda.set_allocator(rmm_cupy_allocator)

    # load printer object
    printer = scp.load_printer(printer_file, genome = scp.genome.hg38)

    # run chromVAR on GPU
    if worker == 0:
        log.log(f'Running chromVAR on GPU for {dataset}/{out_prefix}', calling_file = 'run_scprinter')

        cv_cisbp = f'{outdir}/{out_prefix}.scprinter.chromvar_cisbp.h5ad'
        if os.path.isfile(cv_cisbp) and not force:
            log.log(f'ChromVAR cisbp motif matrix already exists for {dataset}/{out_prefix}, skipping', calling_file = 'run_scprinter')
            return

        cv_adata = sc.read(cv_matrix)
        if 'bg_freq' not in cv_adata.uns.keys():
            scp.chromvar.sample_bg_peaks(cv_adata, genome=scp.genome.hg38, method='chromvar', niterations=250)
        motif = scp.motifs.FigR_Human_Motifs(scp.genome.hg38,
            bg=list(cv_adata.uns['bg_freq']),
            n_jobs=100, # deliberately set to a higher number
            pvalue=5e-5, mode='motifmatchr')
        motif.prep_scanner(None, pvalue=5e-5)
        motif.chromvar_scan(cv_adata)

        chromvar = scp.chromvar.compute_deviations(cv_adata, chunk_size=50000, device='cuda')
        sc.write(cv_cisbp, chromvar)
        return

    # if worker > 0, each worker is a fold validation for seq2PRINT
    import json
    log.log(f'Temporary directory for seq2PRINT: {tmpdir}', calling_file = 'run_scprinter')

    # first run on all cells
    model_config = json.load(open(f'{seq2print_outdir}/{out_prefix}.config.fold{worker - 1}.json'))
    pretrained_model_path = f'{seq2print_outdir}/{model_config["savename"]}-pretrained.pt'
    if not os.path.isfile(pretrained_model_path) or force:
        log.log(f'Running seq2PRINT on GPU for {dataset}/{out_prefix} fold {worker - 1}', calling_file = 'run_scprinter')
        cmd = ['seq2print_train',
            '--config', f'{seq2print_outdir}/{out_prefix}.config.fold{worker - 1}.json',
            '--temp_dir', tmpdir,
            '--model_dir', seq2print_outdir,
            '--data_dir', outdir,
            '--run_id', 'pretrained',
            ]
        if not args.force: cmd.append('--resume')

        try: subprocess.run(cmd, check = True)
        except subprocess.CalledProcessError as e:
            log.error(f'seq2PRINT training failed for {dataset}/{out_prefix} fold {worker - 1}: {e}', calling_file = 'run_scprinter')
            raise e

    # this will generate a random name for the model run ID
    # scp.tl.launch_seq2print(model_config_path = f'{seq2print_outdir}/{out_prefix}.config.fold{worker - 1}.json',
    #     temp_dir = tmpdir, model_dir = seq2print_outdir, data_dir = outdir, gpus = cuda_visible_devices, verbose = True, launch = True)

    # then fine tune with cell type labels
    lora_config = json.load(open(f'{seq2print_outdir}/{out_prefix}.lora_config.fold{worker - 1}.json'))
    fine_tuned_model_path = f'{seq2print_outdir}/{lora_config["savename"]}-lora.pt'
    if not os.path.isfile(fine_tuned_model_path) or force:
        log.log(f'Configuring seq2PRINT LoRA fine-tuning for {dataset}/{out_prefix}, fold {worker - 1}', calling_file = 'run_scprinter')
        cmd = ['seq2print_train',
            '--config', f'{seq2print_outdir}/{out_prefix}.lora_config.fold{worker - 1}.json',
            '--temp_dir', tmpdir,
            '--model_dir', seq2print_outdir,
            '--data_dir', outdir,
            '--run_id', 'lora',
            ]
        if not args.force: cmd.append('--resume')

        try: subprocess.run(cmd, check = True)
        except subprocess.CalledProcessError as e:
            log.error(f'seq2PRINT fine-tuning failed for {dataset}/{out_prefix} fold {worker - 1}: {e}', calling_file = 'run_scprinter')
            raise e

    all_models = glob.glob(f'{seq2print_outdir}/*-lora.pt')
    if len(all_models) < 5:
        log.log(f'{len(all_models)} / 5 folds completed for seq2PRINT, waiting for other workers to finish', calling_file = 'run_scprinter')
    else:
        log.log('All folds completed for seq2PRINT, combining results', calling_file = 'run_scprinter')

    # combine into a transcription factor binding score adata
    log.log(f'Estimating TF binding scores for {dataset}/{out_prefix} using seq2PRINT', calling_file = 'run_scprinter')
    tfbs_file = f'{outdir}/{out_prefix}.scprinter.tfbs.h5ad'
    if not os.path.isfile(tfbs_file) or force:
        adata_tfbs = scp.tl.seq_tfbs_seq2print(
            seq_attr_count = None, seq_attr_footprint = None,
            genome = printer.genome, region_path = peaks_filtered,
            model_type = 'lora', model_path = all_models, 
            lora_config = f'{seq2print_outdir}/{out_prefix}.lora_config.fold0.json', # config is only used to search files, so using the first fold is sufficient
            group_names = group_names,
            verbose = True, launch = True, return_adata = True, save_key = f'{out_prefix}.scprinter.tfbs'
        )
        sc.write(tfbs_file, adata_tfbs)
# endregion

@log.profile
def main(args):
    if args.downsample_only:
        os.makedirs(os.path.dirname(args.downsample_only), exist_ok = True)
        if os.path.isfile(args.downsample_only) and not args.force: return
        downsample_h5ad(proj.to_pathname('raw', args.dataset, args.prefix), args.downsample_only, 
            group_by = args.cell_type[0] if len(args.cell_type) > 0 else None, downsample = args.downsample, seed = 19260817)
    
    cistopic_outdir = os.path.dirname(proj.to_pathname('atac_programmes_cistopic', args.dataset, args.prefix))
    scopen_outdir = os.path.dirname(proj.to_pathname('atac_programmes_scopen', args.dataset, args.prefix))
    scprinter_outdir = os.path.dirname(proj.to_pathname('atac_programmes_scprinter', args.dataset, args.prefix))
    if args.cistopic:
        run_cistopic(args.dataset, args.prefix, cistopic_outdir, n_components = args.cistopic_components, worker = args.worker, niter = args.niter,
            alpha = args.cistopic_alpha, eta = args.cistopic_eta, mallet = tool['mallet'], scenic_db = tool['scenic_db'],
            cell_type = args.cell_type, embedding = args.embedding, time_key = args.time_key, seed = 19260817, downsample = args.downsample,
            force = args.force, savedir = args.magma_out if args.magma else None, top = args.top)
    if args.scopen:
        run_scopen(args.dataset, args.prefix, scopen_outdir, n_components = args.scopen_components, worker = args.worker,
            cell_type = args.cell_type, embedding = args.embedding, time_key = args.time_key, seed = 19260817,
            force = args.force, savedir = args.magma_out if args.magma else None, top = args.top)

    if args.scprinter:
        run_scprinter(args.dataset, args.prefix, scprinter_outdir, worker = args.worker,
            cell_type = args.cell_type, embedding = args.embedding, time_key = args.time_key, seed = 19260817,
            force = args.force, savedir = args.magma_out if args.magma else None, top = args.top)
        
def add_cmd_args(parser):
    parser.add_argument('--cistopic', action = 'store_true', help = 'Run cistopic to identify gene programmes')
    parser.add_argument('--cistopic_components', type = int, nargs = '+', default = [5, 125, 5],
        help = 'Number of components to identify for cistopic (start, stop, step), default: 5 to 125 in steps of 5')
    parser.add_argument('--cistopic_alpha', type = float, default = 50, help = 'Alpha parameter for cistopic (default: 50)')
    parser.add_argument('--cistopic_eta', type = float, default = 0.1, help = 'Eta parameter for cistopic (default: 0.1)')

    parser.add_argument('--scopen', action = 'store_true', help = 'Run scOpen to identify gene programmes')
    parser.add_argument('--scopen_components', type = int, nargs = '+', default = [5, 125, 5],
        help = 'Number of components to identify for scOpen (start, stop, step), default: 5 to 125 in steps of 5')

    parser.add_argument('--scprinter', action = 'store_true', help = 'Run scPrinter to identify gene programmes')

    parser.add_argument('--cicero', action = 'store_true', help = 'Run Cicero to identify co-accessible peaks')

    parser.add_argument('--downsample_only', default = False, type = str,
        help = 'Specifying a file name here will only downsample cells without running any pipeline')
    
    parser.add_argument('--downsample', type = int, default = -1, 
        help = 'Downsample cells to this number for cistopic/scOpen (default: -1 = auto, specify 0 for no downsampling)')
    parser.add_argument('--niter', type = int, default = 100, help = 'Number of iterations for cistopic/scOpen (default: 100)')
    parser.add_argument('--cell_type', type = str, nargs = '*', default = ['cell_type'],
        help = '''Categorical factors in adata.obs that denote the cell type. 
        Only the first is used for Spectra decomposition and pseudotime regression plots.
        All factors are used for factor importance scoring
        (default: cell_type)''')
    parser.add_argument('--embedding', type = str, nargs = '*', default = ['X_umap', 'X_tsne'],
        help = 'Embedding representations in adata.obsm to use for factor embedding plots (default: X_umap, X_tsne)')
    parser.add_argument('--top', type = int, default = 3000, 
        help = 'Number of top peaks to use when binarising factors (default: 3000, set --top 0 to disable)')
    parser.add_argument('--time_key', type = str, nargs = '*', default = ['pseudotime', 'age', 'time'],
        help = 'Column names in adata.obs that denote time-related variables to use for pseudotime regression plots (default: pseudotime age time)')
    parser.add_argument('--magma', action = 'store_true', help = 'Format output for MAGMA GSEA')
    parser.add_argument('--magma_out', default = '../gene_score', help = 'Output directory for MAGMA formatted gene weights (default: ../gene_score)')
    parser.add_argument('-f','--force', action = 'store_true', help = 'Force overwrite')
    return parser

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description = 'Identify gene expression programmes from scRNA-seq data')
    parser.add_argument('dataset', type = str, help = 'Dataset name')
    parser.add_argument('prefix', type = str, help = 'Prefix for output files')
    parser.add_argument('--worker', type = int, default = 0, help = 'Worker ID for parallel processing (default: 0)')
    parser = add_cmd_args(parser)
    args = parser.parse_args()
    if len(args.cistopic_components) == 3: 
        args.cistopic_components = range(args.cistopic_components[0], args.cistopic_components[1]+1, args.cistopic_components[2])
    elif len(args.cistopic_components) == 1: args.cistopic_components = [args.cistopic_components[0]]
    else: log.error('Invalid format for --cistopic_components, please provide either a single integer or three integers for start, stop, step')
    if len(args.scopen_components) == 3:
        args.scopen_components = range(args.scopen_components[0], args.scopen_components[1]+1, args.scopen_components[2])
    elif len(args.scopen_components) == 1: args.scopen_components = [args.scopen_components[0]]
    else: log.error('Invalid format for --scopen_components, please provide either a single integer or three integers for start, stop, step')
    log.splash(args)
    main(args)