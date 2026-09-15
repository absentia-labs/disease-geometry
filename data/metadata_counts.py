import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
from cellxgene_ontology_guide.ontology_parser import OntologyParser
from cellxgene_ontology_guide.curated_ontology_term_lists import CuratedOntologyTermList, get_curated_ontology_term_list
from tqdm import tqdm

# Produce an estimate of dataset size and produce train test donor split including staging experiments:
parser = argparse.ArgumentParser()
parser.add_argument("--metadata-path", default="/media/lleger/LaCie1/cellxgene_metadata_shards/")
parser.add_argument("--train-test-split", type=float, default=0.7)
args = parser.parse_args()

sys.stdout = open("metadata_counts.txt", "w", buffering=1)

metadata = []

data_path = args.metadata_path
dataframes = os.listdir(data_path)

for filename in tqdm(dataframes):
    df = pd.read_pickle(data_path + filename)
    metadata.append(df)

metadata = pd.concat(metadata) # concat on the fly takes more than 30mins, but memory usage is better
metadata_primary = metadata[metadata['is_primary_data']].copy(); del metadata

phenotypes = ['development_stage', 'cell_type' ,'disease', 'assay', 'tissue', 'sex']
polygene_vocabulary = json.load(open("polygene_vocabulary.json"))
def in_vocabulary(s, vocab):
    ok = {x for x in s.unique()
          if vocab.issuperset(set(x.split(' || ')) - {"unknown"})}
    return s.isin(ok)
filtered = metadata_primary[np.logical_and.reduce([in_vocabulary(metadata_primary[p], set(polygene_vocabulary[p])) for p in phenotypes])].copy()

print(filtered.shape)


study_data = pd.read_pickle('study_metadata.pkl')
print(study_data.sample())
print("N datasets:", len(study_data))
print("N cells:", study_data.dataset_total_cell_count.sum())

print("N datasets atleast 10k cells:", len(study_data[study_data.dataset_total_cell_count > int(1e4)]))
print("N datasets atleast 10k cells:", study_data[study_data.dataset_total_cell_count > int(1e4)]['dataset_total_cell_count'].sum())

print("N primary/unique cells:", metadata_primary.shape[0])
print("suspension type distribution:")
print(metadata_primary['suspension_type'].value_counts().reset_index()) # include as phenotype maybe

phenotypes = ['development_stage', 'cell_type' ,'disease', 'assay', 'tissue', 'sex']
print("number of labels per phenotype:")
for phenotype in phenotypes: # disease gets exploded because of comorbidities
    print("\t"+phenotype+":", metadata_primary[phenotype].nunique() if phenotype != "disease" else metadata_primary['disease'].value_counts().index.to_series().str.split(" || ", regex=False).explode().nunique())

print("N final cells:", filtered.shape[0], " - filtered rare labels (included in vocabulary with atleast 15 donors):")
print("number of labels per phenotype:")
for phenotype in phenotypes:
    print("\t"+phenotype+":", filtered[phenotype].nunique() if phenotype != "disease" else filtered['disease'].value_counts().index.to_series().str.split(" || ", regex=False).explode().nunique())
print("filtering vocabulary produced with: vocabulary_selector.py")

covariates = ["cell_type", "tissue", "sex", "disease", "assay"]

filtered['covariates'] = filtered[covariates[0]].astype(str).str.cat(
    filtered[covariates[1:]].astype(str), sep=" & "
)
filtered['donor_key'] = filtered['dataset_id'].astype(str).str.cat(
    filtered['donor_id'].astype(str), sep=" & "
)

metadata_primary['donor_key'] = metadata_primary['dataset_id'].astype(str).str.cat(
    metadata_primary['donor_id'].astype(str), sep=" & "
)

print('N donors pre-filtering:', metadata_primary['donor_key'].nunique())
print('N donors:', filtered['donor_key'].nunique())

counts = filtered.groupby(["covariates", "donor_key"], observed=True).size()
donor_covariates = counts.groupby(level=0).agg(lambda s: s.droplevel(0).to_dict()).rename("donor_counts").reset_index()

donor_covariates.to_pickle("donor_covariates.pkl")

# Example of train-test split that is randomized per model seed
# Perform a donor wise covariate split for the train - test
np.random.seed(0)
train_test_split = args.train_test_split
assignment = {}

for donors in donor_covariates['donor_counts'].sort_values(key=lambda s: s.map(lambda d: sum(d.values())), ascending=False):
    total, train = sum(donors.values()), sum(n for d, n in donors.items() if assignment.get(d) == 'train')
    for d, n in donors.items(): #sorted(donors.items(), key=lambda t: -t[1]):
        if d not in assignment:
            assignment[d] = 'train' if (len(donors) == 1 and np.random.rand() < train_test_split) or (len(donors) > 1 and train < train_test_split * total) else 'test'
            train += n * (assignment[d] == 'train')

train_donors = [d for d, s in assignment.items() if s == 'train']
n_train = filtered['donor_key'].isin(train_donors).sum()
print(f"train split number of cells: {n_train} ({n_train / len(filtered):.1%})")
print(f"train split number of donors:", len(train_donors)/filtered['donor_key'].nunique())

filtered['split'] = np.where(filtered['donor_key'].isin(train_donors), 'train', 'test')
per_disease = (
    filtered.groupby(['disease', 'split'], observed=True)
    .agg(n_donors=('donor_key', 'nunique'), n_cells=('donor_key', 'size'))
    .apply(tuple, axis=1)
    .unstack('split')
    .reindex(columns=['train', 'test'])
)
per_disease.reset_index().sort_values(
    by="train",
    key=lambda s: s.map(lambda t: t[1] if isinstance(t, tuple) else -1),
    ascending=False,
).head(5)

op = OntologyParser()
tg = get_curated_ontology_term_list(CuratedOntologyTermList.TISSUE_GENERAL)
ids = filtered['tissue_ontology_term_id'].unique()
m = {k: (op.get_term_label(v[0]) if v else 'unknown') for k, v in op.map_high_level_terms(list(ids), tg).items()}
filtered['tissue_gene ral'] = filtered['tissue_ontology_term_id'].map(m).fillna('unknown')

def relabel(series, fn):
    codes, uniques = pd.factorize(series)
    labels, inverse = np.unique([fn(u) for u in uniques], return_inverse=True)
    return pd.Categorical.from_codes(np.where(codes < 0, -1, inverse[codes]), labels)

def build_overview(df, train_donors, phenotype='disease', column='tissue_general', donor_key='donor_key', path=None):
    title = lambda s: ' '.join(w.capitalize() for w in str(s).split('||')[0].strip().split())
    frame = pd.DataFrame({'row': relabel(df[phenotype], title), 'col': relabel(df[column], lambda s: str(s).capitalize()),
                          'donor': np.asarray(df[donor_key]), 'all': 'Total',
                          'split': np.where(df[donor_key].isin(set(train_donors)), 'train', 'test')})
    def split_counts(keys, how):
        g = frame.groupby(keys + ['split'], observed=True)['donor'].agg(how).unstack('split').reindex(columns=['train', 'test'], fill_value=0).fillna(0).astype(int)
        return g['train'], g['test']
    def cell_block(a, b):
        train, test = split_counts([a, b], 'size')
        return pd.Series(list(zip(train + test, train, test)), index=train.index).unstack(b)
    cells_train, cells_test = split_counts(['row'], 'size'); donors_train, donors_test = split_counts(['row'], 'nunique')
    total_column = pd.Series(list(zip(cells_train + cells_test, donors_train + donors_test, cells_train, cells_test, donors_train, donors_test)), index=cells_train.index)
    grand_cells_train, grand_cells_test = split_counts(['all'], 'size'); grand_donors_train, grand_donors_test = split_counts(['all'], 'nunique')
    grand = pd.Series(list(zip(grand_cells_train + grand_cells_test, grand_donors_train + grand_donors_test, grand_cells_train, grand_cells_test, grand_donors_train, grand_donors_test)), index=grand_cells_train.index)
    table = pd.concat([cell_block('row', 'col'), cell_block('all', 'col')])
    table['Total'] = pd.concat([total_column, grand])
    table = table.apply(lambda s: s.map(lambda t: t if isinstance(t, tuple) else (0,) * (6 if s.name == 'Total' else 3)))
    table.index.name, table.columns.name = phenotype, column
    if path: table.to_pickle(path)
    return table
build_overview(filtered, train_donors, column='tissue_general', path='overview_tissue.pkl')
build_overview(filtered, train_donors, column='cell_type', path='overview_cell_type.pkl')

FIELDS = ['Cells', 'Donors', 'Train cells', 'Test cells', 'Train donors', 'Test donors']
DISPLAY = ['Cells', 'Train cells', 'Test cells', 'Donors', 'Train donors', 'Test donors']

plt.rcParams.update({
    "font.sans-serif":  ["Liberation Sans"],
})

def plot_overview(table, n_rows=30, n_columns=5, stats=DISPLAY, size_bins=(1e4, 1e5, 5e5), sizes=(100, 300, 600, 1000),
                  palette='Paired', fontsize=12, col_unit='tissues', save_path=None, dpi=100, lw=1):

    grid = table.drop(index='Total', columns='Total')
    if "unknown".capitalize() in grid.columns.tolist(): grid.drop("unknown".capitalize(), inplace=True, axis=1)
    cells = grid.apply(lambda s: s.map(lambda t: t[0]))
    side = pd.DataFrame(list(table.loc[grid.index, 'Total']), index=grid.index, columns=FIELDS)
    grand = dict(zip(FIELDS, table.loc['Total', 'Total']))

    top_rows = set(side['Cells'].nlargest(n_rows).index)
    top_columns = set(pd.Series([t[0] for t in table.loc['Total', grid.columns]], grid.columns).nlargest(n_columns).index)
    n_other_rows, n_other_columns = len(grid.index) - len(top_rows), len(grid.columns) - len(top_columns)
    row_key = [r if r in top_rows else 'Other' for r in grid.index]
    column_key = [c if c in top_columns else 'Other' for c in grid.columns]
    counts = cells.set_axis(row_key).set_axis(column_key, axis=1).groupby(level=0).sum().T.groupby(level=0).sum().T
    side = side.set_axis(row_key).groupby(level=0).sum()
    rows, cols = sorted(side.index, reverse=True), sorted(counts.columns)
    for value in ['Normal', 'Other']:
        if value in rows: rows.insert(0, rows.pop(rows.index(value)))
    if 'Other' in cols: cols.append(cols.pop(cols.index('Other')))
    counts, side, sizes = counts.reindex(index=rows, columns=cols).fillna(0), side.reindex(rows), np.asarray(sizes)

    color = dict(zip(rows, sns.color_palette(palette, len(rows))))
    bubbles = counts.stack(); bubbles = bubbles[bubbles > 0]
    spacing = 1.3
    fig, ax = plt.subplots(figsize=(spacing * len(cols) + 1.75 * len(stats) + 3.5, .5 * len(rows) + 1), dpi=dpi)

    ax.scatter([cols.index(c) for _, c in bubbles.index], [rows.index(r) for r, _ in bubbles.index],
               s=sizes[np.digitize(bubbles.values, size_bins)], c=[color[r] for r, _ in bubbles.index], edgecolors='k', linewidth=lw, alpha=1)
    for size, label in zip(sizes, [f'<{b / 1e3:g}k' for b in size_bins] + [f'>{size_bins[-1] / 1e3:g}k']):
        ax.scatter([], [], s=size, c='k', alpha=.8, label=label)
    x0 = len(cols) - 0.25
    for i, name in enumerate(stats):
        x = x0 + i * spacing
        ax.text(x, len(rows) - .35, name, ha='left', va='bottom', fontweight='bold', fontsize=fontsize)
        for y, value in enumerate(side[name]): ax.text(x, y, f'{int(value):,}', ha='left', va='center', fontsize=fontsize)
        ax.text(x, -1.5, f'{grand[name]:,}', ha='left', va='center', fontweight='bold', fontsize=fontsize)
    if stats: ax.text(x0-0.5, -1.5, 'Total', ha='right', va='center', fontweight='bold', fontsize=fontsize)
    ax.set_xlim(-.6, (x0 + (len(stats) - 1) * spacing + .6) if stats else len(cols) - .4); ax.set_ylim(-2.2, len(rows) + .3)
    #.replace
    ax.set_yticks(range(len(rows)), [f'{n_other_rows}+ diseases' if v == 'Other' else v for v in rows])
    ax.set_xticks(range(len(cols)), [f'{n_other_columns}+ {col_unit}' if v == 'Other' else v for v in cols], rotation=30, ha='right')
    ax.tick_params(labelsize=fontsize)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.5); ax.spines['left'].set_bounds(-.5, len(rows) - .5)
    ax.spines['bottom'].set_linewidth(1.5); ax.spines['bottom'].set_bounds(-.6, len(cols) - .5)
    ax.legend(title='Number of\ncells', bbox_to_anchor=(1.005, .02), loc='lower left', frameon=False,
              fontsize=fontsize, title_fontsize=fontsize, labelspacing=1, borderpad=.5)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=300, transparent=True, )#bbox_inches='tight')
    plt.show()

palette = ["#6944A3", "#4779BD", "#32BDB5", "#68BF73", "#B8D936", "#F1C52F", "#FF7A38", "#FF5B59", "#ED3D91", "#C63A91"]

plot_overview(pd.read_pickle('overview_tissue.pkl'), col_unit='Tissues',  n_rows=30, n_columns=6, dpi=300, palette=palette, save_path="overview.svg", fontsize=18,
               stats=['Cells', 'Donors'], lw=0)


#plot_overview(pd.read_pickle('overview_tissue.pkl'), col_unit='Tissues',  n_rows=50, n_columns=10, dpi=600, palette=palette, save_path="cxg_tissue_overview_appendix.png", fontsize=18,
#               stats=['Cells', 'Train cells', 'Test cells', 'Donors', 'Train donors', 'Test donors'], lw=0)
#plot_overview(pd.read_pickle('overview_cell_type.pkl'), col_unit='Cell types',  n_rows=50, n_columns=10, dpi=600, palette=palette, save_path="cxg_cell_type_overview_appendix.png", fontsize=18,
#               stats=['Cells', 'Train cells', 'Test cells', 'Donors', 'Train donors', 'Test donors'], lw=0)

UNKNOWN = {'unknown', 'na', 'n/a', 'nan', 'none', 'not applicable', ''}
def build_study_table(df, train_donors, study_data=None, age_map='age_map.json', donor_key='donor_key',
                      keys=('disease', 'tissue_general', 'assay'), quantiles=(.05, .95), path=None):
    ages = json.load(open(age_map)) if isinstance(age_map, str) else age_map
    ages = {k.strip().lower(): v for k, v in ages.items() if v is not None}
    keys, train_donors = list(keys), set(train_donors)
    clean = lambda s: s.astype(str).str.strip().str.lower().where(lambda x: ~x.isin(UNKNOWN))
    donors = df.groupby(donor_key, observed=True).agg(stage=('development_stage', 'first'), sex=('sex', 'first'))
    donors = donors.assign(age=clean(donors['stage']).map(ages).astype(float), sex=clean(donors['sex']),
                           train=donors.index.isin(train_donors)).drop(columns='stage')
    per_donor = df.groupby(keys + [donor_key], observed=True).size().rename('cells').reset_index().join(donors, on=donor_key)
    per_donor['dataset_id'] = per_donor[donor_key].astype(str).str.split(' & ', regex=False).str[0]
    for key in keys:
        per_donor[key] = per_donor[key].astype(str).str.split('||', regex=False).apply(lambda parts: [p.strip() for p in parts])
        per_donor = per_donor.explode(key)
    per_donor = per_donor.groupby(['dataset_id'] + keys + [donor_key], observed=True).agg(
        cells=('cells', 'sum'), age=('age', 'first'), sex=('sex', 'first'), train=('train', 'first')).reset_index()

    def summarise(group):
        age, sex = group['age'].dropna(), group['sex'].dropna()
        span = f'{age.quantile(quantiles[0]):.0f}–{age.quantile(quantiles[1]):.0f}' if len(age) else 'n.d.'
        unknown_age, unknown_sex = 1 - len(age) / len(group), 1 - len(sex) / len(group)
        female = f'{sex.eq("female").mean():.0%}F' if len(sex) else 'n.d.'
        return pd.Series({'n_cells': group['cells'].sum(), 'n_donors': len(group),
                          'age_sex': f"{span}{f' ({unknown_age:.0%}U)' if unknown_age else ''}, "
                                     f"{female}{f', {unknown_sex:.0%}U' if unknown_sex else ''}",
                          'split': f"{int(group['train'].sum())}/{int((~group['train']).sum())}"})

    table = per_donor.groupby(['dataset_id'] + keys, observed=True)[['cells', 'age', 'sex', 'train']].apply(summarise).reset_index()
    if study_data is not None:
        table = table.merge(study_data[['dataset_id', 'collection_doi']].drop_duplicates('dataset_id'), how='left', on='dataset_id')
    columns = ['dataset_id'] + (['collection_doi'] if study_data is not None else []) + keys + ['n_cells', 'n_donors', 'age_sex', 'split']
    table = table[columns].sort_values(['dataset_id', 'n_cells'], ascending=[True, False], ignore_index=True)
    if path: table.to_pickle(path) if path.endswith('.pkl') else table.to_csv(path, index=False)
    return table

table = build_study_table(filtered, train_donors, study_data=pd.read_pickle('study_metadata.pkl'),)

table.sort_values("dataset_id").to_csv('dataset_provenance.csv')
