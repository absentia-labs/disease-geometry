import argparse
import json
import os
import numpy as np
import pandas as pd
from cellxgene_ontology_guide.ontology_parser import OntologyParser
from tqdm import tqdm

# Produce an estimate of dataset size and produce train test donor split including staging experiments:

# Developer framework start scaffolding in a notebook, (add notebooks to git-ignore), then if general idea, we can use an LM, finally move to script
parser = argparse.ArgumentParser()
parser.add_argument("--metadata-path", default="/media/lleger/LaCie1/cellxgene_metadata_shards/")
parser.add_argument("--min-donor-counts", type=int, default=15)
args = parser.parse_args()

metadata = []

data_path = args.metadata_path
dataframes = os.listdir(data_path)

for filename in tqdm(dataframes):
    df = pd.read_pickle(data_path + filename)
    metadata.append(df)

metadata = pd.concat(metadata) # concat on the fly takes more than 30mins, but memory usage is better

print(metadata.shape)
print(metadata['is_primary_data'].sum())
metadata_primary = metadata[metadata['is_primary_data']].copy(); del metadata

print(metadata_primary['donor_id'].nunique(), metadata_primary['observation_joinid'].nunique())
metadata_primary.sample()
print("unique donors", (metadata_primary.dataset_id + " " + metadata_primary.donor_id).nunique())
print("unique tissue samples", (metadata_primary.dataset_id + " " + metadata_primary.donor_id + " " + metadata_primary.assay + " " + metadata_primary.tissue).nunique())
print("unique cell samples", (metadata_primary.dataset_id + " " + metadata_primary.donor_id + " "
                              + metadata_primary.assay + " " + metadata_primary.tissue + " " + metadata_primary.cell_type).nunique())
print(metadata_primary.columns.tolist())

# select vocabulary
phenotypes = ['development_stage', 'cell_type' ,'disease', 'assay', 'tissue', 'sex']
sample_size = 50_000
n_donors = args.min_donor_counts
polygene_vocabulary = {}
for phen in phenotypes:
    vc = metadata_primary.value_counts([phen, 'donor_id']).reset_index(name='n')
    vc[phen] = vc[phen].str.split(' || ', regex=False)
    counts = (vc.explode(phen).groupby(phen).agg(n_cells=('n', 'sum'), n_donors=('donor_id', 'nunique')).sort_values('n_cells', ascending=False))
    print(phen)
    print(len(counts.index.tolist()), "categories before filtering rare")
    print("atleast", n_donors, "donors:", (counts['n_donors'] > n_donors).sum())
    print("atleast", sample_size, "cells:", (counts['n_cells'] > sample_size).sum())

    polygene_vocabulary[phen] = list(set(counts[counts['n_donors'] > n_donors].index.tolist()) - {"unknown"})
    print(len(polygene_vocabulary[phen]), f"{phen} categories", "\n")

json.dump(polygene_vocabulary, open("polygene_vocabulary.json", "w"))


def in_vocabulary(s, vocab):
    ok = {x for x in s.unique()
          if vocab.issuperset(set(x.split(' || ')) - {"unknown"})}
    return s.isin(ok)

filtered = metadata_primary[np.logical_and.reduce([in_vocabulary(metadata_primary[p],
                                                                  set(polygene_vocabulary[p])) for p in phenotypes])]

filtered.shape
ONTOLOGY_CATEGORY = {"cell_type": "CL", "tissue": "UBERON", "disease": "MONDO"}

# to include a maximum number of cells, we need to systematically coarse grain rare labels and resolve the ontology hierarchy, separate ambiguous labels
def standard_category_ontology_hierarchy(df, category):

    ontology_parser = OntologyParser() # helper class to parse names and get hierarchy

    counts = df[category + "_ontology_term_id"].value_counts()
    label_map = {ontology_parser.get_term_label(i): d for d, i in df[[category, f"{category}_ontology_term_id"]].drop_duplicates().values if ' || ' not in i} # small hic
    observed = pd.Series(counts.index.tolist()).str.split(' || ', regex=False).explode().unique()
    hierarchy, mistmatch = {}, []
    for term_id in tqdm(observed, desc=category):
        if ontology_parser.is_term_deprecated(term_id):
            mistmatch.append(term_id); term_id = ontology_parser.get_term_replacement(term_id)

        ancestors = ontology_parser.get_term_ancestors(term_id)
        ordered = sorted(ancestors, key=lambda a: (-len(ontology_parser.get_term_ancestors(a)), a))
        hierarchy[label_map[ontology_parser.get_term_label(term_id)]] = [label_map.get(ontology_parser.get_term_label(a), ontology_parser.get_term_label(a))  for a in ordered]

    print(len(mistmatch), "replacement") if len(mistmatch) > 0 else None
    hierarchy = pd.DataFrame(hierarchy.items(), columns=['disease', 'ancestors'])
    #hierarchy.to_csv(f'{category}_hierarchy.csv')
    return hierarchy

coarse_ontology_map = {}
for category in ONTOLOGY_CATEGORY:
    hierarchy = standard_category_ontology_hierarchy(filtered, category)
    leafs = set(hierarchy['disease'])
    coarse_ontology_map[category] = {}
    for child, ancestors in zip(hierarchy['disease'], hierarchy['ancestors']):
        for parent in ancestors:
            if parent in leafs: coarse_ontology_map[category].setdefault(parent, []).append(child)

json.dump(coarse_ontology_map, open("coarse_ontology_map.json", "w"))
