import os
import pandas as pd
import ast

current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file_path))

synerpair_vec_path = os.path.join(project_root, 'output', 'Phase2_Synerpair_Vec.csv')
enumerated_pairs_path = os.path.join(project_root, 'output', 'Phase2_Enumerated_pairs.csv')
file_kmeans_path = os.path.join(project_root, 'output', 'Phase2_file_Kmeans100.csv')
output_path = os.path.join(project_root, 'output', 'Phase2_Cluster_Synerpairs.csv')

synerpair_vec_df = pd.read_csv(synerpair_vec_path)
enumerated_pairs_df = pd.read_csv(enumerated_pairs_path)
file_kmeans_df = pd.read_csv(file_kmeans_path)

index_to_synerpair = dict(zip(enumerated_pairs_df['index'], enumerated_pairs_df['synerpair'].apply(ast.literal_eval)))

cluster_synerpairs = {}

for _, row in file_kmeans_df.iterrows():
    filename = row['Filename']
    cluster_label = row['Cluster Label']
    
    pair_vec = synerpair_vec_df[synerpair_vec_df['Filename'] == filename]['pairVec'].values[0]
    
    pair_vec = eval(pair_vec)

    valid_indexes = [idx for idx, val in enumerate(pair_vec) if val > 0]

    synerpairs = [index_to_synerpair[idx] for idx in valid_indexes]
    
    if cluster_label not in cluster_synerpairs:
        cluster_synerpairs[cluster_label] = set()
    
    cluster_synerpairs[cluster_label].update(synerpairs)

result_df = pd.DataFrame({
    'Cluster Label': cluster_synerpairs.keys(),
    'Synerpairs': [list(synerpairs) for synerpairs in cluster_synerpairs.values()]
})

result_df = result_df.sort_values('Cluster Label')

result_df.to_csv(output_path, index=False)

print("Cluster synerpairs have been successfully saved to Phase2_Cluster_Synerpairs.csv")
