import os
import pandas as pd

current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file_path))

input = os.path.join(project_root, 'output', 'Phase1_SynerPairLists.csv')
output = os.path.join(project_root, 'output', 'Phase1_Filtered_SynerPairLists.csv')

df = pd.read_csv(input)

df = df[df['Synerpairlist'].apply(lambda x: x != '[]')]

df.to_csv(output, index=False)

print("Rows with empty lists have been successfully removed and saved to Phase1_Filtered_SynerPairLists.csv")
