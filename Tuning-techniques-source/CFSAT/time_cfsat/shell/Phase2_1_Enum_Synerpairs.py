import os
import csv
import ast
import sys


csv.field_size_limit(sys.maxsize)
current_file_path = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file_path))

input_path = os.path.join(project_root, 'output', 'Phase1_Filtered_SynerPairLists.csv')
output_path = os.path.join(project_root, 'output', 'Phase2_Enumerated_pairs.csv')

with open(input_path, mode='r', encoding='utf-8') as file:
    reader = csv.DictReader(file)
    
    with open(output_path, mode='w', encoding='utf-8', newline='') as outfile:
        writer = csv.writer(outfile)
        
        writer.writerow(['index', 'synerpair'])
        
        index_counter = 0
        seen_elements = set()
        for row in reader:
            value_str = row['Synerpairlist']
            value_list = ast.literal_eval(value_str)
            
            for element in value_list:
                if element not in seen_elements:
                    writer.writerow([index_counter, element])
                    seen_elements.add(element)
                    index_counter += 1

print("Enumeration completed and saved to Phase2_Enumerated_pairs.csv")
