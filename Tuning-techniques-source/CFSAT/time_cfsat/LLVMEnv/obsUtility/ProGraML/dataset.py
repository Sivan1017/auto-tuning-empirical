import os, sys
import pandas as pd
import torch
from torch_geometric.data import Dataset, Data, DataLoader

current_file_path = os.path.abspath(__file__)
sys_root = os.path.dirname(current_file_path)
sys.path.append(sys_root)

from programl2pyg import GetProGraMLpyg

class CustomDataset(Dataset):
    def __init__(self, root_dir, vocab_path, csv_path = None, mode=0):
        self.root_dir = root_dir
        self.vocab_path = vocab_path
        self.csv_path = csv_path
        self.mode = mode
        self.files = []
        self.feature_data = None
        if csv_path is not None:
            self.feature_data = pd.read_csv(csv_path)
        
        for dirpath, _, filenames in os.walk(root_dir):
            for filename in filenames:
                if filename.endswith('.ll'):
                    self.files.append(os.path.join(dirpath, filename))
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        file_path = self.files[idx]
        file_name = os.path.basename(file_path)
        
        with open(file_path, 'r') as file:
            file_content = file.read()
        
        pyg_graph = GetProGraMLpyg(file_content, self.vocab_path, mode=self.mode)
        
        if self.feature_data is not None:
            feature_vector = self.feature_data[self.feature_data['Filename'] == file_name]['Set Vector'].values[0]
            feature_vector = torch.tensor(eval(feature_vector), dtype=torch.float)
            
            data = Data(
                x=pyg_graph.x,
                edge_index=pyg_graph.edge_index,
                y=feature_vector,
                type=pyg_graph.type, 
                function=pyg_graph.function,
                block=pyg_graph.block,
                flow=pyg_graph.flow,
                position=pyg_graph.position
            )
        else:
            data = Data(
                x=pyg_graph.x,
                edge_index=pyg_graph.edge_index,
                type=pyg_graph.type, 
                function=pyg_graph.function,
                block=pyg_graph.block,
                flow=pyg_graph.flow,
                position=pyg_graph.position
            )
        
        return data
    
    def save(self, save_path):
        dataset = [self[i] for i in range(len(self))]
        
        torch.save(dataset, save_path)

    @staticmethod
    def load(save_path):
        dataset = torch.load(save_path)
        return dataset


class IndexCustomDataset(Dataset):
    def __init__(self, root_dir, vocab_path, timeout=3600, exclude_names=None):
        self.root_dir = root_dir
        self.vocab_path = vocab_path
        self.timeout = timeout
        exclude = set(exclude_names) if exclude_names else set()
        self.files = []

        for dirpath, _, filenames in os.walk(root_dir):
            for filename in filenames:
                if filename.endswith('.ll') and filename not in exclude:
                    self.files.append(os.path.join(dirpath, filename))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        file_name = os.path.basename(file_path)

        with open(file_path, 'r') as file:
            file_content = file.read()

        pyg_graph = GetProGraMLpyg(file_content, self.vocab_path, mode=1, timeout=self.timeout)
        
        data = Data(
            x=pyg_graph.x,
            edge_index=pyg_graph.edge_index,
            type=pyg_graph.type, 
            function=pyg_graph.function,
            block=pyg_graph.block,
            flow=pyg_graph.flow,
            position=pyg_graph.position
        )
        
        return data
    
    def save(self, save_path):
        dataset = {}
        for i in range(len(self)):
            file_name = os.path.basename(self.files[i])
            dataset[file_name] = self[i]
        
        torch.save(dataset, save_path)

    @staticmethod
    def load(save_path):
        dataset = torch.load(save_path)
        return dataset
    
    @staticmethod
    def get_by_index(dataset, index):
        return dataset.get(index, None)
