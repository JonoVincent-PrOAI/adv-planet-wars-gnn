import sys
if not "../" in sys.path:
    sys.path.append('../')
if not "./" in sys.path:
    sys.path.append('./')


import torch
import torch.nn as nn 
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool, GATv2Conv, ResGatedGraphConv
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
import torch.optim as optim
from torch_geometric.nn.norm import MeanSubtractionNorm
from torch_geometric.nn import Sequential as PyGSequential
from config_files.arguments import adversarial_classifier_args
import os
import numpy as np
import json
import wandb
cursed_files = ['.DS_Store']

class Adversarial_Detection_Dataset(Dataset):
    
    def __init__(self, dir_name : str, dir_list = None, dataset_size : int = 1000, seed:int = None):

        self.dir_name = dir_name

        if dir_list == None:
            print('check')
            dir_list = os.listdir(os.fsencode(dir_name))
        print(dir_list)
        self.dir_list = []
        for dir in dir_list:
            dir_path = os.fsencode(self.dir_name + '/' + os.fsdecode(dir))
            self.dir_list.append(dir_path)

        self.dataset_size = dataset_size

        self.dataset  = self.construct_dataset()
        self.dataset_size = len(self.dataset)

        print(len(self.dataset))

    def __len__(self):
        return(len(self.dataset))

    def construct_dataset(self):
        size_per_dir = int(self.dataset_size / len(self.dir_list)) if len(self.dir_list) > 0 else self.dataset_size
        dataset = []
        
        for dir in self.dir_list:
            name = os.fsdecode(dir).split('/')[-1]
            if name not in cursed_files:
                file_path = os.path.join(os.fsdecode(dir), "games.pt")
                if os.path.exists(file_path):
                    game_data = torch.load(file_path, weights_only=False)
                    obs = []
                    labels = []
                    
                    for trajectory in game_data['obs']:
                        obs.extend(trajectory)
                    for label in game_data['labels']: 
                        labels.extend(label)

                    num_samples = min(size_per_dir, len(obs))
                    if num_samples > 0:
                        indices = np.random.choice(len(obs), size=num_samples, replace=False)
                        for idx in indices:
                            graph = obs[idx]
                            graph.y = torch.tensor(labels[idx], dtype=torch.float)
                            dataset.append(graph)

        return dataset
    
    def __getitem__(self, index):
        return (self.dataset[index])

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

def layer_init_gat(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.lin_l.weight, std)
    torch.nn.init.constant_(layer.lin_l.bias, bias_const)
    torch.nn.init.orthogonal_(layer.lin_r.weight, std)
    torch.nn.init.constant_(layer.lin_r.bias, bias_const)
    if layer.lin_edge is not None:
        torch.nn.init.orthogonal_(layer.lin_edge.weight, std)
        # torch.nn.init.constant_(layer.lin_edge.bias, bias_const) # PyG GATv2Conv does not have bias in edge linear layer
    torch.nn.init.constant_(layer.bias, bias_const)
    torch.nn.init.orthogonal_(layer.att, std)
    return layer

class Adversarial_Detection_Model(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.global_pool = global_mean_pool
        self.hidden_dim = hidden_dim
        self.node_feature_dim = args.node_feature_dim

        self.attention_head = PyGSequential('x, edge_index, edge_attr, batch', [
            (GATv2Conv(self.node_feature_dim, self.hidden_dim // 4, heads=4, concat=True, edge_dim=5, add_self_loops=False), 'x, edge_index, edge_attr -> x'),
            (MeanSubtractionNorm(), 'x, batch -> x'),
            nn.ReLU(),
            (GATv2Conv(self.hidden_dim, self.hidden_dim // 4, heads=4, concat=True, edge_dim=5, add_self_loops=False), 'x, edge_index, edge_attr -> x'),
            nn.ReLU(),
        ])

        self.apply(self._init_weights)

        self.classifier = nn.Sequential(
            layer_init(nn.Linear(self.hidden_dim, self.hidden_dim)),
            nn.ReLU(),
            layer_init(nn.Linear(self.hidden_dim, 1), std=1.0),
        )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.orthogonal_(m.weight, std=1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x, edge_index, edge_attr, batch=None, batch_size=None):
        h = self.attention_head(x, edge_index, edge_attr, batch)

        # Global features
        if batch is None:
            # Single graph case
            global_features = torch.mean(h, dim=0, keepdim=True)
        else:
            # Batch case
            global_features = self.global_pool(h, batch, batch_size)

        value = self.classifier(global_features)

        return value
    

if __name__ == "__main__":

    args = adversarial_classifier_args()

    train_set_size = int(args.dataset_size * args.train_split)
    test_set_size = args.dataset_size - train_set_size

    train_dataset = Adversarial_Detection_Dataset(dir_name=args.train_dir, dataset_size=train_set_size)
    test_dataset = Adversarial_Detection_Dataset(dir_name=args.test_dir, dataset_size=test_set_size)
    
    train_loader = DataLoader(train_dataset, batch_size = args.batch_size, shuffle=True, num_workers = args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size = args.batch_size, shuffle=True, num_workers = args.num_workers)

    model = Adversarial_Detection_Model(args.hidden_dim)
    if args.optimizer == "muon":
        from heavyball import ForeachMuon
        optimizer = ForeachMuon(model.parameters(), lr=args.learning_rate, eps=1e-4, betas=(0.9, 0.99))
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    
    if args.model_weights != None:
        state_dict = torch.load(args.model_weights, map_location=torch.device(args.device), weights_only=False)
        model.load_state_dict(state_dict['model_state_dict'])
    
    loss_fn = nn.BCEWithLogitsLoss()

    if args.track:
        run = wandb.init(
            project = "Adversarial_Classifier_Training",
            config={
                "learning rate" : args.learning_rate,
                "epochs" : args.num_epochs,
                "batch size" : args.batch_size,
            },
        )


    def train_epoch(epoch_count):
        total_correct = 0
        total = 0
        m=nn.Sigmoid
        for batch_num, data in enumerate(train_loader):
            data = data.to(args.device)

            optimizer.zero_grad()
            
            outputs = model(
                x=data.x, 
                edge_index=data.edge_index, 
                edge_attr=data.edge_attr, 
                batch=data.batch
            ).squeeze(-1)

            predicted = torch.round(m(outputs))


            labels = data.y.float()
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            total += len(labels)
            total_correct += torch.sum(torch.eq(predicted, labels))

            if args.track:
                wandb.log({'training_loss': loss})

        if args.track:
            wandb.log({'train_acc': total_correct/total})


    def eval_epoch():
        total_correct = 0
        total = 0
        m = nn.Sigmoid()
        for batch_num, data in enumerate(test_loader):
            data = data.to(args.device)
            optimizer.zero_grad()

            with torch.no_grad():
                outputs = model(
                    x=data.x, 
                    edge_index=data.edge_index, 
                    edge_attr=data.edge_attr, 
                    batch=data.batch
                ).squeeze(-1)

                predicted = torch.round(m(outputs))

                labels = data.y.float()

                total += len(labels)
                total_correct += torch.sum(torch.eq(predicted, labels))
                
                eval_loss = loss_fn(outputs, labels)

                if args.track:
                    wandb.log({'eval_loss': eval_loss})
        
        if args.track:
            wandb.log({'eval_acc': total_correct/total})

    for i in range(args.num_epochs):

        print(f"Epoch: {i}/{args.num_epochs}")
        train_epoch(i)

        if i % args.eval_interval == 0:
            print('eval...')
            eval_epoch()
        if i % args.checkpoint_interval == 0:
            save_path = f"{args.save_dir}/{args.exp_name}_{i}"
            torch.save(model, save_path)

    save_path = f"{args.save_dir}/{args.exp_name}_{i}"
    torch.save(model, save_path)
