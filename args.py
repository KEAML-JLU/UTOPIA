import os
import argparse
import random
import numpy as np
import torch

from model.adaptergnn import AdapterGNN_encoder
from model.model import LogReg, GNN_encoder


def get_parser():
    parser = argparse.ArgumentParser(description='')
    # parser.add_argument('--mode', type=str, default="pretrain")
    parser.add_argument('--epochs', type=int, default=150,help='number of epochs to train (default: 150)')
    parser.add_argument('--source_dataset', type=str, default='zinc_standard_agent')
    parser.add_argument('--dataset', type=str, default='tox21', help='root directory of dataset. For now, only classification.')
    parser.add_argument('--gnn_type', type=str, default="gin")# choices=["gin", "gcn", "gat", "graphsage"]
    parser.add_argument('--num_layer', type=int, default=5,help='number of GNN message passing layers (default: 5).')
    parser.add_argument('--emb_dim', type=int, default=300,help='embedding dimensions (default: 300)')
    parser.add_argument('--proj_dim', type=int, default=256, help='embedding dimensions')
    parser.add_argument('--drop_ratio', type=float, default=0.5,help='dropout ratio (default: 0.5)')
    parser.add_argument('--JK', type=str, default="last",help='how the node features across layers are combined. last, sum, max or concat')
    parser.add_argument('--graph_pooling', type=str, default="mean",help='graph level pooling (sum, mean, max, set2set, attention)')
    parser.add_argument('--n_shot', type=int, default=10, help="Choose the number of n shot.")
    parser.add_argument('--n_query', type=int, default=15, help="Choose the number of n query.")
    parser.add_argument('--n_class', type=int, default=2, help="Choose the number of class.")
    parser.add_argument('--gpu_id', type=int, default=0, help="Choose the number of GPU.")
    parser.add_argument('--seed', type=int, default=0, help="Seed for splitting the dataset.")
    parser.add_argument('--data_dir', type=str, default='./data', help='data dir')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--learning_rate', type=float, default= 0.001)
    # parser.add_argument('--weight_decay', type=float, default=0.00001)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--split', type = str, default="scaffold", help = "random or scaffold or random_scaffold")
    parser.add_argument('--ot_num', type=int, default=50)
    parser.add_argument('--use_ot', type=bool, default=True)
    parser.add_argument('--use_ot_proto', type=bool, default=True)
    parser.add_argument('--epoch_ot', type=int, default=25)
    parser.add_argument('--min_alpha', type=float, default=0.8)
    # parser.add_argument('--use_ot', type=bool, default=False)
    return parser

def get_args(dataset = "bbbp",seed = 0,gpu_id = 0,data_dir = "./data/chem_dataset/dataset/"):
    parser = get_parser()
    args, _ = parser.parse_known_args()  # 使用 parse_known_args 避免与主程序的参数冲突
    args.seed = seed
    args.gpu_id = gpu_id
    args.dataset = dataset
    args.data_dir = data_dir
    device = "cuda:" + str(args.gpu_id) if torch.cuda.is_available() else "cpu"
    args.device = device
    #Bunch of classification tasks
    if args.dataset == "tox21":
        args.num_tasks = 12
    elif args.dataset == "hiv":
        args.num_tasks = 1
    elif args.dataset == "muv":
        args.num_tasks = 17
    elif args.dataset == "bace":
        args.num_tasks = 1
    elif args.dataset == "bbbp":
        args.num_tasks = 1
    elif args.dataset == "toxcast":
        args.num_tasks = 617
    elif args.dataset == "sider":
        args.num_tasks = 27
    elif args.dataset == "clintox":
        args.num_tasks = 2
    else:
        raise ValueError("Invalid dataset name.")
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    return args

def create_gnnencoder(args):
    gnn = GNN_encoder(args.num_layer, args.emb_dim, args.JK, args.drop_ratio, gnn_type=args.gnn_type)
    return gnn
def create_adaptergnnencoder(args):
    gnn = AdapterGNN_encoder(args.num_layer, args.emb_dim, args.JK, args.drop_ratio, gnn_type=args.gnn_type)
    return gnn

def create_classifier(args):
    return LogReg(args.num_layer, args.emb_dim, 1, args.JK, args.gnn_type)
    # return LogReg(args.num_layer, args.emb_dim,args.num_tasks,args.JK, args.gnn_type)