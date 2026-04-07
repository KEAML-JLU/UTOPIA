import torch
from torch.utils.data import TensorDataset
from tensorboardX import SummaryWriter
from tqdm import tqdm
import pandas as pd
from torch_geometric.data import DataLoader
from torch.utils.data import DataLoader as torch_dataloader
import torch.nn.functional as F
from args import create_adaptergnnencoder, create_classifier, create_gnnencoder
from datasets.loader_chem import MoleculeDataset
from datasets.splitters import random_split, random_scaffold_split
from model.utils import Sinkhorn, compute_class_prototypes, compute_pseudo_labels, sample_datasets, euclidean_dist
from torch import nn
import numpy as np
from sklearn.metrics import roc_auc_score


class MetricTrainer(object):
    def __init__(self,logger,args):
        self.args = args
        self.lr = args.learning_rate
        self.decay = args.weight_decay
        self.epochs = args.epochs
        self.dataset = args.dataset
        self.batchsize = args.batch_size
        self.n_shot = args.n_shot
        self.n_query = args.n_query
        self.train_data = {}
        self.device = args.device
        self.log_dir = args.log_dir
        self.use_ot = args.use_ot
        self.use_ot_proto = args.use_ot_proto
        self.ot_num = args.ot_num
        self.num_tasks = args.num_tasks
        ##  load dataset
        source_dataset = MoleculeDataset(args.data_dir + "/" + args.source_dataset, dataset = args.source_dataset)
        dataset = MoleculeDataset(args.data_dir + "/" + args.dataset, dataset = args.dataset)
        if args.split == "scaffold":
            print("scaffold")
            task_train_datasets,task_test_datasets = sample_datasets(dataset,self.n_shot,self.n_query)
            print("scaffold")
        elif args.split == "random":
            train_dataset, valid_dataset, test_dataset = random_split(dataset, null_value=0, frac_train=0.8,frac_valid=0.1, frac_test=0.1, seed=args.seed)
            print("random")
        elif args.split == "random_scaffold":
            smiles_list = pd.read_csv(args.data_dir + '/' + args.dataset + '/processed/smiles.csv', header=None)[0].tolist()
            train_dataset, valid_dataset, test_dataset = random_scaffold_split(dataset, smiles_list, null_value=0,frac_train=0.8, frac_valid=0.1,frac_test=0.1, seed=args.seed)
            print("random scaffold")
        else:
            raise ValueError("Invalid split option.")
        self.source_loader = DataLoader(source_dataset, batch_size=self.ot_num, shuffle=True)
        self.task_train_loader = []
        self.task_test_loader = []
        for i in range(self.num_tasks):
            train_loader = DataLoader(task_train_datasets[i],batch_size = args.batch_size,shuffle = True)
            test_loader = DataLoader(task_test_datasets[i], batch_size=args.batch_size, shuffle=False)
            self.task_train_loader.append(train_loader)
            self.task_test_loader.append(test_loader)
        self.writer = SummaryWriter(f"{self.log_dir}/tensorboard")
        self.logger = logger
        self.criterion = nn.NLLLoss()

    def finetune_eval(self,loader,task_i,select_s_emb):
        self.model.eval()
        y_true = []
        graph_embs = []
        for step, batch in enumerate(tqdm(loader, desc="Iteration")):
            batch = batch.to(self.device)
            with torch.no_grad():
                graph_emb = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            # y_true.append(batch.y.view(pred.shape))
            y_true.append(batch.y.reshape(graph_emb.size(0), -1).to(torch.float64)[:, task_i:task_i + 1])
            graph_embs.append(graph_emb)
        y_true = torch.cat(y_true, dim=0).cpu().numpy()
        graph_embs = torch.cat(graph_embs, dim=0)
        prototype_embs = self.get_prototype_embedding(task_i,select_s_emb,self.use_ot_proto)
        dists = euclidean_dist(graph_embs, prototype_embs)
        y_scores = F.log_softmax(-dists, dim=1)
        y_scores = torch.where(
            y_scores[:, 0] >  y_scores[:, 1],
            torch.ones((y_scores.size(0)), device=y_scores.device),
            torch.zeros((y_scores.size(0)), device=y_scores.device)
        ).reshape(y_scores.size(0),1).cpu().numpy()
        roc_list = []
        for i in range(y_true.shape[1]):
            # AUC is only defined when there is at least one positive data.
            if np.sum(y_true[:, i] == 1) > 0 and np.sum(y_true[:, i] == -1) > 0:
                is_valid = y_true[:, i] ** 2 > 0
                roc_list.append(roc_auc_score((y_true[is_valid, i] + 1) / 2, y_scores[is_valid, i]))
        if len(roc_list) < y_true.shape[1]:
            print("Some target is missing!")
            print("Missing ratio: %f" % (1 - float(len(roc_list)) / y_true.shape[1]))
        return sum(roc_list) / len(roc_list)

    def get_prototype_embedding(self,i,select_s_emb,use_ot_proto):
        with torch.no_grad():
            train_loader = self.task_train_loader[i]
            target_emb_list = []
            target_y = []
            for step, batch in enumerate(train_loader):
                batch = batch.to(self.device)
                z_emb = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                target_emb_list.append(z_emb)
                target_y.append(batch.y.to(self.device))
            target_x = torch.cat(target_emb_list, dim=0)
            target_y = torch.cat(target_y, dim=0)
            target_y = target_y.reshape(target_x.size(0), -1)[:, i:i + 1]
            if use_ot_proto:
                sinkhorn = Sinkhorn(eps=0.05,
                                    max_iter=1000,
                                    thresh=1e-4,
                                    eps_parameter=False,
                                    device=self.device)
                cost, transport_plan, _ = sinkhorn(select_s_emb, target_x)
                ot_x = torch.matmul(transport_plan / transport_plan.sum(axis=1, keepdims=True), target_x)
                # linear mix up
                n_samples = ot_x.size(0)
                alpha = torch.FloatTensor(n_samples).uniform_(self.args.min_alpha, 1.0)
                alpha = alpha.unsqueeze(1).to(ot_x.device)
                selected_indices = torch.randint(0, target_x.shape[0], (n_samples,))
                selected_target_x = target_x[selected_indices]
                mix_y = target_y[selected_indices]
                mix_x = (1 - alpha) * ot_x + alpha * selected_target_x
                target_x = torch.cat((mix_x, target_x), dim=0)
                target_y = torch.cat((mix_y, target_y), dim=0)
            class_proto = compute_class_prototypes(target_x, target_y)
        return class_proto

    def metric_mix_up_finetune(self):
        best_aucs = []
        for i in range(self.num_tasks):
            gnn_encoder = create_adaptergnnencoder(self.args)
            model_path = "../models_graphcl/models_graphcl/graphcl_80.pth"
            gnn_encoder.from_pretrained(model_path)
            self.model = gnn_encoder
            self.model.to(self.args.device)
            train_loader = self.task_train_loader[i]
            test_loader = self.task_test_loader[i]
            model_param_group = self.model.get_train_parameter(self.lr)
            self.optimizer = torch.optim.Adam(model_param_group, lr=self.lr, weight_decay=self.decay)
            best_auc = -1
            for j in range(self.epochs):
                with torch.no_grad():
                    self.model.eval()
                    print("ot_mixup_emb")
                    source_emb_list = []
                    for step, batch in enumerate(self.source_loader):
                        batch = batch.to(self.device)
                        z_emb = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                        source_emb_list.append(z_emb)
                        break
                    source_emb_list = torch.cat(source_emb_list, dim=0)
                    if len(source_emb_list) <= self.ot_num:
                        select_s_emb = source_emb_list
                    else:
                        # 生成随机索引（不重复）
                        rand_indices = torch.randperm(len(source_emb_list))[:self.ot_num]
                        select_s_emb = source_emb_list[rand_indices]
                self.model.train()

                losses = 0
                target_emb_list = []
                target_y = []
                for step, batch in enumerate(tqdm(train_loader, desc="Iteration")):
                    batch = batch.to(self.device)
                    z_emb = self.model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
                    target_emb_list.append(z_emb)
                    target_y.append(batch.y.to(self.device))
                target_x = torch.cat(target_emb_list, dim=0)
                target_y = torch.cat(target_y, dim=0)
                target_y = target_y.reshape(target_x.size(0), -1)[:, i:i + 1]

                ## 最优传输ot
                if self.use_ot:
                    sinkhorn = Sinkhorn(eps=0.05,
                                        max_iter=1000,
                                        thresh=1e-4,
                                        eps_parameter=False,
                                        device=self.device)
                    cost, transport_plan, _ = sinkhorn(select_s_emb, target_x)
                    ot_x = torch.matmul(transport_plan / transport_plan.sum(axis=1, keepdims=True), target_x)
                    # linear mix up
                    n_samples = ot_x.size(0)
                    alpha = torch.FloatTensor(n_samples).uniform_(self.args.min_alpha, 1.0)
                    alpha = alpha.unsqueeze(1).to(ot_x.device)
                    selected_indices = torch.randint(0, target_x.shape[0], (n_samples,))
                    selected_target_x = target_x[selected_indices]
                    mix_y = target_y[selected_indices]
                    mix_x = (1 - alpha) * ot_x + alpha * selected_target_x
                    train_x = torch.cat((mix_x, target_x), dim=0)
                    train_y = torch.cat((mix_y, target_y), dim=0)
                else:
                    train_x = target_x
                    train_y = target_y

                if self.use_ot_proto:
                    class_proto = compute_class_prototypes(train_x, train_y)
                else:
                    class_proto = compute_class_prototypes(target_x, target_y)

                dists = euclidean_dist(train_x.to(self.device), class_proto)
                # 2. 将距离转换为对数概率
                output = F.log_softmax(-dists, dim=1)
                # 转换标签 {-1, 1} -> {0, 1}
                train_y = ((train_y.squeeze() + 1) / 2).long().to(self.device)
                # 清除优化器中所有参数的梯度缓存，为计算新梯度做准备。
                self.optimizer.zero_grad()
                loss = self.criterion(output, train_y)
                loss.backward()
                self.optimizer.step()
                losses += loss.item()
                self.logger.info(f"task{i}: epoch {j},train loss: {losses / len(target_y)}")
                train_auc = self.finetune_eval(self.task_train_loader[i], i,select_s_emb)
                test_auc = self.finetune_eval(test_loader, i, select_s_emb)
                self.logger.info(f"task{i}: epoch {j}, train auc:{train_auc}, test auc:{test_auc}")
                if best_auc < test_auc:
                    self.logger.info(f"task{i}: save model at epoch {j}, auc_roc score: {test_auc}")
                    best_auc = test_auc
                    torch.save(self.model.state_dict(), f'{self.log_dir}/task_{i}_model_checkpoint.pth')
            best_aucs.append(best_auc)
        for i, best_auc in enumerate(best_aucs):
            self.logger.info(f"task {i} auc_roc score: {best_aucs[i]}")
        self.logger.info(f"average auc_roc score: {np.sum(best_aucs) / self.num_tasks}")
        return np.sum(best_aucs) / self.num_tasks, best_aucs

