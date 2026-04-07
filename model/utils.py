from typing import Optional, Tuple
import torch
from torch import Tensor
from torch import nn
from torch_geometric.typing import OptTensor
import torch.nn.functional as F
import random
import numpy as np
from itertools import compress

from datasets.splitters import generate_scaffold


def dropout_edge(edge_index: Tensor,
                 p: float = 0.5,
                 edge_attr: Optional[Tensor] = None,
                 force_undirected: bool = False,
                 training: bool = True) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    if p < 0. or p > 1.:
        raise ValueError(f'Dropout probability must be between 0 and 1 (got {p})')

    if not training or p == 0.0:
        edge_mask = edge_index.new_ones(edge_index.size(1), dtype=torch.bool)
        edge_attr_out = edge_attr if edge_attr is not None else None
        return edge_index, edge_mask, edge_attr_out

    row, col = edge_index
    edge_mask = torch.rand(row.size(0), device=edge_index.device) >= p

    if force_undirected:
        edge_mask[row > col] = False

    edge_index = edge_index[:, edge_mask]
    edge_attr_out = edge_attr[edge_mask] if edge_attr is not None else None

    if force_undirected:
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        edge_mask_idx = edge_mask.nonzero(as_tuple=False).view(-1)
        edge_mask = edge_mask_idx.repeat(2)
        if edge_attr_out is not None:
            edge_attr_out = torch.cat([edge_attr_out, edge_attr_out], dim=0)

    return edge_index, edge_mask, edge_attr_out

def drop_feature(x, drop_prob):
    drop_mask = torch.empty(
        (x.size(1), ),
        dtype=torch.float32,
        device=x.device).uniform_(0, 1) < drop_prob
    x = x.clone()
    x[:, drop_mask] = 0
    return x

def convert_labels_to_probabilities(data):
    num_samples = data.size(0)
    prob_labels = torch.zeros((num_samples, 2), dtype=torch.float)
    # 将类别1的样本的第二维设为1.0
    prob_labels[data == 1, 1] = 1.0
    # 将类别0的样本的第一维设为1.0
    prob_labels[data == 0, 0] = 1.0
    return prob_labels

class Sinkhorn(nn.Module):

    def __init__(self, eps, eps_parameter, max_iter, thresh, reduction="none", device="cpu"):
        super(Sinkhorn, self).__init__()
        self.device = device
        self.eps_parameter = eps_parameter

        self.eps = eps
        if self.eps_parameter:
            self.eps = nn.Parameter(torch.tensor(self.eps))

        self.max_iter = max_iter
        self.thresh = thresh
        self.reduction = reduction

    def forward(self, x, y):
        # The Sinkhorn algorithm takes as input three variables :
        C = self._cost_matrix(x, y)  # Wasserstein cost function
        cost_normalization = C.max()
        C = (
            C / cost_normalization
        )  # Needs to normalize the matrix to be consistent with reg

        x_points = x.shape[-2]
        y_points = y.shape[-2]
        if x.dim() == 2:
            batch_size = 1
        else:
            batch_size = x.shape[0]

        # both marginals are fixed with equal weights
        mu = torch.empty(batch_size, x_points, dtype=torch.float, requires_grad=False).fill_(
            1.0 / x_points).squeeze().to(self.device)

        nu = torch.empty(batch_size, y_points, dtype=torch.float, requires_grad=False).fill_(
            1.0 / y_points).squeeze().to(self.device)

        u = torch.zeros_like(mu)
        v = torch.zeros_like(nu)
        # To check if algorithm terminates because of threshold
        # or max iterations reached
        actual_nits = 0

        # Sinkhorn iterations
        for i in range(self.max_iter):
            u1 = u  # useful to check the update
            u = (
                self.eps
                * (torch.log(mu + 1e-8) - torch.logsumexp(self.M(C, u, v), dim=-1))
                + u
            )
            v = (
                self.eps
                * (
                    torch.log(nu + 1e-8)
                    - torch.logsumexp(self.M(C, u,
                                      v).transpose(-2, -1), dim=-1)
                )
                + v
            )
            err = (u - u1).abs().sum(-1).mean()

            actual_nits += 1
            if err.item() < self.thresh:
                break

        U, V = u, v
        # Transport plan pi = diag(a)*K*diag(b)
        pi = torch.exp(self.M(C, U, V))
        # Sinkhorn distance
        cost = torch.sum(pi * C, dim=(-2, -1))

        if self.reduction == "mean":
            cost = cost.mean()
        elif self.reduction == "sum":
            cost = cost.sum()

        return cost, pi, C

    def M(self, C, u, v):
        """Modified cost for logarithmic updates
        $M_{ij} = (-c_{ij} + u_i + v_j) / \epsilon$
        """
        return (-C + u.unsqueeze(-1) + v.unsqueeze(-2)) / self.eps

    @staticmethod
    def _cost_matrix(x, y, p=2):
        "Returns the matrix of $|x_i-y_j|^p$."
        x_col = x.unsqueeze(-2)
        y_lin = y.unsqueeze(-3)
        C = torch.sum((torch.abs(x_col - y_lin)) ** p, -1)
        return C

    @staticmethod
    def ave(u, u1, tau):
        "Barycenter subroutine, used by kinetic acceleration through extrapolation."
        return tau * u + (1 - tau) * u1


# def compute_class_prototypes(train_x, train_y):
#     """
#     Compute class prototypes by first converting soft probabilities to hard labels,
#     then computing the mean feature vector for each class.
#
#     Args:
#         train_x (torch.Tensor): Feature matrix of shape (batch_size, dim).
#         train_y (torch.Tensor): Class probabilities of shape (batch_size, num_classes).
#
#     Returns:
#         torch.Tensor: Prototype matrix of shape (num_classes, dim).
#     """
#     # Convert soft probabilities to hard labels (shape: [batch_size])
#     hard_labels = train_y.argmax(dim=1)
#     num_classes = train_y.size(1)
#
#     prototypes = []
#     for c in range(num_classes):
#         # Mask for samples of class c
#         mask = (hard_labels == c)
#         # Select features for this class
#         cls_features = train_x[mask]
#         # Compute mean (if no samples, return zeros)
#         if len(cls_features) == 0:
#             mean_feature = torch.zeros(train_x.size(1), device=train_x.device)
#         else:
#             mean_feature = torch.mean(cls_features, dim=0)
#         prototypes.append(mean_feature)
#
#     # Stack prototypes into a tensor [num_classes, dim]
#     prototypes = torch.stack(prototypes, dim=0)
#     return prototypes

# def compute_class_prototypes(train_x, train_y):
#     """
#     Compute class prototypes by first converting soft probabilities to hard labels,
#     then computing the mean feature vector for each class.
#
#     Args:
#         train_x (torch.Tensor): Feature matrix of shape (batch_size, dim).
#         train_y (torch.Tensor): Class probabilities of shape (batch_size, num_classes).
#
#     Returns:
#         torch.Tensor: Prototype matrix of shape (num_classes, dim).
#     """
#     # Convert soft probabilities to hard labels (shape: [batch_size])
#     task_num = train_y.size(1)
#     prototypes = []
#     for i in range(task_num):
#         label = train_y[:,i]
#         mask1 = (label == 1)
#         mask2 = (label == -1)
#         cls_features1 = train_x[mask1]
#         cls_features2 = train_x[mask2]
#         if len(cls_features1) == 0:
#             mean_feature1 = torch.zeros(train_x.size(1), device=train_x.device)
#         else:
#             mean_feature1 = torch.mean(cls_features1, dim=0)
#         if len(cls_features2) == 0:
#             mean_feature2 = torch.zeros(train_x.size(1), device=train_x.device)
#         else:
#             mean_feature2 = torch.mean(cls_features2, dim=0)
#         prototypes.append(torch.stack([mean_feature1,mean_feature2],dim = 0))
#     prototypes = torch.stack(prototypes, dim=0)
#     return prototypes

def compute_class_prototypes(train_x, train_y):
    """
    Compute class prototypes by first converting soft probabilities to hard labels,
    then computing the mean feature vector for each class.

    Args:
        train_x (torch.Tensor): Feature matrix of shape (batch_size, dim).
        train_y (torch.Tensor): Class probabilities of shape (batch_size, num_classes).

    Returns:
        torch.Tensor: Prototype matrix of shape (num_classes, dim).
    """
    # Convert soft probabilities to hard labels (shape: [batch_size])
    prototypes = []
    label = train_y[:,0]
    mask1 = (label == 1)
    mask2 = (label == -1)
    cls_features1 = train_x[mask1]
    cls_features2 = train_x[mask2]
    if len(cls_features1) == 0:
        mean_feature1 = torch.zeros(train_x.size(1), device=train_x.device)
    else:
        mean_feature1 = torch.mean(cls_features1, dim=0)
    if len(cls_features2) == 0:
        mean_feature2 = torch.zeros(train_x.size(1), device=train_x.device)
    else:
        mean_feature2 = torch.mean(cls_features2, dim=0)
    prototype = torch.stack([mean_feature1,mean_feature2],dim = 0)
    return prototype

def compute_pseudo_labels(train_z, class_proto):
    """
    Compute hard pseudo-labels for `train_z` based on cosine similarity to class prototypes.
    For each task type, assign 1 if more similar to first prototype, -1 if more similar to second.

    Args:
        train_z (torch.Tensor): Input features of shape (batch_size, dim).
        class_proto (torch.Tensor): Class prototypes of shape (task_type, 2, dim).
        temperature (float): Softmax temperature (higher -> softer distribution).

    Returns:
        torch.Tensor: Hard pseudo-labels of shape (batch_size, task_type), with values in {1, -1}.
    """
    # Normalize prototypes and features
    train_z_norm = F.normalize(train_z, p=2, dim=1)  # [batch_size, dim]
    class_proto_norm = F.normalize(class_proto, p=2, dim=1)  # [task_type, 2, dim]

    # Compute cosine similarity between each sample and all prototypes
    # We'll do this by reshaping and using batch matrix multiplication
    batch_size = train_z.shape[0]
    # Reshape for broadcasting: [batch_size, 1, dim] @ [1, task_type, dim, 2] -> [batch_size, task_type, 2]
    sim_matrix = torch.mm(
        train_z_norm,  # [batch_size, 1, dim]
        class_proto_norm.reshape(2, -1).T  # [1, task_type, dim, 2] -> permuted to [2, task_type, dim]
    )  # Result is [batch_size, task_type, 2]
    sim_matrix = sim_matrix.reshape(batch_size,2)
    # For each task type, compare similarity to two prototypes
    # sim_matrix[:, :, 0] is similarity to positive prototype (label=1)
    # sim_matrix[:, :, 1] is similarity to negative prototype (label=-1)
    pseudo_labels = torch.where(
        sim_matrix[:, 0] > sim_matrix[:, 1],
        torch.ones((batch_size), device=train_z.device),
        -torch.ones((batch_size), device=train_z.device)
    ).reshape(batch_size,1)
    return pseudo_labels

# def compute_soft_pseudo_labels(train_z, class_proto, temperature=1.0):
#     """
#     Compute soft pseudo-labels for `train_z` based on cosine similarity to class prototypes.
#
#     Args:
#         train_z (torch.Tensor): Input features of shape (batch_size, dim).
#         class_proto (torch.Tensor): Class prototypes of shape (num_class, dim).
#         temperature (float): Softmax temperature (higher -> softer distribution).
#
#     Returns:
#         torch.Tensor: Soft pseudo-labels of shape (batch_size, num_class).
#     """
#     # Normalize prototypes and features (for cosine similarity)
#     class_proto_norm = F.normalize(class_proto, p=2, dim=1)  # [num_class, dim]
#     train_z_norm = F.normalize(train_z, p=2, dim=1)  # [batch_size, dim]
#
#     # Compute cosine similarity: [batch_size, num_class]
#     sim_matrix = torch.mm(train_z_norm, class_proto_norm.T)  # (B, dim) @ (dim, C) -> (B, C)
#
#     # Apply softmax with temperature
#     soft_pseudo_labels = F.softmax(sim_matrix / temperature, dim=1)
#
#     return soft_pseudo_labels
#
# def compute_hard_pseudo_labels(train_z, class_proto, temperature=1.0):
#     """
#     Compute hard pseudo-labels for `train_z` based on cosine similarity to class prototypes.
#
#     Args:
#         train_z (torch.Tensor): Input features of shape (batch_size, dim).
#         class_proto (torch.Tensor): Class prototypes of shape (num_class, dim).
#         temperature (float): Softmax temperature (higher -> softer distribution).
#
#     Returns:
#         torch.Tensor: Hard pseudo-labels of shape (batch_size,), with values in [0, num_class-1].
#     """
#     # Normalize prototypes and features (for cosine similarity)
#
#     # Compute cosine similarity: [batch_size, num_class]
#     class_proto_norm = F.normalize(class_proto, p=2, dim=2)  # [num_class, dim]
#     train_z_norm = F.normalize(train_z, p=2, dim=1)
#     sim_matrix = torch.mm(train_z_norm, class_proto_norm.T)  # (B, dim) @ (dim, C) -> (B, C)
#
#     # Apply softmax with temperature (though not strictly needed for hard labels)
#     soft_pseudo_labels = F.softmax(sim_matrix / temperature, dim=1)
#
#     # Convert to hard labels by taking the argmax
#     hard_pseudo_labels = torch.argmax(soft_pseudo_labels, dim=1)
#     hard_pseudo_labels = convert_labels_to_probabilities(hard_pseudo_labels)
#     return hard_pseudo_labels
#
# def compute_pseudo_labels(train_z, class_proto):
#     """
#     Compute hard pseudo-labels for `train_z` based on cosine similarity to class prototypes.
#     For each task type, assign 1 if more similar to first prototype, -1 if more similar to second.
#
#     Args:
#         train_z (torch.Tensor): Input features of shape (batch_size, dim).
#         class_proto (torch.Tensor): Class prototypes of shape (task_type, 2, dim).
#         temperature (float): Softmax temperature (higher -> softer distribution).
#
#     Returns:
#         torch.Tensor: Hard pseudo-labels of shape (batch_size, task_type), with values in {1, -1}.
#     """
#     # Normalize prototypes and features
#     train_z_norm = F.normalize(train_z, p=2, dim=1)  # [batch_size, dim]
#     class_proto_norm = F.normalize(class_proto, p=2, dim=2)  # [task_type, 2, dim]
#
#     # Compute cosine similarity between each sample and all prototypes
#     # We'll do this by reshaping and using batch matrix multiplication
#     batch_size = train_z.shape[0]
#     task_type = class_proto.shape[0]
#
#     # Reshape for broadcasting: [batch_size, 1, dim] @ [1, task_type, dim, 2] -> [batch_size, task_type, 2]
#     sim_matrix = torch.mm(
#         train_z_norm,  # [batch_size, 1, dim]
#         class_proto_norm.reshape(task_type * 2, -1).T  # [1, task_type, dim, 2] -> permuted to [2, task_type, dim]
#     )  # Result is [batch_size, task_type, 2]
#     sim_matrix = sim_matrix.reshape(batch_size,task_type,2)
#     # For each task type, compare similarity to two prototypes
#     # sim_matrix[:, :, 0] is similarity to positive prototype (label=1)
#     # sim_matrix[:, :, 1] is similarity to negative prototype (label=-1)
#     pseudo_labels = torch.where(
#         sim_matrix[:, :, 0] > sim_matrix[:, :, 1],
#         torch.ones((batch_size, task_type), device=train_z.device),
#         -torch.ones((batch_size, task_type), device=train_z.device)
#     )
#     return pseudo_labels


def log_args(args,logger):
    """将 args 的所有参数写入日志"""
    logger.info("命令行参数:")
    for arg, value in vars(args).items():
        logger.info(f"{arg}: {value}")


def sample_datasets(dataset,n_shot,n_query,spliter = False):
    y_label = torch.tensor(np.array([data.y for data in dataset])).squeeze(-1)
    # y_label = train_dataset.data.y.reshape(len(train_dataset.data.id), -1)
    task_num = y_label.size(1)
    tasks_datasets = []
    test_tasks_datasets = []
    for task in range(task_num):
        sampled_indices = []
        sampled_test_indices = []
        # 获取当前任务的正样本和负样本索引（排除已选中的索引）
        available_pos = [i for i, label in enumerate(y_label[:, task]) if label == 1]
        available_neg = [i for i, label in enumerate(y_label[:, task]) if label == -1]
        # 随机采样n_shot个正样本和n_shot个负样本
        sampled_pos = random.sample(available_pos, min(n_shot, len(available_pos)))
        sampled_neg = random.sample(available_neg, min(n_shot, len(available_neg)))
        # 将本次采样的索引添加到集合中
        sampled_indices += sampled_pos
        sampled_indices += sampled_neg
        available_test_pos = [i for i, label in enumerate(y_label[:, task]) if label == 1 and i not in sampled_indices]
        available_test_neg = [i for i, label in enumerate(y_label[:, task]) if label == -1 and i not in sampled_indices]
        sampled_test_pos = random.sample(available_test_pos, min(n_query, len(available_test_pos)))
        sampled_test_neg = random.sample(available_test_neg, min(n_query, len(available_test_neg)))
        if (len(sampled_test_pos) == 0) or (len(sampled_test_neg) == 0):
            print(f"task {task} sample num = 0, skip")
            continue
        if ((len(sampled_test_pos) < n_query) or (len(sampled_test_neg) < n_query)) and spliter:
            print(f"task {task} sample num < n_query, skip")
            continue
        sampled_test_indices += sampled_test_pos
        sampled_test_indices += sampled_test_neg
        tasks_datasets.append(dataset[torch.tensor(sampled_indices)])
        test_tasks_datasets.append(dataset[torch.tensor(sampled_test_indices)])
    return tasks_datasets,test_tasks_datasets

def sample_train_datasets(train_dataset, n_shot):
    y_label = torch.tensor(np.array([data.y for data in train_dataset])).squeeze(-1)
    # y_label = train_dataset.data.y.reshape(len(train_dataset.data.id), -1)
    task_num = y_label.size(1)

    tasks_datasets = []
    for task in range(task_num):
        sampled_indices = []
        # 获取当前任务的正样本和负样本索引（排除已选中的索引）
        available_pos = [i for i, label in enumerate(y_label[:, task]) if label == 1]
        available_neg = [i for i, label in enumerate(y_label[:, task]) if label == -1]
        # 随机采样n_shot个正样本和n_shot个负样本
        sampled_pos = random.sample(available_pos, min(n_shot, len(available_pos)))
        sampled_neg = random.sample(available_neg, min(n_shot, len(available_neg)))
        # 将本次采样的索引添加到集合中
        sampled_indices += sampled_pos
        sampled_indices += sampled_neg
        tasks_datasets.append(train_dataset[torch.tensor(sampled_indices)])
    return tasks_datasets

# def sample_test_datasets(test_dataset, n_query):
#     num = len(test_dataset)
#     index = random.sample([i for i in range(num)], min(n_query, num))
#     return test_dataset[torch.tensor(list(index))]

def sample_test_datasets(test_dataset, n_query):
    y_label = torch.tensor(np.array([data.y for data in test_dataset])).squeeze(-1)
    task_num = y_label.size(1)
    tasks_datasets = []
    for task in range(task_num):
        sampled_indices = []
        # 获取当前任务的正样本和负样本索引（排除已选中的索引）
        available_pos = [i for i, label in enumerate(y_label[:, task]) if label == 1]
        available_neg = [i for i, label in enumerate(y_label[:, task]) if label == -1]
        # 随机采样n_shot个正样本和n_shot个负样本
        sampled_pos = random.sample(available_pos, min(n_query, len(available_pos)))
        sampled_neg = random.sample(available_neg, min(n_query, len(available_neg)))
        # 将本次采样的索引添加到集合中
        sampled_indices += sampled_pos
        sampled_indices += sampled_neg
        tasks_datasets.append(test_dataset[torch.tensor(sampled_indices)])
    return tasks_datasets

def euclidean_dist(x, y):
    # x: N x D query
    # y: M x D prototype
    n = x.size(0)
    m = y.size(0)
    d = x.size(1)
    assert d == y.size(1)

    x = x.unsqueeze(1).expand(n, m, d)
    y = y.unsqueeze(0).expand(n, m, d)

    return torch.pow(x - y, 2).sum(2)  # N x M