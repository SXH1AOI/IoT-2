import numpy as np
from torch.utils.data import Subset
np.random.seed(42)
def split_noniid(train_idcs, train_labels, alpha, n_clients):
    '''
    Splits a list of data indices with corresponding labels
    into subsets according to a dirichlet distribution with parameter
    alpha
    '''
    n_classes = train_labels.max()+1
    label_distribution = np.random.dirichlet([alpha]*n_clients, n_classes)

    class_idcs = [np.argwhere(train_labels[train_idcs]==y).flatten() 
           for y in range(n_classes)]

    client_idcs = [[] for _ in range(n_clients)]
    for c, fracs in zip(class_idcs, label_distribution):
        for i, idcs in enumerate(np.split(c, (np.cumsum(fracs)[:-1]*len(c)).astype(int))):
            client_idcs[i] += [idcs]

    client_idcs = [train_idcs[np.concatenate(idcs)] for idcs in client_idcs]
  
    return client_idcs

def split_noniid_modified(train_idcs,train_idcs_1, train_labels, alpha, n_clients):
    n_classes = train_labels.max() + 1
    special_clients = 2  # 客户端0和1为特殊处理
    special_labels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # 特殊客户端处理的标签
    # if x not in special_labels
    other_labels = [x for x in range(n_classes)]
    label_distribution = np.random.dirichlet([alpha] * (n_clients - special_clients), len(other_labels))

    class_idcs_1 = [np.argwhere(train_labels[train_idcs_1] == y).flatten() for y in range(n_classes)]

    # 分类索引
    class_idcs = [np.argwhere(train_labels[train_idcs] == y).flatten() for y in range(n_classes)]

    # 初始化客户端索引列表
    client_idcs = [[] for _ in range(n_clients)]

    # 特殊客户端分配
    for y in special_labels:
        c = class_idcs_1[y]
        # 平均分配给客户端0和1
        split = np.array_split(c, special_clients)
        for i in range(special_clients):
            client_idcs[i] += [split[i]]

    # 其他客户端分配
    remaining_clients = n_clients - special_clients
    groups_per_client = remaining_clients // 3  # 每部分客户端的数量
    other_client_idcs = [[] for _ in range(remaining_clients)]

    # 为剩余客户端分配类别
    for i, y in enumerate(other_labels):
        c = class_idcs[y]
        target_group = i % 3  # 确定目标组
        fracs = label_distribution[i]
        for j, idcs in enumerate(np.split(c, (np.cumsum(fracs)[:-1] * len(c)).astype(int))):
            group_index = target_group * groups_per_client + j % groups_per_client
            other_client_idcs[group_index] += [idcs]

    # 将其他客户端索引合并回主客户端索引列表
    for i, idcs in enumerate(other_client_idcs, start=special_clients):
        client_idcs[i] = train_idcs[np.concatenate(idcs)]

    # 特殊客户端索引处理
    for i in range(special_clients):
        client_idcs[i] = train_idcs[np.concatenate(client_idcs[i])]

    return client_idcs

class CustomSubset(Subset):
    '''A custom subset class with customizable data transformation'''
    def __init__(self, dataset, indices, subset_transform=None):
        super().__init__(dataset, indices)
        self.subset_transform = subset_transform
        
    def __getitem__(self, idx):
        x, y = self.dataset[self.indices[idx]]
        
        if self.subset_transform:
            x = self.subset_transform(x)
      
        return x, y   