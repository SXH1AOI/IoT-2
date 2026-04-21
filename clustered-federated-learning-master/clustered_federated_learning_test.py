#!/usr/bin/env python
# coding: utf-8

# In[1]:


# get_ipython().run_line_magic('matplotlib', 'inline')
from IPython.display import clear_output
import os
from copy import deepcopy

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
from models import ConvNet, CNN, lenet, AlexNet
from helper import ExperimentLogger, display_train_stats, display_train_stats1, display_train_stats_more, \
    display_train_stats_single_client
from fl_devices import Server, Client
from data_utils import split_noniid, CustomSubset, split_noniid_modified
import time
from tryfennel import fennel_weighted, visualize_graph_partitions, prune_edges
import pickle

torch.manual_seed(42)
np.random.seed(2)
random.seed(2)
# We will run experiments with the EMNIST data set of handwritten characters. We simulate a scenario with 10 clients and distribute the data among the clients in a non-iid way accoding to a dirichlet distribution parametrized with alpha=1.0 . The distribution of data is shown below.

# In[2]:


N_CLIENTS = 5
DIRICHLET_ALPHA = 0.1


data = datasets.EMNIST(root=".", split="byclass", download=True)

mapp = np.array(['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C',
                 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
                 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c',
                 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
                 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'], dtype='<U1')

idcs = np.random.permutation(len(data))
train_idcs, test_idcs = idcs[:5000], idcs[20000:30000]
train_labels = np.array(data.targets)
train_idcs_1 = idcs[:5000]

client_idcs = split_noniid_modified(train_idcs, train_idcs_1, train_labels, DIRICHLET_ALPHA, n_clients=N_CLIENTS)

client_data = [CustomSubset(data, idcs) for idcs in client_idcs]
test_data = CustomSubset(data, test_idcs, transforms.Compose([transforms.ToTensor()]))

# In[13]:

# 修改后的图表代码
plt.figure(figsize=(8, 4))

cumulative_heights = np.zeros(N_CLIENTS)

# 为每个类别生成一个条形图
for i in range(62):
    # 为每个客户端计算当前类别的数量
    heights = [np.sum(train_labels[idc] == i) for idc in client_idcs]
    plt.bar(range(N_CLIENTS), heights, bottom=cumulative_heights, label=format(i))
    # 更新累积高度
    cumulative_heights += heights

plt.xticks(range(N_CLIENTS), [format(i) for i in range(N_CLIENTS)])

plt.xlabel("Client")
plt.ylabel("Data")
plt.show()

# Next, we simulate a clustering structure in the client population, by rotating the data for half of the first 5 clients by 180 degree. We display 10 data samples from the 1st and the 6th client for illustration.

# In[4]:
for i, client_datum in enumerate(client_data):
    # if i < 3:
    #     client_datum.subset_transform = transforms.Compose([transforms.RandomRotation((180, 180)),
    #                                                         transforms.ToTensor()])
    # elif i >= 3 and i < 5:
    #     client_datum.subset_transform = transforms.Compose([transforms.RandomRotation((90, 90)),
    #                                                         transforms.ToTensor()])
    # elif i >= 5 and i < 8:
    #     client_datum.subset_transform = transforms.Compose([transforms.RandomRotation((270, 270)),
    #                                                         transforms.ToTensor()])
    # else:
    client_datum.subset_transform = transforms.Compose([transforms.ToTensor()])
# for i, client_datum in enumerate(client_data):
#     client_datum.subset_transform = transforms.Compose([transforms.ToTensor()])

# In[5]:


# clients = [Client(VGGNet16, test_data, lambda x: torch.optim.SGD(x, lr=0.06, momentum=0.9), dat, idnum=i)
#            for i, dat in enumerate(client_data)]
clients = [Client(ConvNet, test_data, lambda x: torch.optim.SGD(x, lr=0.06, momentum=0.9), dat, idnum=i)
           for i, dat in enumerate(client_data)]
server = Server(ConvNet, test_data)
# In[7]:


COMMUNICATION_ROUNDS = 80
EPS_1 = 0.4
EPS_2 = 1.6

cfl_stats = ExperimentLogger()

cluster_indices = [np.arange(len(clients)).astype("int")]
client_clusters = [[clients[i] for i in idcs] for idcs in cluster_indices]
cluster_indices_record = [np.array([0, 1, 2, 3, 4])]
flag_random = 0  # 1代表随机选取
epoch = 1
# 创建一个字典来存储每个客户端的训练时间
client_training_times = {}
flag = 0
start = time.perf_counter()
for c_round in range(1, COMMUNICATION_ROUNDS + 1):
    if c_round == 1:
        for client in clients:
            client.synchronize_with_server(server)

    participating_clients = server.select_clients(clients, frac=1.0)

    for client in participating_clients:
        train_stats, training_time = client.compute_weight_update(epochs=1)
        client_training_times[client.id] = training_time
        # 将训练时间添加到字典中
        client.reset()

    cluster_indices_new = []

    max_norm = server.compute_max_update_norm(clients)
    mean_norm = server.compute_mean_update_norm(clients)


    if c_round == 1:
        cluster_indices_new = [np.array([0]), np.array([2, 3, 4])]
    else:
        cluster_indices_new = cluster_indices_record
    cluster_indices_record = cluster_indices_new
    cluster_indices = cluster_indices_new
    client_clusters = [[clients[i] for i in idcs] for idcs in cluster_indices]
    server.aggregate_clusterwise(client_clusters)

    acc_clients = [client.evaluate_test() for client in clients]

    cfl_stats.log({"acc_clients": acc_clients, "mean_norm": mean_norm, "max_norm": max_norm,
                   "rounds": c_round, "clusters": cluster_indices})

    # with open('vgg_cifar10_try.pkl', 'wb') as file:
    #     pickle.dump(cfl_stats, file)

    # 使用加载的数据重新绘图
    display_train_stats_single_client(cfl_stats, EPS_1, EPS_2, COMMUNICATION_ROUNDS)

    excel_filename = 'C:/Users/lty/Desktop/client_0_accuracy.xlsx'
    cfl_stats.save_client_0_accuracy_to_excel(excel_filename)

    if c_round == COMMUNICATION_ROUNDS:
        print(acc_clients)
        # 将DataFrame保存为Excel文件

end = time.perf_counter()
onetime = end - start
print(onetime)

for idc in cluster_indices:
    server.cache_model(idc, clients[idc[0]].W, acc_clients)

# In[10]:


results = np.zeros([10, len(server.model_cache)])
for i, (idcs, W, accs) in enumerate(server.model_cache):
    results[idcs, i] = np.array(accs)

# In[11]:


frame = pd.DataFrame(results, columns=["FL Model"] + ["Model {}".format(i)
                                                      for i in range(results.shape[1] - 1)],
                     index=["Client {}".format(i) for i in range(results.shape[0])])


def highlight_max(s):
    is_max = s == s.max()
    return ['background-color: yellow' if v else '' for v in is_max]


frame.T.style.apply(highlight_max)

# As we can see, clustering improoved the accuracy for all clients by about 10%.

# In[ ]:
