#!/usr/bin/env python
# coding: utf-8
import pickle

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

from models import ConvNet, CNN, vgg16, lenet, AlexNet
from helper import ExperimentLogger, display_train_stats, display_train_stats1,display_train_stats_more
from fl_devices import Server, Client
from data_utils import split_noniid, CustomSubset
import time
from tryfennel import fennel_weighted, visualize_graph_partitions, prune_edges

torch.manual_seed(42)
np.random.seed(42)

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams.update({'font.size': 24})
# We will run experiments with the EMNIST data set of handwritten characters. We simulate a scenario with 10 clients and distribute the data among the clients in a non-iid way accoding to a dirichlet distribution parametrized with alpha=1.0 . The distribution of data is shown below.

# In[2]:


N_CLIENTS = 20
DIRICHLET_ALPHA = 0.3

data = datasets.EMNIST(root=".", split="byclass", download=True)

mapp = np.array(['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C',
                 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
                 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c',
                 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
                 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'], dtype='<U1')

idcs = np.random.permutation(len(data))
train_idcs, test_idcs = idcs[:60000], idcs[70000:80000]
train_labels = data.train_labels.numpy()

client_idcs = split_noniid(train_idcs, train_labels, alpha=DIRICHLET_ALPHA, n_clients=N_CLIENTS)

client_data = [CustomSubset(data, idcs) for idcs in client_idcs]
test_data = CustomSubset(data, test_idcs, transforms.Compose([transforms.ToTensor()]))

# In[13]:

# 修改后的图表代码
plt.figure(figsize=(10, 8))

cumulative_heights = np.zeros(N_CLIENTS)

# 为每个类别生成一个条形图
for i in range(62):
    # 为每个客户端计算当前类别的数量
    heights = [np.sum(train_labels[idc] == i) for idc in client_idcs]
    plt.bar(range(N_CLIENTS), heights, bottom=cumulative_heights,label=format(i))
    # 更新累积高度
    cumulative_heights += heights

plt.xticks(range(N_CLIENTS), [format(i) for i in range(N_CLIENTS)])
plt.subplots_adjust(left=0.13, right=0.98, top=0.98, bottom=0.1)
plt.xlabel("客户端编号")
plt.ylabel("数据量")
plt.savefig('sine_wave1.svg')
plt.show()
# Next, we simulate a clustering structure in the client population, by rotating the data for half of the first 5 clients by 180 degree. We display 10 data samples from the 1st and the 6th client for illustration.

# In[4]:
for i, client_datum in enumerate(client_data):
    if i < 3:
        client_datum.subset_transform = transforms.Compose([transforms.RandomRotation((180, 180)),
                                                            transforms.ToTensor()])
    elif i >= 3 and i < 5:
        client_datum.subset_transform = transforms.Compose([transforms.RandomRotation((90, 90)),
                                                            transforms.ToTensor()])
    elif i >= 5 and i < 8:
        client_datum.subset_transform = transforms.Compose([transforms.RandomRotation((270, 270)),
                                                            transforms.ToTensor()])
    else:
        client_datum.subset_transform = transforms.Compose([transforms.ToTensor()])

# In[5]:


clients = [Client(ConvNet, test_data, lambda x: torch.optim.SGD(x, lr=0.1, momentum=0.9), dat, idnum=i)
           for i, dat in enumerate(client_data)]
server = Server(ConvNet, test_data)
# In[6]:

'''
for client in [clients[0], clients[5]]:
    x, y = iter(client.train_loader).next()

    print("Client {}:".format(client.id))
    plt.figure(figsize=(15,1))
    for i in range(10):
        plt.subplot(1,10,i+1)
        plt.imshow(x[i,0].numpy().T, cmap="Greys")
        plt.title("Label: {}".format(mapp[y[i].item()]))
    plt.show()
'''

# Now everything is set up to run our Clustered Federated Learning algorithm. During training, we will track the mean and std client accuracies, as well as the average and maximum client update norms.

# In[7]:


COMMUNICATION_ROUNDS = 60
EPS_1 = 0.4
EPS_2 = 1.6

cfl_stats = ExperimentLogger()

cluster_indices = [np.arange(len(clients)).astype("int")]
client_clusters = [[clients[i] for i in idcs] for idcs in cluster_indices]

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
        # 将训练时间添加到字典中
        client_training_times[client.id] = training_time
        client.reset()
    print(client_training_times)
    """
    start= time.perf_counter()
    end = time.perf_counter()
    onetime = end - start
    print(onetime)
    """
    similarities = server.compute_pairwise_similarities(clients)

    import networkx as nx

    G = nx.Graph()
    for i in range(similarities.shape[0]):
        for j in range(i + 1, similarities.shape[1]):
            G.add_edge(i, j, similarity=similarities[i, j])

    prune_rate = 0.5
    G = prune_edges(G, prune_rate)
    # 使用Fennel算法进行图划

    cluster_indices_new = []

    max_norm = server.compute_max_update_norm(clients)
    mean_norm = server.compute_mean_update_norm(clients)

    # #mean_norm < EPS_1 and max_norm > EPS_2
    # if mean_norm < EPS_1 and max_norm > EPS_2 and c_round > 20:
    #     k = 3
    #     # 对于每个边缘服务器
    #     partition, cut_edges_weight, time_diff = fennel_weighted(G, k, client_training_times)
    #     print("Partition:", partition)
    #     print("Sum of cut edges' weight:", cut_edges_weight)
    #     print("Partition:", time_diff)
    #
    #     # 可视化原始图像和划分后的子图
    #     pos = nx.spring_layout(G, seed=42)
    #     visualize_graph_partitions(G, partition, pos)
    #     result = [np.array(value) for value in partition.values()]
    #
    #     cluster_indices_new = result
    #     cfl_stats.log({"split": c_round})
    #     print(cluster_indices_new)
    #     flag = c_round
    # else:
    #     cluster_indices_new = cluster_indices

    for idc in cluster_indices:
            max_norm = server.compute_max_update_norm([clients[i] for i in idc])
            mean_norm = server.compute_mean_update_norm([clients[i] for i in idc])

            if mean_norm < EPS_1 and max_norm > EPS_2 and len(idc) > 2 and c_round > 20:

                server.cache_model(idc, clients[idc[0]].W, acc_clients)

                c1, c2 = server.cluster_clients(similarities[idc][:, idc])
                cluster_indices_new += [c1, c2]

                cfl_stats.log({"split": c_round})
                print(cluster_indices_new)
                print(c_round)

            else:
                cluster_indices_new += [idc]

    # if mean_norm < EPS_1 and max_norm > EPS_2 and c_round > c_round :
    #     cluster_indices_new = cluster_indices
    # else:
    #     cluster_indices_new = cluster_indices

    cluster_indices_record = cluster_indices_new
    cluster_indices = cluster_indices_new
    client_clusters = [[clients[i] for i in idcs] for idcs in cluster_indices]
    server.aggregate_clusterwise(client_clusters)


    acc_clients = [client.evaluate() for client in clients]

    cfl_stats.log({"acc_clients": acc_clients, "mean_norm": mean_norm, "max_norm": max_norm,
                   "rounds": c_round, "clusters": cluster_indices})

    # with open('MINIST_cfl_stats_5.pkl', 'wb') as file:
    #     pickle.dump(cfl_stats, file)

    # 加载数据
    with open('MINIST_cfl_stats_1.pkl', 'rb') as file:
        loaded_cfl_stats1 = pickle.load(file)

    with open('MINIST_cfl_stats_2.pkl', 'rb') as file:
        loaded_cfl_stats2 = pickle.load(file)

    with open('MINIST_cfl_stats_3.pkl', 'rb') as file:
        loaded_cfl_stats3 = pickle.load(file)

    with open('MINIST_cfl_stats_4.pkl', 'rb') as file:
        loaded_cfl_stats4 = pickle.load(file)

    with open('MINIST_cfl_stats_5.pkl', 'rb') as file:
        loaded_cfl_stats5 = pickle.load(file)

    display_train_stats_more([loaded_cfl_stats1,loaded_cfl_stats2,loaded_cfl_stats3,loaded_cfl_stats4,loaded_cfl_stats5], EPS_1, EPS_2, COMMUNICATION_ROUNDS)

    # 使用加载的数据重新绘图
    # display_train_stats(cfl_stats, EPS_1, EPS_2, COMMUNICATION_ROUNDS)

    if c_round == COMMUNICATION_ROUNDS:
        print(acc_clients)

end = time.perf_counter()
onetime = end - start
print(onetime)

for idc in cluster_indices:
    server.cache_model(idc, clients[idc[0]].W, acc_clients)

# The training process resulted in multiple models for every client: A Federated Learning base model as well as more specialized models for the different clusters.  We can now compare their accuracies on the clients' validation sets, and assign each client the model which performed best.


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
