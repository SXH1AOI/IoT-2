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
from helper import ExperimentLogger, display_train_stats_single_client,display_train_stats, display_train_stats1,display_train_stats_more
from fl_devices import Server, Client
from data_utils import split_noniid, CustomSubset,split_noniid_modified
import time
from tryfennel import fennel_weighted, visualize_graph_partitions, prune_edges

torch.manual_seed(42)
np.random.seed(42)
import random
random.seed(2)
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
train_idcs, test_idcs = idcs[:60000], idcs[20000:30000]
train_labels = np.array(data.targets)
train_idcs_1 = idcs[:5000]

client_idcs = split_noniid_modified(train_idcs, train_idcs_1, train_labels, DIRICHLET_ALPHA, n_clients=N_CLIENTS)

client_data = [CustomSubset(data, idcs) for idcs in client_idcs]
test_data = CustomSubset(data, test_idcs, transforms.Compose([transforms.ToTensor()]))

# In[13]:

# 修改后的图表代码
plt.figure(figsize=(8, 5))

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


COMMUNICATION_ROUNDS = 80
EPS_1 = 0.4
EPS_2 = 1.6

cfl_stats = ExperimentLogger()

cluster_indices = [np.arange(len(clients)).astype("int")]
client_clusters = [[clients[i] for i in idcs] for idcs in cluster_indices]
cluster_indices_record = [np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])]
array_to_compare = [np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19])]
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
    # np.array_equal(cluster_indices_record, array_to_compare) or c_round < 50
    if np.array_equal(cluster_indices_record, array_to_compare) or c_round < 15:
        if c_round < 10:
            for client in participating_clients:
                train_stats, training_time = client.compute_weight_update(epochs=1)
                client_training_times[client.id] = training_time
                # 将训练时间添加到字典中
                client.reset()
        else:
            for client in participating_clients:
                if client.id == 0:
                    train_stats, training_time = client.compute_weight_update(epochs=1)
                    client_training_times[client.id] = training_time
                    # 将训练时间添加到字典中
                    client.reset()
    else:
        for client in participating_clients:
            choose_client = 0
            # 检查客户端 ID 是否为 0
            if client.id == choose_client:
                if flag_random == 0:
                    array1 = cluster_indices_record[0]
                    array2 = cluster_indices_record[1]
                    array3 = cluster_indices_record[2]
                    array4 = cluster_indices_record[3]
                    num_array1 = sum(np.isin(array1, list(client.teacher_loss.keys())))
                    num_array2 = sum(np.isin(array2, list(client.teacher_loss.keys())))
                    num_array3 = sum(np.isin(array3, list(client.teacher_loss.keys())))
                    num_array4 = sum(np.isin(array3, list(client.teacher_loss.keys())))
                    # 筛选出满足条件的数组
                    eligible_arrays = []
                    cluster_indices = []
                    K = 4
                    if num_array1 < K and choose_client not in array1:
                        eligible_arrays.append(array1)
                    if num_array2 < K and choose_client not in array2:
                        eligible_arrays.append(array2)
                    if num_array3 < K and choose_client not in array3:
                        eligible_arrays.append(array3)
                    if num_array4 < K and choose_client not in array4:
                        eligible_arrays.append(array4)

                    if choose_client not in array1:
                        cluster_indices.append(array1)
                    if choose_client not in array2:
                        cluster_indices.append(array2)
                    if choose_client not in array3:
                        cluster_indices.append(array3)
                    if choose_client not in array4:
                        cluster_indices.append(array4)

                    review_context = pd.DataFrame()
                    business_context = pd.DataFrame()

                    review_data = []
                    for cluster_idx, client_ids in enumerate(cluster_indices):
                        for client_id in client_ids:
                            review_data.append({'client_id': client_id, 'cluster_id': cluster_idx})
                    review_context = pd.DataFrame(review_data)
                    # 构建 business_context
                    # 假设每个聚类是一个"business"，这里我们使用聚类索引作为business_id
                    business_context = pd.DataFrame({'cluster_id': range(len(cluster_indices))})

                    # 如果有符合条件的数组
                    if eligible_arrays:
                        # 随机选择一个数组
                        chosen_array = random.choice(eligible_arrays)
                        filtered_elements = [x for x in chosen_array if x not in client.teacher_loss]
                        # 筛选出不在 dict_keys 中的元素
                        while not filtered_elements:
                            chosen_array = random.choice(eligible_arrays)
                            filtered_elements = [x for x in chosen_array if x not in client.teacher_loss]

                        teacher_client = random.choice([client for client in clients if client.id in filtered_elements])

                        # 对客户端 0 使用 compute_weight_update_new 方法
                        train_stats, training_time = client.compute_weight_update_new(epochs=epoch,
                                                                                      teacher_client=teacher_client)
                        client_training_times[client.id] = training_time
                        client.update_teacher_loss(teacher_client)

                    else:

                        print("exploit")
                        # 构建 review_context
                        top_n = client.greedy(review_context=review_context, business_context=business_context)
                        for client_ex in clients:
                            if client_ex.id in top_n['client_id'].values:
                                teacher_client = client_ex
                        print(teacher_client.id)
                        train_stats, training_time = client.compute_weight_update_new(epochs=epoch,
                                                                                      teacher_client=teacher_client)
                        client_training_times[client.id] = training_time
                        client.update_teacher_loss(teacher_client)
                    print(client.teacher_loss)
                else:
                    teacher_client = random.choice([client for client in clients if client.id != choose_client])

                    # 对客户端 0 使用 compute_weight_update_new 方法
                    train_stats, training_time = client.compute_weight_update_new(epochs=1,
                                                                                  teacher_client=teacher_client)
                    client_training_times[client.id] = training_time
            else:
                # 对其他客户端使用正常的 compute_weight_update 方法
                train_stats, training_time = client.compute_weight_update(epochs=1)
                client_training_times[client.id] = training_time

            # 将训练时间添加到字典中
            client.reset()
    """
    start= time.perf_counter()
    end = time.perf_counter()
    onetime = end - start
    print(onetime)
    """
    # 使用Fennel算法进行图划

    cluster_indices_new = []

    max_norm = server.compute_max_update_norm(clients)
    mean_norm = server.compute_mean_update_norm(clients)

    # # mean_norm < EPS_1 and max_norm > EPS_2
    # if mean_norm < EPS_1 and max_norm > EPS_2 and 60 > c_round > 40:
    #     k = 4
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
    #     cluster_indices_new = cluster_indices_record

    if c_round == 10:
        cluster_indices_new = [np.array([0]), np.array([2, 3, 4, 5, 6, 7]), np.array([8, 9, 10, 11, 12, 13]),
                               np.array([14, 15, 16, 17, 18, 19])]
    else:
        cluster_indices_new = cluster_indices_record

    cluster_indices_record = cluster_indices_new
    cluster_indices = cluster_indices_new
    client_clusters = [[clients[i] for i in idcs] for idcs in cluster_indices]
    server.aggregate_clusterwise(client_clusters)

    acc_clients = [client.evaluate_test() for client in clients]

    cfl_stats.log({"acc_clients": acc_clients, "mean_norm": mean_norm, "max_norm": max_norm,
                   "rounds": c_round, "clusters": cluster_indices})

    # 使用加载的数据重新绘图
    display_train_stats_single_client(cfl_stats, EPS_1, EPS_2, COMMUNICATION_ROUNDS)

    if c_round == COMMUNICATION_ROUNDS:
        print(acc_clients)
        excel_filename = 'C:/Users/lty/Desktop/client_0_accuracy.xlsx'
        cfl_stats.save_client_0_accuracy_to_excel(excel_filename)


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
