import networkx as nx
import heapq

# def fennel_weighted(G, k,client_training_times, alpha=1.5):
#     partition = {i: [] for i in range(k)}
#     load = [0] * k
#     cut_edges_weight = 0
#
#     for node in G.nodes():
#         # 计算每个分区的增益
#         gain = [0] * k
#         for neighbor in G.neighbors(node):
#             weight = G.edges[node, neighbor].get('weight', 1)
#             for part, nodes in partition.items():
#                 if neighbor in nodes:
#                     gain[part] += weight
#
#         # 根据Fennel启发式计算分数
#         score = [gain[i] - (alpha * G.degree(node, weight='weight') * load[i] / (G.number_of_nodes() / k)) for i in range(k)]
#
#         # 将节点分配到具有最高分数的分区
#         best_partition = heapq.nlargest(1, range(len(score)), key=lambda i: score[i])[0]
#         partition[best_partition].append(node)
#         load[best_partition] += 1
#
#         # 更新边界边的权重
#         for neighbor in G.neighbors(node):
#             if neighbor not in partition[best_partition]:
#                 cut_edges_weight += G.edges[node, neighbor].get('weight', 1)
#
#     return partition, cut_edges_weight

def fennel_weighted(G, k, client_training_times, alpha=1.5, beta=0.5):
    def training_time_difference(cluster):
        if len(cluster) == 0:
            return 0
        max_time = max(client_training_times[client] for client in cluster)
        min_time = min(client_training_times[client] for client in cluster)
        return max_time - min_time
    def calculate_score(node, k, G, gain, load, client_training_times, alpha, beta):
        cluster_load = [sum(client_training_times[client] for client in load[i]) for i in range(k)]
        max_cluster_load = max(cluster_load)

        # 计算子图中训练时间最长和最短的客户端之间的时间差

        score = [
            gain[i] - alpha * len(load[i]) - beta * training_time_difference(load[i])
            for i in range(k)
        ]
        return score

    partition = {i: [] for i in range(k)}
    load = {i: [] for i in range(k)}
    cut_edges_weight = 0
    time_diff = [0] * k

    for node in G.nodes():
        gain = [0] * k
        for neighbor in G.neighbors(node):
            weight = G.edges[node, neighbor].get('weight', 1)
            for part, nodes in partition.items():
                if neighbor in nodes:
                    gain[part] += weight

        score = calculate_score(node, k, G, gain, load, client_training_times, alpha, beta)
        best_partition = heapq.nlargest(1, range(len(score)), key=lambda i: score[i])[0]
        partition[best_partition].append(node)
        load[best_partition].append(node)

        for neighbor in G.neighbors(node):
            if neighbor not in partition[best_partition]:
                cut_edges_weight += G.edges[node, neighbor].get('weight', 1)
        # 计算每个子图的时间差并存储在time_diff中
        for i in range(k):
            time_diff[i] = training_time_difference(load[i])

    return partition, cut_edges_weight, time_diff


# 示例带权重边的图数据
import networkx as nx
import heapq
import matplotlib.pyplot as plt

# ... 之前的 fennel_weighted 函数代码 ...

def visualize_graph_partitions(G, partition, pos=None):
    plt.figure(figsize=(12, 6))

    # 绘制原始图像
    plt.subplot(1, 2, 1)
    plt.title("Original Graph")
    nx.draw(G, pos=pos, with_labels=True, node_color='lightblue', edge_color='gray', node_size=800)

    # 绘制划分后的子图
    plt.subplot(1, 2, 2)
    plt.title("Partitioned Graph")
    colors = ['lightblue', 'salmon', 'lightgreen', 'yellow', 'purple']
    for i, nodes in partition.items():
        nx.draw_networkx_nodes(G, pos=pos, nodelist=nodes, node_color=colors[i % len(colors)], node_size=800)
        nx.draw_networkx_labels(G, pos=pos, labels={n: n for n in nodes})
    nx.draw_networkx_edges(G, pos=pos, edge_color='gray')

    plt.show()

# 示例带权重边的图数据
def prune_edges(G, prune_rate):
    edges_sorted_by_similarity = sorted(G.edges(data=True), key=lambda x: x[2]['similarity'])
    num_edges_to_remove = int(prune_rate * len(edges_sorted_by_similarity))
    to_remove = edges_sorted_by_similarity[:num_edges_to_remove]
    G.remove_edges_from([(u, v) for u, v, _ in to_remove])
    return G

import random
import networkx as nx
import itertools

#
# # 生成一个包含20个节点的完全连接的图
# G = nx.Graph()
# nodes = list(range(20))
# random.seed(1)
# for node_pair in itertools.combinations(nodes, 2):
#     similarity = round(random.uniform(0.4, 0.8), 1)
#     G.add_edge(node_pair[0], node_pair[1], similarity=similarity)
#
# # 剪枝操作
# prune_rate = 0.5
# G = prune_edges(G, prune_rate)
# # 使用Fennel算法进行图划
# k = 3
# partition, cut_edges_weight = fennel_weighted(G, k)
# print("Partition:", partition)
# print("Sum of cut edges' weight:", cut_edges_weight)
#
# # 可视化原始图像和划分后的子图
# pos = nx.spring_layout(G, seed=42)
# visualize_graph_partitions(G, partition, pos)

