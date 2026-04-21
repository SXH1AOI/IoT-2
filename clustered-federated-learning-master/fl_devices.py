import random
import torch
from torch.utils.data import DataLoader
import numpy as np
from sklearn.cluster import AgglomerativeClustering, MeanShift, estimate_bandwidth
import time
from sklearn.decomposition import PCA
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(10)
random.seed(10)
import pandas as pd


def train_op(model, loader, optimizer, epochs=1):
    model.train()
    for ep in range(epochs):
        running_loss, samples = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            loss = torch.nn.CrossEntropyLoss()(model(x), y)
            running_loss += loss.item() * y.shape[0]
            samples += y.shape[0]

            loss.backward()
            optimizer.step()

    return running_loss / samples


def eval_op(model, loader):
    model.train()
    samples, correct = 0, 0

    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)

            y_ = model(x)
            _, predicted = torch.max(y_.data, 1)

            samples += y.shape[0]
            correct += (predicted == y).sum().item()

    return correct / samples


def copy(target, source):
    for name in target:
        target[name].data = source[name].data.clone()


def subtract_(target, minuend, subtrahend):
    for name in target:
        target[name].data = minuend[name].data.clone() - subtrahend[name].data.clone()


def reduce_add_average(targets, sources):
    for target in targets:
        for name in target:
            tmp = torch.mean(torch.stack([source[name].data for source in sources]), dim=0).clone()
            target[name].data += tmp


def flatten(source):
    return torch.cat([value.flatten() for value in source.values()])


def pairwise_angles(sources):
    angles = torch.zeros([len(sources), len(sources)])
    for i, source1 in enumerate(sources):
        for j, source2 in enumerate(sources):
            s1 = flatten(source1)
            s2 = flatten(source2)
            angles[i, j] = torch.sum(s1 * s2) / (torch.norm(s1) * torch.norm(s2) + 1e-12)

    return angles.numpy()


def pairwise_angles_pca(weights):
    # 归一化权重矩阵的每一行，使之成为单位向量
    # weights的每一行是一个样本的特征向量
    normed_weights = weights / np.linalg.norm(weights, axis=1, keepdims=True)

    # 计算归一化权重矩阵的点积，得到余弦相似度矩阵
    cosine_similarity_matrix = np.dot(normed_weights, normed_weights.T)

    # 确保余弦相似度矩阵的对角线元素为1，非对角线元素范围在[0, 1]
    # 防止由于浮点精度问题导致的数值不准确
    np.fill_diagonal(cosine_similarity_matrix, 1)
    cosine_similarity_matrix = np.clip(cosine_similarity_matrix, -1, 1)

    # 通过余弦相似度计算夹角的度数
    angles = np.arccos(cosine_similarity_matrix)

    # 将角度从弧度转换为度
    angles = np.degrees(angles)

    # 返回每对权重之间的角度矩阵
    return angles


class FederatedTrainingDevice(object):
    def __init__(self, model_fn, data):
        self.model = model_fn().to(device)
        self.data = data
        self.W = {key: value for key, value in self.model.named_parameters()}

    def evaluate(self, loader=None):
        return eval_op(self.model, self.eval_loader if not loader else loader)

    def evaluate_test(self, loader=None):
        return eval_op(self.model, self.test_loader if not loader else loader)


class Client(FederatedTrainingDevice):
    def __init__(self, model_fn, test_data, optimizer_fn, data, idnum, batch_size=128, train_frac=0.8):
        super().__init__(model_fn, data)
        self.optimizer = optimizer_fn(self.model.parameters())

        self.data = data
        n_train = int(len(data) * train_frac)
        n_eval = len(data) - n_train
        data_train, data_eval = torch.utils.data.random_split(self.data, [n_train, n_eval])
        data_global_eval = test_data
        self.train_loader = DataLoader(data_train, batch_size=batch_size, shuffle=True)
        self.eval_loader = DataLoader(data_eval, batch_size=batch_size, shuffle=False)
        self.test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

        self.id = idnum
        self.teacher_loss = {}
        self.teacher_reward = {}

        self.dW = {key: torch.zeros_like(value) for key, value in self.model.named_parameters()}
        self.W_old = {key: torch.zeros_like(value) for key, value in self.model.named_parameters()}
        # print(self.dW)
    def greedy(self, review_context, business_context):

        teacher_loss = self.teacher_loss  # 示例数据
        teacher_reward = self.teacher_reward  #
        p = 3
        B = 1  # 预算限制，即要选择的评论数量

        # 初始化business_context的reward
        business_context['quality'] = 0.0

        # 计算初始的mar_quality
        for idx, row in review_context.iterrows():
            user_quality = teacher_loss.get(row['client_id'], 0)  # 使用teacher_loss获取quality
            review_context.at[idx, 'mar_quality'] = user_quality

        for idx, row in business_context.iterrows():
            for idx2, row2 in review_context.iterrows():
                if row['cluster_id'] == row2['cluster_id']:
                    business_reward = teacher_loss.get(row2['client_id'], 0)
                    business_context.at[idx, 'quality'] = (business_context.at[
                                                               idx, 'quality'] + business_reward)

        print(review_context)
        print(business_context)
        selected_review = pd.DataFrame()
        selected_bus = ''

        for k in range(B):
            if selected_bus:
                marg_recomp = review_context[review_context['cluster_id'] == selected_bus]
                for idx, row in marg_recomp.iterrows():
                    temp1 = teacher_reward.get(row['client_id'], 0) * 10
                    temp2 = business_context.loc[business_context['cluster_id'] == row['cluster_id'], 'quality'].values
                    review_context.at[idx, 'mar_quality'] = (temp1 ** p + temp2 ** p) ** (1 / p) - temp1
            max_mar_value = review_context['mar_quality'].max()
            max_mar_index = review_context['mar_quality'].idxmax()
            selected_bus = review_context.at[max_mar_index, 'client_id']

            selected_review = selected_review.append(review_context.loc[max_mar_index])

            review_context = review_context.drop(max_mar_index)

        print(selected_review)
        return selected_review

    def update_teacher_loss(self, teacher_client):
        """
        更新教师模型的损失值。需要提供教师模型。
        """
        teacher_model = teacher_client.model
        self.model.eval()
        teacher_model.eval()
        loss_fn = torch.nn.CrossEntropyLoss()

        total_loss = 0
        total_samples = 0

        # 计算教师模型在当前客户端数据上的损失
        with torch.no_grad():
            for data, target in self.train_loader:
                data, target = data.to(device), target.to(device)
                output = teacher_model(data)
                loss = loss_fn(output, target)
                total_loss += loss.item() * data.size(0)
                total_samples += data.size(0)

        average_loss = total_loss / total_samples
        if average_loss == 0:
            self.teacher_loss[teacher_client.id] = 100
        else:
            self.teacher_loss[teacher_client.id] = 1 / average_loss

    import time
    def compute_weight_update(self, epochs, loader=None):
        copy(target=self.W_old, source=self.W)
        self.optimizer.param_groups[0]["lr"] *= 0.99

        start_time = time.time()
        train_stats = train_op(self.model, self.train_loader if not loader else loader, self.optimizer, epochs)
        end_time = time.time()

        training_time = end_time - start_time
        subtract_(target=self.dW, minuend=self.W, subtrahend=self.W_old)

        self.cW = {'fc1': self.dW.get('fc1.weight')}
        self.cW = {'fc2': self.dW.get('fc1.bias')}

        return train_stats, training_time

    def reset(self):
        copy(target=self.W, source=self.W_old)

    def synchronize_with_server(self, server):
        copy(target=self.W, source=server.W)

    def compute_weight_update_new(self, epochs, loader=None, teacher_client=None):

        teacher_model = teacher_client.model
        before_acc = self.evaluate_test()
        copy(target=self.W_old, source=self.W)
        self.optimizer.param_groups[0]["lr"] *= 0.99
        start_time = time.time()
        # 定义损失函数和超参数
        student_loss_fn = torch.nn.CrossEntropyLoss()
        divergence_loss_fn = torch.nn.KLDivLoss(reduction='batchmean')
        temp = 2  # 温度
        alpha = 0.5  # 两种损失的平衡系数

        losses = []
        for epoch in range(epochs):
            for data, targets in self.train_loader:
                # Get data to cuda if possible
                data = data.to(device)
                targets = targets.to(device)

                # forward
                with torch.no_grad():
                    teacher_preds = teacher_model(data)

                student_preds = self.model(data)
                student_loss = student_loss_fn(student_preds, targets)

                teacher_loss = student_loss_fn(teacher_preds, targets)

                ditillation_loss = divergence_loss_fn(
                    F.log_softmax(student_preds / temp, dim=1),
                    F.softmax(teacher_preds / temp, dim=1)
                )

                alpha = teacher_loss / (student_loss + teacher_loss)

                loss = student_loss + (1 - alpha) * ditillation_loss
                losses.append(loss.item())

                # backward
                self.optimizer.zero_grad()
                loss.backward()

                self.optimizer.step()
        end_time = time.time()
        avg_loss = sum(losses) / len(losses)
        training_time = end_time - start_time
        subtract_(target=self.dW, minuend=self.W, subtrahend=self.W_old)

        after_acc = self.evaluate_test()

        self.teacher_reward[teacher_client.id] = after_acc - before_acc
        print(self.teacher_reward)
        return avg_loss, training_time


class Server(FederatedTrainingDevice):
    def __init__(self, model_fn, data):
        super().__init__(model_fn, data)
        self.loader = DataLoader(self.data, batch_size=128, shuffle=False)
        self.model_cache = []

    def select_clients(self, clients, frac=1.0):
        if frac == 1.0: return clients
        return random.sample(clients, int(len(clients) * frac))

    def aggregate_weight_updates(self, clients):
        reduce_add_average(target=self.W, sources=[client.dW for client in clients])

    def compute_pairwise_similarities(self, clients):
        start_time = time.time()
        a = pairwise_angles([client.cW for client in clients])
        end_time = time.time()
        print(end_time-start_time)
        return a

    def compute_old_pairwise_similarities(self, clients):
        start_time = time.time()
        a = pairwise_angles([client.dW for client in clients])
        end_time = time.time()
        print(end_time-start_time)
        return a

    def compute_pairwise_similarities_pac(self, clients):
        all_weights = []

        # 遍历每个客户端
        for client in clients:
            # 检查 client.cW 是否为字典
            if isinstance(client.dW, dict):
                # 压平字典中的所有张量
                flat_weight = torch.cat([value.flatten() for value in client.dW.values()])

                # 如果张量在 GPU 上，则将其移至 CPU
                if flat_weight.is_cuda:
                    flat_weight = flat_weight.cpu()

                # 将张量转换为 NumPy 数组
                flat_weight = flat_weight.numpy()
            else:
                raise TypeError("client.cW must be a dictionary of PyTorch tensors.")

            # 将 NumPy 数组添加到权重列表
            all_weights.append(flat_weight)

        # 将权重列表转换为 NumPy 矩阵
        weight_matrix = np.vstack(all_weights)

        # 初始化 PCA
        pca = PCA(n_components=0.95)  # 保留 95% 的方差

        # 训练 PCA 模型并应用变换
        compressed_weights = pca.fit_transform(weight_matrix)

        # 计算降维后的权重之间的相似度
        a = pairwise_angles_pca(compressed_weights)

        return a

    def cluster_clients(self, S):
        clustering = AgglomerativeClustering(affinity="precomputed", linkage="complete").fit(-S)
        print(clustering.labels_)
        c1 = np.argwhere(clustering.labels_ == 0).flatten()
        c2 = np.argwhere(clustering.labels_ == 1).flatten()
        return c1, c2

    def cluster_clients_mean(self, S):
        # 使用MeanShift估计带宽，这里使用所有数据点来估计带宽
        bandwidth = estimate_bandwidth(S, quantile=0.2)

        # 创建MeanShift实例并进行拟合
        clustering = MeanShift(bandwidth=bandwidth).fit(S)
        print(clustering.labels_)

        # 返回所有簇的标签
        return clustering.labels_

    def aggregate_clusterwise(self, client_clusters):
        for cluster in client_clusters:
            reduce_add_average(targets=[client.W for client in cluster],
                               sources=[client.dW for client in cluster])

    def aggregate_all(self, client_clusters, clients):
        # 簇内聚合
        representative_clients = []
        for cluster in client_clusters:
            reduce_add_average(targets=[client.W for client in cluster],
                               sources=[client.dW for client in cluster])
            # 记录每个簇的代表性客户端（假设是簇中的第一个客户端）
            representative_clients.append(cluster[0])

        # 簇间聚合
        aggregated_model = None
        num_clusters = len(representative_clients)

        for client in representative_clients:
            if aggregated_model is None:
                aggregated_model = {name: value.clone() for name, value in client.W.items()}
            else:
                for name in aggregated_model:
                    aggregated_model[name] += client.W[name]

        for name in aggregated_model:
            aggregated_model[name] /= num_clusters

        # 更新所有客户端的模型
        for client in clients:  # 遍历所有客户端
            for name in aggregated_model:
                client.W[name].data = aggregated_model[name].data.clone()

    def compute_max_update_norm(self, cluster):
        return np.max([torch.norm(flatten(client.dW)).item() for client in cluster])

    def compute_mean_update_norm(self, cluster):
        return torch.norm(torch.mean(torch.stack([flatten(client.dW) for client in cluster]),
                                     dim=0)).item()

    def cache_model(self, idcs, params, accuracies):
        self.model_cache += [(idcs,
                              {name: params[name].data.clone() for name in params},
                              [accuracies[i] for i in idcs])]
