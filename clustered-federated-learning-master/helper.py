from IPython.display import clear_output
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
class ExperimentLogger:
    def log(self, values):
        for k, v in values.items():
            if k not in self.__dict__:
                self.__dict__[k] = [v]
            else:
                self.__dict__[k] += [v]

    def save_all_clients_accuracy_to_excel(self, filename):
        if 'acc_clients' not in self.__dict__:
            print("No accuracy data for clients logged.")
            return

        # 创建DataFrame来存储所有客户端的精度数据
        data = {'Round': []}
        for round_index, accs in enumerate(self.acc_clients):
            for client_index, acc in enumerate(accs):
                client_key = f'Client {client_index}'
                if client_key not in data:
                    data[client_key] = []
                data[client_key].append(acc)
            data['Round'].append(round_index + 1)

        df = pd.DataFrame(data)

        # 保存到Excel
        df.to_excel(filename, index=False)
        print(f"All clients' accuracy data saved to {filename}.")

    def save_client_0_accuracy_to_excel(self, filename):
        # 检查是否有客户端精度数据
        if 'acc_clients' not in self.__dict__:
            print("No accuracy data for clients logged.")
            return

        # 提取客户端0的精度数据
        client_0_accs = [round_data[0] for round_data in self.acc_clients]

        # 创建DataFrame
        client_0_accs_df = pd.DataFrame({
            'Round': range(1, len(client_0_accs) + 1),
            'Accuracy': client_0_accs
        })

        # 保存到Excel
        client_0_accs_df.to_excel(filename, index=False)
        print(f"Client 0 accuracy data saved to {filename}.")

def display_train_stats1(cfl_stats, communication_rounds):
    clear_output(wait=True)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    color_map = plt.cm.get_cmap('tab10')
    for i in range(len(cfl_stats.acc_clients)):
        color = color_map(i % 10)  # 使用tab10调色板，循环使用颜色
        plt.plot(cfl_stats.rounds, cfl_stats.acc_clients[i], color=color)

    if "split" in cfl_stats.__dict__:
        for s in cfl_stats.split:
            plt.axvline(x=s, linestyle="-", color="k", label=r"Split")

    plt.text(x=communication_rounds, y=1, ha="right", va="top",
             s="Clusters: {}".format([x.tolist() for x in cfl_stats.clusters[-1]]))

    plt.xlabel("Communication Rounds")
    plt.ylabel("Accuracy")

    plt.xlim(0, communication_rounds)
    plt.ylim(0, 1)

    plt.show()


def display_train_stats_single_client(cfl_stats, eps_1, eps_2, communication_rounds):
    clear_output(wait=True)

    plt.figure(figsize=(6, 4))  # 调整画布大小
    client_id = 0

    # 绘制第一个客户端的精度
    acc_client = np.array([acc[client_id] for acc in cfl_stats.acc_clients])
    plt.plot(cfl_stats.rounds, acc_client, color="C0")

    plt.xlabel("Communication Rounds")
    plt.ylabel(f"Accuracy of Client {client_id}")
    plt.title(f"Client {client_id} Accuracy Over Rounds")
    plt.xlim(0, communication_rounds)
    plt.ylim(0, 1)

    plt.show()

def display_train_stats(cfl_stats, eps_1, eps_2, communication_rounds):
    clear_output(wait=True)
    
    plt.figure(figsize=(12,4))
    
    plt.subplot(1,2,1)
    acc_mean = np.mean(cfl_stats.acc_clients, axis=1)
    acc_std = np.std(cfl_stats.acc_clients, axis=1)
    plt.plot(cfl_stats.rounds, acc_mean, color="C0")
    
    if "split" in cfl_stats.__dict__:
        for s in cfl_stats.split:
            plt.axvline(x=s, linestyle="-", color="k", label=r"Split")
    
    
    plt.text(x=communication_rounds, y=1, ha="right", va="top", 
             s="Clusters: {}".format([x.tolist() for x in cfl_stats.clusters[-1]]))
    
    plt.xlabel("Communication Rounds")
    plt.ylabel("Accuracy")
    
    plt.xlim(0, communication_rounds)
    plt.ylim(0,1)
    
    plt.subplot(1,2,2)
    
    plt.plot(cfl_stats.rounds, cfl_stats.mean_norm, color="C1", label=r"$\|\sum_i\Delta W_i \|$")
    plt.plot(cfl_stats.rounds, cfl_stats.max_norm, color="C2", label=r"$\max_i\|\Delta W_i \|$")
    
    plt.axhline(y=eps_1, linestyle="--", color="k", label=r"$\varepsilon_1$")
    plt.axhline(y=eps_2, linestyle=":", color="k", label=r"$\varepsilon_2$")

    if "split" in cfl_stats.__dict__:
        for s in cfl_stats.split:
            plt.axvline(x=s, linestyle="-", color="k", label=r"Split")

    plt.xlabel("Communication Rounds")
    plt.legend()
    
    plt.xlim(0, communication_rounds)
    #plt.ylim(0, 2)
    
    plt.show()

def display_train_stats_single_client(cfl_stats, eps_1, eps_2, communication_rounds):
    clear_output(wait=True)

    plt.figure(figsize=(6, 4))  # 调整画布大小
    client_id = 0

    # 绘制第一个客户端的精度
    acc_client = np.array([acc[client_id] for acc in cfl_stats.acc_clients])
    plt.plot(cfl_stats.rounds, acc_client, color="C0")

    plt.xlabel("Communication Rounds")
    plt.ylabel(f"Accuracy of Client {client_id}")
    plt.title(f"Client {client_id} Accuracy Over Rounds")
    plt.xlim(0, communication_rounds)
    plt.ylim(0, 1)

    plt.show()

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams.update({'font.size': 15})
def display_train_stats_more(cfl_stats_list, eps_1, eps_2, communication_rounds):
    plt.figure(figsize=(10,8))
    legend_labels = ["GCFL-part", "GCFL-all", "CFL-part", "CFL-all", "Fedavg"]  # Custom labels

    # Accuracy subplot
    for index, cfl_stats in enumerate(cfl_stats_list):
        acc_mean = np.mean(cfl_stats.acc_clients, axis=1)
        plt.plot(cfl_stats.rounds, acc_mean, label=legend_labels[index])  # Use custom label

    plt.xlabel("训练轮次")
    plt.ylabel("精度")
    plt.legend()
    plt.xlim(0, communication_rounds)
    plt.ylim(0, 1)
    plt.legend(loc='upper left')  # Move legend to the left side
    plt.savefig('sine_wave2.svg')
    plt.show()

