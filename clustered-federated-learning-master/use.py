import pickle
import pandas as pd
from helper import ExperimentLogger
cfl_stats = ExperimentLogger()

# 步骤1: 从pickle文件中加载数据
with open('MINIST_cfl_stats_5.pkl', 'rb') as file:
    cfl_stats = pickle.load(file)

cfl_stats.save_all_clients_accuracy_to_excel('5.xlsx')
