# -*- coding: utf-8 -*-
"""
Created on Fri May  4 12:11:55 2018

@author: Lixing Chen
"""
# import data
import pickle
import get_context_space
import counter_quality as cq
import pandas as pd
import numpy as np
from numpy.linalg import inv
import greedy_algorithm as ga
from datetime import timedelta
import system_reward

import scipy.io

load_data = pickle.load(open("save.p", "rb"))
business_context = load_data[0]
user_context = load_data[1]
review_context = load_data[2]

user_context['quality'] = user_context['total_quality'] / user_context['review_times']
# fan_norm = (np.array(user_context['fans']) - min(user_context['fans'])) / (max(user_context['fans'])-min(user_context['fans']))*50+1
user_context['fan_norm'] = [min([i, 30]) + 1 for i in user_context['fans']]
user_context['quality'] = user_context[['quality', 'fan_norm']].prod(axis=1)
user_context['ora_quality'] = user_context['quality']
user_context['est_quality'] = [0.0] * user_context['quality'].shape[0]

A = np.array([[1, 0], [0, 1]])
b = np.array([[0], [0]])
theta = np.matmul(A, b)
user_context['matrix_A'] = [A] * user_context['quality'].shape[0]
user_context['matrix_b'] = [b] * user_context['quality'].shape[0]
user_context['matrix_theta'] = [theta] * user_context['quality'].shape[0]
user_context['LinUCB_p'] = [0.0] * user_context['quality'].shape[0]
user_context['UCB_total_quality'] = [0.0] * user_context['quality'].shape[0]
user_context['UCB_total_count'] = [1] * user_context['quality'].shape[0]

LinUCB_alpha = 0.7
for idx, x in review_context.iterrows():
    user_id = x['user_id']
    fan_norm = user_context.loc[user_context['user_id'] == user_id, 'fan_norm']
    review_context.ix[idx, 'quality'] = review_context.ix[idx, 'quality'] * fan_norm.values

review_context['mar_quality'] = review_context['quality']

user_context['p_elite_idx'] = [0] * user_context['quality'].shape[0]
user_context['p_fans_idx'] = [0] * user_context['quality'].shape[0]
context_space = get_context_space.get_context_space()

for idx, x in user_context.iterrows():
    elite_value = x['elite']
    fans_value = x['fans']
    for iidx, ix in context_space.iterrows():
        if elite_value in ix['elite']:
            elite_idx = iidx
        if fans_value in ix['fans']:
            fans_idx = iidx
    user_context.ix[idx, 'p_elite_idx'] = elite_idx
    user_context.ix[idx, 'p_fans_idx'] = fans_idx

arrived_arm_num = 0

B = 10
T = 200
t = 0
D = 2
alpha = 1
par = 2 * alpha / (3 * alpha + D) / 3

dimension = context_space.count()
counters = np.full((dimension.values), 0.0)
quality = np.full((dimension.values), 0.0)
p_est_quality = np.full((dimension.values), 0.0)

sys_reward = [0.0] * T
cum_sys_reward = [0.0] * T

while (t < T):
    K = (t + 1) ** (par)
    review_context_cur = review_context.iloc[arrived_arm_num: arrived_arm_num + 100]
    review_context_cur_copy = review_context_cur.copy()
    user_id_unique = np.unique(review_context_cur['user_id'])
    business_id_unique = np.unique(review_context_cur['business_id'])
    user_context_cur = user_context.loc[user_context['user_id'].isin(user_id_unique)]
    business_context_cur = business_context.loc[business_context['business_id'].isin(business_id_unique)]

    selected_review = pd.DataFrame()
    selected_review_explore = pd.DataFrame()
    selected_review_exploit = pd.DataFrame()
    k = 0

    ## explore
    for idx, x in review_context_cur.iterrows():
        if k < B:
            user_id = x['user_id']
            elite_idx = int(user_context_cur.loc[user_context_cur['user_id'] == user_id, 'p_elite_idx'].values)
            fans_idx = int(user_context_cur.loc[user_context_cur['user_id'] == user_id, 'p_fans_idx'].values)
            if (counters[elite_idx, fans_idx] < K):
                selected_review_explore = selected_review_explore.append(x)
                review_context_cur = review_context_cur.drop(idx)
                k = k + 1

    for idx, x in user_context_cur.iterrows():
        elite_idx = int(x['p_elite_idx'])
        fans_idx = int(x['p_fans_idx'])
        user_context_cur.ix[idx, 'est_quality'] = p_est_quality[elite_idx, fans_idx]

    ## exploit
    if k < B:
        user_context_cur['quality'] = user_context_cur['est_quality']
        selected_review_exploit = ga.greedy_solu(user_context_cur, review_context_cur, business_context_cur, B - k)

    selected_review = selected_review_explore.append(selected_review_exploit)
    (counter_cur, quality_cur) = cq.get_counter_quality(selected_review, user_context_cur, context_space)
