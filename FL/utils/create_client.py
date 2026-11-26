import torch
import copy

# 导入自定义的差分隐私优化器 DPAdam_Optimizer
from utils.dp_optimizer import DPAdam_Optimizer

# 创建普通客户端的函数
def create_clients(num_of_clients, lr, model):
    """
    此函数用于创建指定数量的客户端，每个客户端都有自己的模型、优化器和损失函数。

    参数:
    num_of_clients (int): 要创建的客户端数量。
    lr (float): 学习率，用于优化器。
    model (torch.nn.Module): 基础模型，每个客户端的模型将从这个基础模型复制而来。

    返回:
    tuple: 包含三个列表，分别是客户端模型列表、客户端优化器列表和客户端损失函数列表。
    """
    # 初始化存储客户端模型、优化器和损失函数的列表
    clients_list = []
    clients_optimizer_list = []
    clients_criterion_list = []
    # 循环创建指定数量的客户端
    for i in range(num_of_clients):
        # 复制基础模型，为每个客户端创建独立的模型
        clients_list.append(copy.deepcopy(model))
        # 为每个客户端创建交叉熵损失函数
        clients_criterion_list.append(torch.nn.CrossEntropyLoss())
        # 为每个客户端的模型创建随机梯度下降（SGD）优化器
        clients_optimizer_list.append(torch.optim.SGD(clients_list[i].parameters(), lr=lr))

    return clients_list, clients_optimizer_list, clients_criterion_list

# 创建带有差分隐私的客户端的函数
def create_clients_with_dp(num_of_clients, lr, model, momentum, max_norm, sigma, batch_size_of_each_clients):
    """
    此函数用于创建指定数量的带有差分隐私的客户端，每个客户端都有自己的模型、优化器和损失函数。

    参数:
    num_of_clients (int): 要创建的客户端数量。
    lr (float): 学习率，用于优化器。
    model (torch.nn.Module): 基础模型，每个客户端的模型将从这个基础模型复制而来。
    momentum (float): 优化器的动量参数。
    max_norm (float): 梯度裁剪的最大范数。
    sigma (float): 差分隐私的噪声乘数。
    batch_size_of_each_clients (list): 每个客户端的批量大小列表。

    返回:
    tuple: 包含三个列表，分别是客户端模型列表、客户端优化器列表和客户端损失函数列表。
    """
    # 初始化存储客户端模型、优化器和损失函数的列表
    clients_list = []
    clients_optimizer_list = []
    clients_criterion_list = []
    # 循环创建指定数量的客户端
    for i in range(num_of_clients):
        # 复制基础模型，为每个客户端创建独立的模型
        clients_list.append(copy.deepcopy(model))
        # 为每个客户端创建差分隐私优化器 DPAdam_Optimizer
        optimizer = DPAdam_Optimizer(
            # 梯度裁剪的最大范数
            l2_norm_clip=max_norm,
            # 差分隐私的噪声乘数
            noise_multiplier=sigma,
            # 每个客户端的批量大小
            minibatch_size=batch_size_of_each_clients[i],
            # 微批量大小
            microbatch_size=1,
            # 客户端模型的参数
            params=clients_list[i].parameters(),
            # 学习率
            lr=lr,
        )
        # 将优化器添加到优化器列表中
        clients_optimizer_list.append(optimizer)
        # 为每个客户端创建交叉熵损失函数
        clients_criterion_list.append(torch.nn.CrossEntropyLoss())

    return clients_list, clients_optimizer_list, clients_criterion_list