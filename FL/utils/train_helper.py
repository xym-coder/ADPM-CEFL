import yaml  # 用于处理YAML配置文件
import torch  # PyTorch深度学习框架
import random  # Python随机数模块


def load_config(path):
    """
    加载YAML格式的配置文件

    参数:
        path (str): 配置文件的路径

    返回:
        dict: 解析后的配置字典
    """
    with open(path, 'r', encoding='utf-8') as file:  # 以只读模式打开文件
        loaded_config = yaml.safe_load(file)  # 安全加载YAML内容
    return loaded_config


def save_model_and_optimizers(model, optimizers, save_path):
    """
    保存模型和优化器状态到文件

    参数:
        model (nn.Module): 要保存的PyTorch模型
        optimizers (list): 优化器对象的列表
        save_path (str): 保存路径(.pt或.pth文件)
    """
    state = {
        'model_state': model.state_dict(),  # 保存模型参数
        'optimizers_state': [optimizer.state_dict() for optimizer in optimizers]  # 保存所有优化器状态
    }
    torch.save(state, save_path)  # 序列化保存到文件


def load_model_and_optimizers(model, optimizers, load_path):
    """
    从文件加载模型和优化器状态

    参数:
        model (nn.Module): 要加载参数的模型
        optimizers (list): 要加载状态的优化器列表
        load_path (str): 加载路径(.pt或.pth文件)
    """
    state = torch.load(load_path)  # 加载序列化文件
    model.load_state_dict(state['model_state'])  # 恢复模型参数
    # 逐个恢复优化器状态
    for optimizer, state_dict in zip(optimizers, state['optimizers_state']):
        optimizer.load_state_dict(state_dict)


def shuffle_weights(weight_of_each_client):
    """
    对客户端权重列表进行随机洗牌

    参数:
        weight_of_each_client (list): 原始权重列表

    返回:
        list: 洗牌后的新权重列表(不改变原列表)
    """
    shuffled_weight_of_each_client = weight_of_each_client[:]  # 创建列表副本
    random.shuffle(shuffled_weight_of_each_client)  # 随机打乱顺序
    return shuffled_weight_of_each_client