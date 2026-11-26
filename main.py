import os
import torch
# 导入联邦平均算法
from FL.fed_avg.fed_avg import fed_avg
# 导入带差分隐私的联邦平均算法
from FL.fed_avg.fed_avg_with_dp import fed_avg_with_dp
# 导入自动调整差分隐私参数的联邦平均算法
from FL.fed_avg.fed_avg_with_dp_auto import fed_avg_with_dp_auto
# 导入每层独立差分隐私的联邦平均算法
from FL.fed_avg.fed_avg_with_dp_perlayer import fed_avg_with_dp_perlayer
# 导入带洗牌器的差分隐私联邦平均算法
from FL.fed_avg.fed_avg_with_dp_with_shuffler import fed_avg_with_dp_with_shuffler
# 导入ADPM-CEFL算法（自适应差分隐私机制 + 双向稀疏压缩 + 扰动感知聚合）
from FL.adpm_cefl.adpm_cefl import adpm_cefl
# 导入使用差分隐私随机梯度下降的训练算法
from algorithms.train_with_DPSGD import train_with_DPSGD
# 导入加载数据集的函数
from data.utils.get_data import load_dataset
# 导入获取模型的函数
from models.get_model import get_model
# 导入加载配置文件的函数
from FL.utils.train_helper import load_config
# 导入记录结果的函数
from FL.utils.log_helper import log_results

if __name__ == "__main__":
    # 配置文件的路径
    CONFIG_PATH = "config.yml"
    # 加载配置文件
    config = load_config(CONFIG_PATH)

    # 从配置文件中获取数据集名称
    dataset = config['dataset']
    # 从配置文件中获取测试集的批次大小
    test_batch_size = config['test_batch_size']
    # 从配置文件中获取学习率
    learning_rate = config['learning_rate']
    # 从配置文件中获取训练的轮数
    epochs = config['epochs']
    # 从配置文件中获取客户端的数量
    num_clients = config['num_clients']
    # 从配置文件中获取动量值
    momentum = config['momentum']
    # 从配置文件中获取迭代次数
    iters = config['iters']
    # 从配置文件中获取某个超参数 alpha
    alpha = config['alpha']
    # 从配置文件中获取随机种子
    seed = config['seed']
    # 从配置文件中获取用于确定批次大小的参数 q
    q_for_batch_size = config['q_for_batch_size']
    # 从配置文件中获取梯度裁剪的最大范数
    max_norm = config['max_norm']
    # 从配置文件中获取差分隐私的噪声标准差
    sigma = config['sigma']
    # 从配置文件中获取差分隐私的参数 delta，并转换为浮点数
    delta = float(config['delta'])
    # 从配置文件中获取设备类型，如果 CUDA 可用则使用 GPU，否则使用 CPU
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    # 从配置文件中获取要使用的算法名称
    algorithm = config['algorithm']
    # 从配置文件中获取开始的轮数
    start_round = config['start_round']

    # 根据不同的算法生成参数字符串，用于保存模型状态的目录名
    if config['algorithm'] == 'DPSGD':
        parameters_string = f"dataset_{dataset}_lr_{learning_rate}_q_{q_for_batch_size}_max_norm_{max_norm}_sigma_{sigma}_delta_{delta}"
    else:
        parameters_string = f"dataset_{dataset}_lr_{learning_rate}_clients_{num_clients}_q_{q_for_batch_size}_max_norm_{max_norm}_sigma_{sigma}_delta_{delta}"
    # 生成保存模型状态的目录路径
    save_dir = os.path.join('./saved_states', parameters_string)
    # 如果保存目录不存在，则创建该目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 加载训练集和测试集
    train_data, test_data = load_dataset(dataset)
    # 根据数据集和设备获取模型
    model = get_model(dataset, device)
    # 初始化测试损失列表和测试准确率列表
    test_loss_list = None
    test_acc_list = None

    # 根据配置文件中指定的算法调用相应的训练函数
    if algorithm == 'fed_avg':
        test_loss_list, test_acc_list = fed_avg(train_data, test_data, test_batch_size, num_clients, learning_rate,
                                                momentum, epochs, iters, alpha, seed, q_for_batch_size, model, device,
                                                start_round, save_dir)
    elif algorithm == 'fed_avg_with_dp':
        test_loss_list, test_acc_list = fed_avg_with_dp(train_data, test_data, test_batch_size, num_clients,
                                                        learning_rate, momentum, epochs, iters, alpha, seed,
                                                        q_for_batch_size, max_norm, sigma, delta, model, device,
                                                        start_round, save_dir)
    elif algorithm == 'fed_avg_with_dp_perlayer':
        test_loss_list, test_acc_list = fed_avg_with_dp_perlayer(train_data, test_data, test_batch_size, num_clients,
                                                                 learning_rate, momentum, epochs, iters, alpha, seed,
                                                                 q_for_batch_size, max_norm, sigma, delta, model,
                                                                 device, start_round, save_dir)
    elif algorithm == 'fed_avg_with_dp_auto':
        test_loss_list, test_acc_list = fed_avg_with_dp_auto(train_data, test_data, test_batch_size, num_clients,
                                                             learning_rate, momentum, epochs, iters, alpha, seed,
                                                             q_for_batch_size, max_norm, sigma, delta, model, device,
                                                             start_round, save_dir)
    elif algorithm == 'fed_avg_with_dp_with_shuffler':
        test_loss_list, test_acc_list = fed_avg_with_dp_with_shuffler(train_data, test_data, test_batch_size,
                                                                      num_clients, learning_rate, momentum, epochs,
                                                                      iters, alpha, seed, q_for_batch_size, max_norm,
                                                                      sigma, delta, model, device, start_round,
                                                                      save_dir)
    elif algorithm == 'adpm_cefl':
        test_loss_list, test_acc_list = adpm_cefl(train_data, test_data, test_batch_size, num_clients, learning_rate,
                                                  momentum, epochs, iters, alpha, seed, q_for_batch_size, max_norm,
                                                  sigma, delta, model, device, start_round, save_dir,
                                                  config['adpm_cefl'])
    elif algorithm == 'DPSGD':
        test_loss_list, test_acc_list = train_with_DPSGD(train_data, test_data, test_batch_size, learning_rate,
                                                         momentum, epochs, iters, alpha, seed, q_for_batch_size,
                                                         max_norm, sigma, delta, model, device, start_round, save_dir)
    else:
        # 如果指定的算法未实现，则抛出异常
        raise NotImplementedError(f"Algorithm {algorithm} is not implemented.")

    # 如果测试损失列表和测试准确率列表不为空，则对结果进行四舍五入并记录结果
    if test_loss_list is not None and test_acc_list is not None:
        test_loss_list = [round(loss.item(), 2) for loss in test_loss_list]
        test_acc_list = [round(acc, 2) for acc in test_acc_list]
        log_results(config, test_loss_list, test_acc_list)