import numpy as np
import torch
from torch.optim import SGD, Adam, Adagrad, RMSprop

# 该函数用于创建一个新的差分隐私优化器类，继承自传入的优化器类
def make_optimizer_class(cls):
    # 定义一个新的差分隐私优化器类，继承自传入的优化器类
    class DPOptimizerClass(cls):
        # 初始化函数，接收差分隐私相关参数以及优化器所需的其他参数
        def __init__(self, l2_norm_clip, noise_multiplier, minibatch_size, microbatch_size, *args, **kwargs):
            # 调用父类的初始化函数
            super().__init__(*args, **kwargs)

            # 存储差分隐私相关参数
            self.l2_norm_clip = l2_norm_clip  # L2 范数裁剪阈值
            self.noise_multiplier = noise_multiplier  # 噪声乘数
            self.microbatch_size = microbatch_size  # 微批次大小
            self.minibatch_size = minibatch_size  # 小批次大小

            # 为每个参数组创建累积梯度列表
            for id, group in enumerate(self.param_groups):
                group['accum_grads'] = [torch.zeros_like(param.data) if param.requires_grad else None for param in group['params']]

        # 清空微批次的梯度
        def zero_microbatch_grad(self):
            # 调用父类的 zero_grad 方法
            super().zero_grad()

        # 执行微批次的梯度计算和裁剪
        def microbatch_step(self):
            total_norm = 0.  # 初始化总 L2 范数
            # 计算所有需要梯度的参数的总 L2 范数
            for group in self.param_groups:
                for param in group['params']:
                    if param.requires_grad:
                        total_norm += param.grad.data.norm(2).item() ** 2

            total_norm = total_norm ** .5  # 计算总 L2 范数的平方根
            # 计算裁剪系数，确保梯度的 L2 范数不超过裁剪阈值
            clip_coef = min(self.l2_norm_clip / (total_norm + 1e-6), 1.)

            # 将裁剪后的梯度累加到累积梯度中
            for group in self.param_groups:
                for param, accum_grad in zip(group['params'], group['accum_grads']):
                    if param.requires_grad:
                        accum_grad.add_(param.grad.data.mul(clip_coef))

            return total_norm  # 返回总 L2 范数

        # 清空累积梯度
        def zero_accum_grad(self):
            for group in self.param_groups:
                for accum_grad in group['accum_grads']:
                    if accum_grad is not None:
                        accum_grad.zero_()

        # 执行差分隐私的参数更新步骤
        def step_dp(self, *args, **kwargs):
            for group in self.param_groups:
                for param, accum_grad in zip(group['params'],
                                             group['accum_grads']):
                    if param.requires_grad:
                        # 将累积梯度复制到参数的梯度中
                        param.grad.data = accum_grad.clone()
                        # 为梯度添加噪声
                        param.grad.data.add_(self.l2_norm_clip * self.noise_multiplier * torch.randn_like(param.grad.data))
                        # 调整梯度的缩放比例
                        param.grad.data.mul_(self.microbatch_size / self.minibatch_size)

            # 调用父类的 step 方法进行参数更新
            super().step(*args, **kwargs)

        # 计算每层的 L2 范数
        def compute_L2norm_perlayer(self):
            perlayer_norm = []  # 存储每层的 L2 范数
            for group in self.param_groups:
                layer_norm = 0.0  # 初始化每层的 L2 范数
                for param in group['params']:
                    if param.requires_grad:
                        layer_norm += param.grad.data.norm(2).item() ** 2
                perlayer_norm.append(layer_norm ** 0.5)  # 计算每层的 L2 范数的平方根

            return perlayer_norm  # 返回每层的 L2 范数列表

        # 按层执行微批次的梯度计算和裁剪
        def microbatch_step_perlayer(self):
            num_perlayer = len(self.param_groups)  # 获取参数组的数量
            perlayer_norm = self.compute_L2norm_perlayer()  # 计算每层的 L2 范数
            clip_coef = []  # 存储每层的裁剪系数
            l2_norm_clip_perlayer = []  # 存储每层的裁剪阈值
            total_l2norm_square = sum(x ** 2 for x in perlayer_norm)  # 计算所有层的 L2 范数的平方和

            # 计算每层的裁剪阈值
            for norm in perlayer_norm:
                proposition = (norm ** 2) / (total_l2norm_square + 1e-6)
                clip_threshold = proposition ** 0.5 * self.l2_norm_clip
                l2_norm_clip_perlayer.append(clip_threshold)

            # 计算每层的裁剪系数
            for i in range(num_perlayer):
                clip_coef.append(min(l2_norm_clip_perlayer[i] / (perlayer_norm[i] + 1e-6), 1.0))

            # 将裁剪后的梯度累加到累积梯度中
            for i, group in enumerate(self.param_groups):
                for param, accum_grad in zip(group['params'], group['accum_grads']):
                    if param.requires_grad:
                        accum_grad.add_(param.grad.data.mul(clip_coef[i]))

            return perlayer_norm  # 返回每层的 L2 范数列表

        # 按层执行差分隐私的参数更新步骤
        def step_dp_perlayer(self, *args, **kwargs):
            perlayer_norm = self.compute_L2norm_perlayer()  # 计算每层的 L2 范数
            total_l2norm_square = sum(x ** 2 for x in perlayer_norm)  # 计算所有层的 L2 范数的平方和
            l2_norm_clip_perlayer = []  # 存储每层的裁剪阈值

            # 计算每层的裁剪阈值
            for norm in perlayer_norm:
                proposition = (norm ** 2) / (total_l2norm_square + 1e-6)
                clip_threshold = proposition ** 0.5 * self.l2_norm_clip
                l2_norm_clip_perlayer.append(clip_threshold)

            # 为每层的梯度添加噪声并调整缩放比例
            for i, group in enumerate(self.param_groups):
                for param, accum_grad in zip(group['params'], group['accum_grads']):
                    if param.requires_grad:
                        param.grad.data = accum_grad.clone()
                        param.grad.data.add_(l2_norm_clip_perlayer[i] * self.noise_multiplier * torch.randn_like(param.grad.data))
                        param.grad.data.mul_(self.microbatch_size / self.minibatch_size)

            # 调用父类的 step 方法进行参数更新
            super().step(*args, **kwargs)

        # 自动裁剪微批次的梯度
        def microbatch_step_auto(self):
            total_norm = 0.  # 初始化总 L2 范数
            # 计算所有需要梯度的参数的总 L2 范数
            for group in self.param_groups:
                for param in group['params']:
                    if param.requires_grad:
                        total_norm += param.grad.data.norm(2).item() ** 2

            total_norm = total_norm ** 0.5  # 计算总 L2 范数的平方根
            # 计算自动裁剪系数
            clip_coef = 1 / (total_norm + 1e-3)

            # 将裁剪后的梯度累加到累积梯度中
            for group in self.param_groups:
                for param, accum_grad in zip(group['params'], group['accum_grads']):
                    if param.requires_grad:
                        accum_grad.add_(param.grad.data.mul(clip_coef))

            return total_norm  # 返回总 L2 范数

        # 自动执行差分隐私的参数更新步骤
        def step_dp_auto(self, *args, **kwargs):
            for group in self.param_groups:
                for param, accum_grad in zip(group['params'], group['accum_grads']):
                    if param.requires_grad:
                        # 将累积梯度复制到参数的梯度中
                        param.grad.data = accum_grad.clone()
                        # 为梯度添加噪声
                        param.grad.data.add_(self.noise_multiplier * torch.randn_like(param.grad.data))
                        # 调整梯度的缩放比例
                        param.grad.data.mul_(self.microbatch_size / self.minibatch_size)

            # 调用父类的 step 方法进行参数更新
            super().step(*args, **kwargs)

    return DPOptimizerClass  # 返回新的差分隐私优化器类

# 创建差分隐私 Adam 优化器类
DPAdam_Optimizer = make_optimizer_class(Adam)
# 创建差分隐私 Adagrad 优化器类
DPAdagrad_Optimizer = make_optimizer_class(Adagrad)
# 创建差分隐私 SGD 优化器类
DPSGD_Optimizer = make_optimizer_class(SGD)
# 创建差分隐私 RMSprop 优化器类
DPRMSprop_Optimizer = make_optimizer_class(RMSprop)

# 获取差分隐私 SGD 优化器
def get_dp_optimizer(lr, momentum, C_t, sigma, batch_size, model):
    optimizer = DPSGD_Optimizer(
        l2_norm_clip=C_t,  # L2 范数裁剪阈值
        noise_multiplier=sigma,  # 噪声乘数
        minibatch_size=batch_size,  # 小批次大小
        microbatch_size=1,  # 微批次大小
        params=model.parameters(),  # 模型参数
        lr=lr,  # 学习率
        momentum=momentum  # 动量
    )

    return optimizer  # 返回差分隐私 SGD 优化器