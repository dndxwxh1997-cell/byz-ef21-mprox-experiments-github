import torch
import torch.nn as nn
import torch.nn.functional as F

class Linear(nn.Module):
    """
    简单线性模型 y = Ax + b
    """

    def __init__(
            self, 
            input_size, 
            output_size, 
            model_path=None
        ):
        super(Linear, self).__init__()

        # 只包含1个线性层
        # 输入尺寸为数据维度，输出尺寸为标签类别数
        self.linear = nn.Linear(input_size, output_size)

        # 加载预设模型参数
        if model_path:
            self.load_state_dict(torch.load(model_path))
            print(f'load pretrain model: {model_path}', flush=True)


    def forward(self, x):
        out = self.linear(x)

        return out
