import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    """
    简单MLP，包含三个线性层
    """

    def __init__(
            self, 
            input_size, 
            output_size, 
            hidden_input_size=128,
            hidden_output_size=64,
            model_path=None
        ):
        super(MLP, self).__init__()

        self.linear1 = nn.Linear(input_size, hidden_input_size)
        self.relu1 = nn.ReLU()
        self.linear2 = nn.Linear(hidden_input_size, hidden_output_size)
        self.relu2 = nn.ReLU()
        self.linear3 = nn.Linear(hidden_output_size, output_size)

        # 加载预设模型参数
        if model_path:
            self.load_state_dict(torch.load(model_path))
            print(f'load pretrain model: {model_path}', flush=True)


    def forward(self, x):
        # linear + relu
        out = self.linear1(x)
        out = self.relu1(out)
        # linear + relu
        out = self.linear2(out)
        out = self.relu2(out)
        # linear
        out = self.linear3(out)

        return out
