import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    """
    简单CNN，包含2个卷积层

    输入图像尺寸必须为 3 * 32 * 32，注意调整输入图像的格式
    """

    def __init__(
            self, 
            in_channels=3,
            num_classes=10, 
            model_path=None
        ):
        super(CNN, self).__init__()
        # 通用工具层
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        # 卷积层不改变图像尺寸
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        # 全连接层处理输出
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

        # 加载预设模型参数
        if model_path:
            self.load_state_dict(torch.load(model_path))
            print(f'load pretrain model: {model_path}', flush=True)


    def forward(self, x):
        # conv + relu + maxpool 图像尺寸减半
        out = self.conv1(x)
        out = self.relu(out)
        out = self.maxpool(out)
        # conv + relu + maxpool 图像尺寸减半
        out = self.conv2(out)
        out = self.relu(out)
        out = self.maxpool(out)
        # 打平图像维度
        out = out.view(out.size(0), -1)
        # fc + relu + fc 输出分类
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)

        return out
