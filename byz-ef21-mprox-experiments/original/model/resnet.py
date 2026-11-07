import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ResNet(nn.Module):
    """
    残差网络结构，用于图像分类

    默认输入图像尺寸为 3 * 224 * 224，注意调整输入图像的格式

    使用pytorch自带的ResNet模型，可选择不同层数
    """

    def __init__(
            self, 
            in_channels=3,
            num_classes=10, 
            layer_num=18, 
            model_path=None
        ):
        super(ResNet, self).__init__()

        # 选择不同层数的ResNet
        if layer_num == 18:
            self.resnet = models.resnet18()
        elif layer_num == 34:
            self.resnet = models.resnet34()
        elif layer_num == 50:
            self.resnet = models.resnet50()
        elif layer_num == 101:
            self.resnet = models.resnet101()
        elif layer_num == 152:
            self.resnet = models.resnet152()
        else:
            raise ValueError("ResNet层数不合法")
        
        # 修改输入层与输出层的参数
        self.resnet.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

        # 加载预设模型参数
        if model_path:
            self.load_state_dict(torch.load(model_path))
            print(f'load pretrain model: {model_path}', flush=True)


    def forward(self, x):
        out = self.resnet(x)

        return out
