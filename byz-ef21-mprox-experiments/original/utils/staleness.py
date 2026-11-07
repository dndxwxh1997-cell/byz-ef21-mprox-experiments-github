# 延迟性权重函数，常用于异步学习的模型更新拟合

def stale_constant(t, tau):
    """
    Constant 权重 
    s(t - τ) = 1

    Args:
        t (int): 当前轮次
        tau (int): 开始轮次

    Returns:
        float: 延迟性权重
    """

    return 1.0


def stale_polynomial(t, tau, a=0.5):
    """
    Polynomial 权重 
    s(t - τ) = (t - τ + 1)^-a

    Args:
        t (int): 当前轮次
        tau (int): 开始轮次
        a (float): 系数 a > 0

    Returns:
        float: 延迟性权重
    """

    return (t - tau + 1) ** -a


def stale_hinge(t, tau, a=1, b=1):
    """
    Hinge 权重 
    if t - τ <= b, s(t - τ) = 1 
    otherwise    , s(t - τ) = 1 / (a * (t - τ - b) + 1) 

    Args:
        t (int): 当前轮次
        tau (int): 开始轮次
        a (int): 系数 a > 0
        b (int): 系数 b > 0

    Returns:
        float: 延迟性权重
    """

    if t - tau <= b:
        return 1.0
    
    return 1 / (a * (t - tau - b) + 1) 