import torch
from thop import profile, clever_format

def hms_string(sec):
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    seconds = int(sec % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def calculate_flops(model, input_shape=(1, 1, 96, 64), device='cuda'):
    model.eval()
    
    # 创建输入张量
    input_tensor = torch.randn(*input_shape).to(device)
    
    # 先做一次前向传播以确保模型完全初始化（特别是对于有动态层的模型）
    with torch.no_grad():
        _ = model(input_tensor)
    
    # 重新创建输入张量用于profile
    input_tensor = torch.randn(*input_shape).to(device)
    
    # 计算FLOPs和参数量
    flops, params = profile(model, inputs=(input_tensor,), verbose=False)
    
    # 格式化输出 (转换为更易读的格式，如 M, G)
    flops_formatted, params_formatted = clever_format([flops, params], "%.3f")
    
    return flops, params, flops_formatted, params_formatted

