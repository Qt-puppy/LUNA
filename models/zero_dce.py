import torch
import torch.nn as nn

class ZERO_DCE(nn.Module):
    def __init__(self, scale_factor=1):
        super(ZERO_DCE, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor
        number_f = 32

        # 7-layer lightweight feature extractor
        self.e_conv1 = nn.Conv2d(1, number_f, 3, 1, 1, bias=True) 
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True) 
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True) 
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True) 
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True) 
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True) 
        self.e_conv7 = nn.Conv2d(number_f * 2, 8, 3, 1, 1, bias=True) # 8 curve iterations

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        
        # Output curve parameters (A maps)
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))

        # Iteratively apply light enhancement curves
        x_enhanced = x
        for i in range(8):
            # LE(I(x)) = I(x) + A(x) * I(x) * (1 - I(x))
            x_enhanced = x_enhanced + x_r[:, i:i+1, :, :] * (torch.pow(x_enhanced, 2) - x_enhanced)
            
        return x_enhanced, x_r