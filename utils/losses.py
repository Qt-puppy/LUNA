import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        k_left = torch.tensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        k_right = torch.tensor([[0, 0, 0], [0, 1, -1], [0, 0, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        k_up = torch.tensor([[0, -1, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32).view(1, 1, 3, 3)
        k_down = torch.tensor([[0, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer("w_left", k_left)
        self.register_buffer("w_right", k_right)
        self.register_buffer("w_up", k_up)
        self.register_buffer("w_down", k_down)
        self.pool = nn.AvgPool2d(4)

    def forward(self, org, enhance):
        org_pool = self.pool(org)
        enh_pool = self.pool(enhance)

        d_org_l = F.conv2d(org_pool, self.w_left, padding=1)
        d_org_r = F.conv2d(org_pool, self.w_right, padding=1)
        d_org_u = F.conv2d(org_pool, self.w_up, padding=1)
        d_org_d = F.conv2d(org_pool, self.w_down, padding=1)

        d_enh_l = F.conv2d(enh_pool, self.w_left, padding=1)
        d_enh_r = F.conv2d(enh_pool, self.w_right, padding=1)
        d_enh_u = F.conv2d(enh_pool, self.w_up, padding=1)
        d_enh_d = F.conv2d(enh_pool, self.w_down, padding=1)

        loss = (
            torch.pow(d_org_l - d_enh_l, 2)
            + torch.pow(d_org_r - d_enh_r, 2)
            + torch.pow(d_org_u - d_enh_u, 2)
            + torch.pow(d_org_d - d_enh_d, 2)
        )
        return torch.mean(loss)


class ExposureControlLoss(nn.Module):
    def __init__(self, patch_size=16, target_exposure=0.35):
        super().__init__()
        self.pool = nn.AvgPool2d(patch_size)
        self.target = target_exposure

    def forward(self, enhanced_image):
        local_mean = self.pool(enhanced_image)
        return torch.mean(torch.pow(local_mean - self.target, 2))


class IlluminationSmoothnessLoss(nn.Module):
    def forward(self, curve_parameters):
        grad_x = torch.mean(torch.abs(curve_parameters[:, :, :, :-1] - curve_parameters[:, :, :, 1:]))
        grad_y = torch.mean(torch.abs(curve_parameters[:, :, :-1, :] - curve_parameters[:, :, 1:, :]))
        return grad_x + grad_y