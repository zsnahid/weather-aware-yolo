import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2


def lrelu(x, leak=0.2, name="lrelu"):
    return torch.max(x, leak * x)


def rgb2lum(image):
    return (
        0.27 * image[:, 0, :, :] + 0.67 * image[:, 1, :, :] + 0.06 * image[:, 2, :, :]
    )


class tanh_range(nn.Module):
    def __init__(self, l, r, initial=None):
        super(tanh_range, self).__init__()
        self.l = l
        self.r = r
        self.initial = initial

    def forward(self, x):
        return torch.tanh(x) * (self.r - self.l) / 2 + (self.r + self.l) / 2


def lerp(a, b, l):
    return a * (1 - l) + b * l


def dark_channel(img, patch_size=15):
    """
    Compute the dark channel of an image.

    Based on He et al. "Single Image Haze Removal Using Dark Channel Prior" (2009).

    Dark channel: J^dark(x) = min_C(min_{y in Omega(x)} J^C(y))

    Args:
        img: Input image tensor of shape (B, 3, H, W), values in [0, 1]
        patch_size: Size of the local patch for min pooling (default: 15)

    Returns:
        Dark channel tensor of shape (B, 1, H, W)
    """
    # Step 1: Take minimum across RGB channels -> (B, 1, H, W)
    min_channel, _ = torch.min(img, dim=1, keepdim=True)

    # Step 2: Take minimum over local patch using min pooling
    # We use -max_pool(-x) to achieve min pooling
    pad = patch_size // 2
    padded = F.pad(min_channel, (pad, pad, pad, pad), mode="replicate")
    dark = -F.max_pool2d(-padded, kernel_size=patch_size, stride=1)

    return dark


def get_atmosphere_light(img, dark_ch, top_k=1000):
    """
    Estimate the global atmospheric light A.

    Pick the top k brightest pixels in the dark channel, then average
    their corresponding pixels in the original hazy image.

    Args:
        img: Input hazy image tensor of shape (B, 3, H, W)
        dark_ch: Dark channel tensor of shape (B, 1, H, W)
        top_k: Number of brightest pixels to consider (default: 1000)

    Returns:
        Atmospheric light tensor of shape (B, 3)
    """
    B, C, H, W = img.shape
    num_pixels = H * W
    top_k = min(top_k, num_pixels)

    # Flatten dark channel: (B, H*W)
    dark_flat = dark_ch.view(B, -1)

    # Get indices of top k brightest pixels in dark channel
    _, indices = torch.topk(dark_flat, top_k, dim=1)  # (B, top_k)

    # Flatten image: (B, 3, H*W)
    img_flat = img.view(B, C, -1)

    # Gather corresponding pixels from original image
    # Expand indices for 3 channels: (B, 3, top_k)
    indices_expanded = indices.unsqueeze(1).expand(-1, C, -1)

    # Gather pixels: (B, 3, top_k)
    top_pixels = torch.gather(img_flat, 2, indices_expanded)

    # Average to get atmospheric light: (B, 3)
    A = top_pixels.mean(dim=2)

    return A


def compute_defog_params(img, patch_size=15, top_k=1000):
    """
    Compute parameters required for the defog filter.

    This computes:
    - A: Global atmospheric light (B, 3)
    - IcA: min_C(min_{y in Omega(x)} I^C(y) / A^C) - the normalized dark channel

    Based on Equation (17) from the design document:
    t(x) = 1 - min_C(min_{y in Omega(x)} I^C(y) / A^C)

    Args:
        img: Input hazy image tensor of shape (B, 3, H, W), values in [0, 1]
        patch_size: Size of the local patch for dark channel (default: 15)
        top_k: Number of pixels for atmospheric light estimation (default: 1000)

    Returns:
        defog_A: Atmospheric light tensor of shape (B, 3)
        IcA: Normalized dark channel tensor of shape (B, 1, H, W)
    """
    # Step 1: Compute dark channel for atmospheric light estimation
    dark_ch = dark_channel(img, patch_size)

    # Step 2: Estimate atmospheric light A
    defog_A = get_atmosphere_light(img, dark_ch, top_k)

    # Step 3: Normalize image by atmospheric light: I^C(x) / A^C
    # A shape: (B, 3) -> (B, 3, 1, 1) for broadcasting
    A_expanded = defog_A.unsqueeze(-1).unsqueeze(-1)
    A_expanded = torch.clamp(A_expanded, min=0.01)  # Prevent division by zero
    img_normalized = img / A_expanded

    # Step 4: Compute dark channel of normalized image
    # This gives us: min_C(min_{y in Omega(x)} I^C(y) / A^C)
    IcA = dark_channel(img_normalized, patch_size)

    return defog_A, IcA


class Filter(nn.Module):
    def __init__(self, cfg):
        super(Filter, self).__init__()
        self.cfg = cfg
        self.num_filter_parameters = None
        self.short_name = None
        self.filter_parameters = None

    def get_short_name(self):
        assert self.short_name
        return self.short_name

    def get_num_filter_parameters(self):
        assert self.num_filter_parameters
        return self.num_filter_parameters

    def extract_parameters(self, features):
        return features, features

    def filter_param_regressor(self, features):
        raise NotImplementedError

    def process(self, img, param, defog_A=None, IcA=None):
        raise NotImplementedError

    def forward(
        self,
        img,
        img_features=None,
        specified_parameter=None,
        defog_A=None,
        IcA=None,
        high_res=None,
    ):
        if img_features is not None:
            filter_features, mask_parameters = self.extract_parameters(img_features)
            filter_parameters = self.filter_param_regressor(filter_features)
        else:
            filter_parameters = specified_parameter
            if self.use_masking():
                mask_parameters = torch.zeros(
                    1,
                    self.get_num_mask_parameters(),
                    dtype=torch.float32,
                    device=img.device,
                )
            else:
                mask_parameters = None

        low_res_output = self.process(img, filter_parameters, defog_A, IcA)

        if self.use_masking():
            mask = self.get_mask(img, mask_parameters)
            low_res_output = lerp(img, low_res_output, mask)

        if high_res is not None:
            if self.no_high_res():
                high_res_output = high_res
            else:
                high_res_processed = self.process(
                    high_res, filter_parameters, defog_A, IcA
                )
                if self.use_masking():
                    high_res_mask = self.get_mask(high_res, mask_parameters)
                    high_res_output = lerp(high_res, high_res_processed, high_res_mask)
                else:
                    high_res_output = high_res_processed
        else:
            high_res_output = None

        return low_res_output, filter_parameters

    def use_masking(self):
        return getattr(self.cfg, "masking", False)

    def no_high_res(self):
        return False

    def get_num_mask_parameters(self):
        return 6

    def get_mask(self, img, mask_parameters):
        if not self.use_masking():
            # print('* Masking Disabled')
            return torch.ones(1, 1, 1, 1, dtype=torch.float32, device=img.device)
        else:
            # print('* Masking Enabled')
            pass

        filter_input_range = 5
        # assert mask_parameters.shape[1] == self.get_num_mask_parameters()
        mask_parameters = tanh_range(
            l=-filter_input_range, r=filter_input_range, initial=0
        )(mask_parameters)

        size = list(img.shape[2:])
        shorter_edge = min(size[0], size[1])

        # Vectorized grid generation - OPTIMIZED
        # Create coordinate arrays directly on the target device
        i_coords = torch.arange(size[0], dtype=torch.float32, device=img.device)
        j_coords = torch.arange(size[1], dtype=torch.float32, device=img.device)

        # Create meshgrid using indexing='ij' for matrix indexing
        grid_y, grid_x = torch.meshgrid(i_coords, j_coords, indexing='ij')

        # Normalize coordinates to [-0.5, 0.5] range centered on the shorter edge
        grid_y = (grid_y + (shorter_edge - size[0]) / 2.0) / shorter_edge - 0.5
        grid_x = (grid_x + (shorter_edge - size[1]) / 2.0) / shorter_edge - 0.5

        # Stack and add batch dimension - creates grid directly on GPU
        grid = torch.stack([grid_y, grid_x], dim=-1).unsqueeze(0)  # (1, H, W, 2)

        # Reshape parameters to (Batch, 1, 1, 1) for broadcasting
        # The previous .view(1, 1, 1, -1) put the batch dimension at the end, causing (Batch, H, W, Batch) shape.
        # We need (Batch, 1, 1, 1) to broadcast with (1, H, W, 1) --> (Batch, H, W, 1)
        p0 = mask_parameters[:, 0].view(-1, 1, 1, 1)
        p1 = mask_parameters[:, 1].view(-1, 1, 1, 1)
        p2 = mask_parameters[:, 2].view(-1, 1, 1, 1)
        p3 = mask_parameters[:, 3].view(-1, 1, 1, 1)
        p4 = mask_parameters[:, 4].view(-1, 1, 1, 1)
        p5 = mask_parameters[:, 5].view(-1, 1, 1, 1)

        # Ax + By + C * L + D
        # grid[..., 0] is (1, H, W). params are (Batch, 1, 1, 1).
        # We need grid to be (1, H, W, 1) to match params last dim being 1 or params being (Batch, 1, 1)
        # Let's align on (Batch, H, W, 1)

        grid_x = grid[:, :, :, 0].unsqueeze(-1)  # (1, H, W, 1)
        grid_y = grid[:, :, :, 1].unsqueeze(-1)  # (1, H, W, 1)

        # RGB to Lum: (Batch, 3, H, W) -> (Batch, H, W) -> (Batch, H, W, 1)
        lum = (
            rgb2lum(img).unsqueeze(-1).permute(0, 2, 3, 1)
        )  # (Batch, H, W, 1) (Wait, rgb2lum returns (Batch, H, W))
        # rgb2lum returns (Batch, H, W). unsqueeze(-1) -> (Batch, H, W, 1). permute is not needed if we are already H, W, 1.
        # Let's verify rgb2lum.
        # def rgb2lum(image): return 0.27 * image[:, 0, :, :] ...
        # input (N, C, H, W). Output (N, H, W).
        lum = rgb2lum(img).unsqueeze(-1)  # (N, H, W, 1)

        inp = grid_x * p0 + grid_y * p1 + p2 * (lum - 0.5) + p3 * 2

        # Sharpness and inversion
        inp *= self.cfg.maximum_sharpness * p4 / filter_input_range
        mask = torch.sigmoid(inp)

        # Strength
        mask = (
            mask
            * (p5 / filter_input_range * 0.5 + 0.5)
            * (1 - self.cfg.minimum_strength)
            + self.cfg.minimum_strength
        )

        # mask is currently (Batch, H, W, 1). We need (Batch, 1, H, W) for PyTorch Conv/Lerp compatibility.
        return mask.permute(0, 3, 1, 2)


class ExposureFilter(Filter):
    def __init__(self, cfg):
        super(ExposureFilter, self).__init__(cfg)
        self.short_name = "E"
        self.num_filter_parameters = 1
        self.regressor = tanh_range(-cfg.exposure_range, cfg.exposure_range)

    def filter_param_regressor(self, features):
        return self.regressor(features)

    def process(self, img, param, defog_A=None, IcA=None):
        return img * torch.exp(param.unsqueeze(-1).unsqueeze(-1) * np.log(2))


class UsmFilter(Filter):
    def __init__(self, cfg):
        super(UsmFilter, self).__init__(cfg)
        self.short_name = "UF"
        self.num_filter_parameters = 1
        self.regressor = tanh_range(*cfg.usm_range)

    def filter_param_regressor(self, features):
        return self.regressor(features)

    def process(self, img, param, defog_A=None, IcA=None):
        radius = 12
        sigma = 5.0
        x = torch.arange(-radius, radius + 1, dtype=img.dtype).to(img.device)
        k = torch.exp(-0.5 * (x / sigma).pow(2))
        k = k / k.sum()
        kernel = k.unsqueeze(1) * k
        kernel = kernel.expand(1, 1, -1, -1)
        kernel = kernel.repeat(img.size(1), 1, 1, 1)

        pad_w = (kernel.size(2) - 1) // 2
        padded = F.pad(img, (pad_w, pad_w, pad_w, pad_w), mode="reflect")
        blurred = F.conv2d(padded, kernel, groups=img.size(1))

        img_out = (img - blurred) * param.unsqueeze(-1).unsqueeze(-1) + img
        return img_out


class UsmFilterSigma(Filter):
    def __init__(self, cfg):
        super(UsmFilterSigma, self).__init__(cfg)
        self.short_name = "UFs"
        self.num_filter_parameters = 2
        self.sigma_regressor = tanh_range(*cfg.usm_sigma_range)
        self.lambda_regressor = tanh_range(*cfg.usm_range)

    def filter_param_regressor(self, features):
        # First parameter is sigma (Gaussian kernel), second is lambda (sharpening strength)
        sigma = self.sigma_regressor(features[:, 0:1])
        lam = self.lambda_regressor(features[:, 1:2])
        return torch.cat([sigma, lam], dim=1)

    def process(self, img, param, defog_A=None, IcA=None):
        radius = 12
        B, C, H, W = img.shape

        # Extract sigma and lambda from parameters
        sigma = param[:, 0].view(-1, 1)  # (B, 1) - Gaussian kernel parameter
        lam = param[:, 1].view(-1, 1)   # (B, 1) - Sharpening strength (λ)

        # Create 1D Gaussian kernel for entire batch
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=img.device).view(1, -1)

        # Vectorized Gaussian computation for entire batch
        k = torch.exp(-0.5 * (x / sigma).pow(2))  # (B, 25)
        k = k / k.sum(dim=1, keepdim=True)

        # Create 2D kernel for entire batch
        kernel = k.unsqueeze(2) * k.unsqueeze(1)  # (B, 25, 25)

        # Reshape for grouped convolution
        # (B, 25, 25) -> (B*C, 1, 25, 25)
        kernel = kernel.unsqueeze(1).repeat(1, C, 1, 1)
        kernel = kernel.view(B * C, 1, 25, 25)

        # Pad and convolve in single operation
        pad_w = (kernel.size(2) - 1) // 2
        padded = F.pad(img, (pad_w, pad_w, pad_w, pad_w), mode="reflect")

        # Reshape input for grouped conv: (B, C, H, W) -> (1, B*C, H, W)
        padded = padded.view(1, B * C, H, W)

        # Single kernel launch for entire batch using grouped convolution
        blurred = F.conv2d(padded, kernel, groups=B * C)

        # Reshape back: (1, B*C, H, W) -> (B, C, H, W)
        blurred = blurred.view(B, C, H, W)

        # Apply sharpening formula: F(x, λ) = I(x) + λ(I(x) - Gau(I(x)))
        img_out = img + lam.unsqueeze(-1).unsqueeze(-1) * (img - blurred)
        return img_out


class DefogFilter(Filter):
    def __init__(self, cfg):
        super(DefogFilter, self).__init__(cfg)
        self.short_name = "DF"
        self.num_filter_parameters = 1
        self.regressor = tanh_range(*cfg.defog_range)

    def filter_param_regressor(self, features):
        return self.regressor(features)

    def process(self, img, param, defog_A=None, IcA=None):
        if defog_A is None or IcA is None:
            # If extra params are not provided, return original image
            return img

        tx = 1 - param.unsqueeze(-1).unsqueeze(-1) * IcA
        tx_1 = tx.repeat(1, 3, 1, 1)
        return (img - defog_A.unsqueeze(-1).unsqueeze(-1)) / torch.clamp(
            tx_1, min=0.01
        ) + defog_A.unsqueeze(-1).unsqueeze(-1)


class GammaFilter(Filter):
    def __init__(self, cfg):
        super(GammaFilter, self).__init__(cfg)
        self.short_name = "G"
        self.num_filter_parameters = 1
        log_gamma_range = np.log(cfg.gamma_range)
        self.regressor = tanh_range(-log_gamma_range, log_gamma_range)

    def filter_param_regressor(self, features):
        return torch.exp(self.regressor(features))

    def process(self, img, param, defog_A=None, IcA=None):
        param_tiled = param.repeat(1, 3).unsqueeze(-1).unsqueeze(-1)
        return torch.pow(torch.clamp(img, min=0.0001), param_tiled)


class VignetFilter(Filter):
    def __init__(self, cfg):
        super(VignetFilter, self).__init__(cfg)
        self.short_name = "V"
        self.num_filter_parameters = 1
        self.regressor = nn.Sigmoid()

    def filter_param_regressor(self, features):
        return self.regressor(features)

    def process(self, img, param, defog_A=None, IcA=None):
        return img * 0

    def get_mask(self, img, mask_parameters):
        # 1. Prepare Parameters
        filter_input_range = 5
        mask_parameters = tanh_range(
            l=-filter_input_range, r=filter_input_range, initial=0
        )(mask_parameters)

        # 2. Generate Grid (1, H, W, 2)
        size = list(img.shape[2:])
        grid = np.zeros(shape=[1] + size + [2], dtype=np.float32)
        shorter_edge = min(size[0], size[1])
        for i in range(size[0]):
            for j in range(size[1]):
                grid[0, i, j, 0] = (
                    i + (shorter_edge - size[0]) / 2.0
                ) / shorter_edge - 0.5
                grid[0, i, j, 1] = (
                    j + (shorter_edge - size[1]) / 2.0
                ) / shorter_edge - 0.5
        grid = torch.from_numpy(grid).to(img.device)

        # 3. Extract parameters (using 6 params to match base class)
        # We assume mask_parameters is (Batch, 6) but only use first 5
        p0 = mask_parameters[:, 0].view(-1, 1, 1, 1)
        p1 = mask_parameters[:, 1].view(-1, 1, 1, 1)
        p2 = mask_parameters[:, 2].view(-1, 1, 1, 1)
        p3 = mask_parameters[:, 3].view(-1, 1, 1, 1)
        p4 = mask_parameters[:, 4].view(-1, 1, 1, 1)
        # p5 is not used in VignetFilter (base class uses 6 params)

        # 4. Calculate Mask
        # grid is (1, H, W, 2). Expand to (1, H, W, 1) for broadcasting
        grid_x = grid[:, :, :, 0].unsqueeze(-1)
        grid_y = grid[:, :, :, 1].unsqueeze(-1)

        # (Ax)^2 + (By)^2 + C
        inp = (grid_x * p0).pow(2) + (grid_y * p1).pow(2) + p2 - filter_input_range

        # Sharpness and inversion
        inp *= self.cfg.maximum_sharpness * p3 / filter_input_range
        mask = torch.sigmoid(inp)

        # Strength
        mask *= p4 / filter_input_range * 0.5 + 0.5

        # 5. Permute to (Batch, 1, H, W)
        return mask.permute(0, 3, 1, 2)


class WNBFilter(Filter):
    def __init__(self, cfg):
        super(WNBFilter, self).__init__(cfg)
        self.short_name = "BW"
        self.num_filter_parameters = 1
        self.regressor = nn.Sigmoid()

    def filter_param_regressor(self, features):
        return self.regressor(features)

    def process(self, img, param, defog_A=None, IcA=None):
        luminance = rgb2lum(img).unsqueeze(1)
        return lerp(img, luminance, param.unsqueeze(-1).unsqueeze(-1))


class LevelFilter(Filter):
    def __init__(self, cfg):
        super(LevelFilter, self).__init__(cfg)
        self.short_name = "Le"
        self.num_filter_parameters = 2
        self.regressor = nn.Sigmoid()

    def filter_param_regressor(self, features):
        return self.regressor(features)

    def process(self, img, param, defog_A=None, IcA=None):
        lower = param[:, 0].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        upper = (param[:, 1] + 1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return torch.clamp((img - lower) / (upper - lower + 1e-6), 0.0, 1.0)


class ImprovedWhiteBalanceFilter(Filter):
    def __init__(self, cfg):
        super(ImprovedWhiteBalanceFilter, self).__init__(cfg)
        self.short_name = "W"
        self.num_filter_parameters = 3
        self.log_wb_range = 0.5
        self.regressor = tanh_range(-self.log_wb_range, self.log_wb_range)

    def filter_param_regressor(self, features):
        # Simple multiplication factors as per design: P_o = (W_r * r_i, W_g * g_i, W_b * b_i)
        color_scaling = torch.exp(self.regressor(features))
        return color_scaling

    def process(self, img, param, defog_A=None, IcA=None):
        return img * param.unsqueeze(-1).unsqueeze(-1)


class ColorFilter(Filter):
    def __init__(self, cfg):
        super(ColorFilter, self).__init__(cfg)
        self.short_name = "C"
        self.channels = 3  # Assuming 3 color channels
        self.curve_steps = cfg.curve_steps
        self.num_filter_parameters = self.channels * self.curve_steps
        self.regressor = tanh_range(*cfg.color_curve_range, initial=1)

    def filter_param_regressor(self, features):
        color_curve = features.view(-1, self.channels, self.curve_steps)
        return self.regressor(color_curve)

    def process(self, img, defog_A=None, IcA=None):
        # Vectorized implementation - single GPU kernel launch
        B, C, H, W = img.shape

        # Create thresholds: [0/curve_steps, 1/curve_steps, ..., (curve_steps-1)/curve_steps]
        thresholds = torch.arange(self.curve_steps, dtype=img.dtype, device=img.device) / self.curve_steps

        # Expand img to (B, C, H, W, curve_steps) for broadcasting
        img_expanded = img.unsqueeze(-1)

        # Expand thresholds to (1, 1, 1, 1, curve_steps) for broadcasting
        thresholds_expanded = thresholds.view(1, 1, 1, 1, -1)

        # Vectorized clamping: clamp(img - threshold, 0, 1/curve_steps)
        # This computes all curve_steps simultaneously
        clamped_values = torch.clamp(
            img_expanded - thresholds_expanded, 
            min=0.0, 
            max=1.0 / self.curve_steps
        )

        # Multiply by color curve parameters
        # color_curve shape: (B, C, 1, 1, curve_steps)
        color_curve = param.unsqueeze(2).unsqueeze(2)

        # Sum across curve_steps dimension
        total_image = torch.sum(clamped_values * color_curve, dim=-1)

        # Normalize by sum of curve parameters
        color_curve_sum = torch.sum(color_curve, dim=-1, keepdim=True) + 1e-30
        total_image *= self.curve_steps / color_curve_sum.squeeze(-1)

        return total_image


class ToneFilter(Filter):
    def __init__(self, cfg):
        super(ToneFilter, self).__init__(cfg)
        self.short_name = "T"
        self.channels = 3  # R, G, B channels
        self.curve_steps = cfg.curve_steps
        self.num_filter_parameters = self.channels * self.curve_steps
        self.regressor = tanh_range(*cfg.tone_curve_range)

    def filter_param_regressor(self, features):
        # Separate curves for each channel: L_tr, L_tg, L_tb
        tone_curve = features.view(-1, self.channels, self.curve_steps)
        return self.regressor(tone_curve)

    def process(self, img, param, defog_A=None, IcA=None):
        # Vectorized implementation - single GPU kernel launch
        # Apply per-channel tone curves as per design: P_o = (L_tr(r_i), L_tg(g_i), L_tb(b_i))
        B, C, H, W = img.shape

        # Create thresholds: [0/curve_steps, 1/curve_steps, ..., (curve_steps-1)/curve_steps]
        thresholds = torch.arange(self.curve_steps, dtype=img.dtype, device=img.device) / self.curve_steps

        # Expand img to (B, C, H, W, curve_steps) for broadcasting
        img_expanded = img.unsqueeze(-1)

        # Expand thresholds to (1, 1, 1, 1, curve_steps) for broadcasting
        thresholds_expanded = thresholds.view(1, 1, 1, 1, -1)

        # Vectorized clamping: clamp(img - threshold, 0, 1/curve_steps)
        # This computes all curve_steps simultaneously
        clamped_values = torch.clamp(
            img_expanded - thresholds_expanded, 
            min=0.0, 
            max=1.0 / self.curve_steps
        )

        # Multiply by tone curve parameters
        # tone_curve shape: (B, C, 1, 1, curve_steps)
        tone_curve = param.unsqueeze(2).unsqueeze(2)

        # Sum across curve_steps dimension
        total_image = torch.sum(clamped_values * tone_curve, dim=-1)

        # Normalize by sum of curve parameters
        tone_curve_sum = torch.sum(tone_curve, dim=-1, keepdim=True) + 1e-30
        total_image *= self.curve_steps / tone_curve_sum.squeeze(-1)

        return total_image


class ContrastFilter(Filter):
    def __init__(self, cfg):
        super(ContrastFilter, self).__init__(cfg)
        self.short_name = "Ct"
        self.num_filter_parameters = 1
        self.regressor = nn.Tanh()

    def filter_param_regressor(self, features):
        return self.regressor(features)

    def process(self, img, param, defog_A=None, IcA=None):
        luminance = torch.clamp(rgb2lum(img), 0.0, 1.0).unsqueeze(1)
        contrast_lum = -torch.cos(np.pi * luminance) * 0.5 + 0.5
        contrast_image = img / (luminance + 1e-6) * contrast_lum
        return lerp(img, contrast_image, param.unsqueeze(-1).unsqueeze(-1))


class SaturationPlusFilter(Filter):
    def __init__(self, cfg):
        super(SaturationPlusFilter, self).__init__(cfg)
        self.short_name = "S+"
        self.num_filter_parameters = 1
        self.regressor = nn.Sigmoid()

    def filter_param_regressor(self, features):
        return self.regressor(features)

    def rgb_to_hsv(self, rgb):
        # Implementation from kornia
        r, g, b = rgb[:, 0, :, :], rgb[:, 1, :, :], rgb[:, 2, :, :]
        max_c, _ = torch.max(rgb, dim=1)
        min_c, _ = torch.min(rgb, dim=1)
        delta = max_c - min_c

        h = torch.zeros_like(r)
        s = torch.zeros_like(r)

        s = torch.where(max_c > 1e-5, delta / max_c, s)

        h = torch.where(
            delta > 1e-5,
            torch.where(
                max_c == r,
                (g - b) / delta % 6,
                torch.where(max_c == g, (b - r) / delta + 2, (r - g) / delta + 4),
            ),
            h,
        )

        h = h * 60.0
        h = torch.where(h < 0, h + 360, h)

        v = max_c
        return torch.stack([h, s, v], dim=1)

    def hsv_to_rgb(self, hsv):
        # Implementation from kornia
        h, s, v = hsv[:, 0, :, :], hsv[:, 1, :, :], hsv[:, 2, :, :]
        h = h / 60.0
        i = torch.floor(h)
        f = h - i
        p = v * (1.0 - s)
        q = v * (1.0 - f * s)
        t = v * (1.0 - (1.0 - f) * s)

        i = i.long() % 6

        rgb = torch.zeros_like(hsv)

        rgb[i == 0, 0, :, :] = v[i == 0]
        rgb[i == 0, 1, :, :] = t[i == 0]
        rgb[i == 0, 2, :, :] = p[i == 0]

        rgb[i == 1, 0, :, :] = q[i == 1]
        rgb[i == 1, 1, :, :] = v[i == 1]
        rgb[i == 1, 2, :, :] = p[i == 1]

        rgb[i == 2, 0, :, :] = p[i == 2]
        rgb[i == 2, 1, :, :] = v[i == 2]
        rgb[i == 2, 2, :, :] = t[i == 2]

        rgb[i == 3, 0, :, :] = p[i == 3]
        rgb[i == 3, 1, :, :] = q[i == 3]
        rgb[i == 3, 2, :, :] = v[i == 3]

        rgb[i == 4, 0, :, :] = t[i == 4]
        rgb[i == 4, 1, :, :] = p[i == 4]
        rgb[i == 4, 2, :, :] = v[i == 4]

        rgb[i == 5, 0, :, :] = v[i == 5]
        rgb[i == 5, 1, :, :] = p[i == 5]
        rgb[i == 5, 2, :, :] = q[i == 5]

        return rgb

    def process(self, img, param, defog_A=None, IcA=None):
        img = torch.clamp(img, 0.0, 1.0)
        hsv = self.rgb_to_hsv(img)
        s = hsv[:, 1:2, :, :]
        v = hsv[:, 2:3, :, :]

        enhanced_s = s + (1 - s) * (0.5 - torch.abs(0.5 - v)) * 0.8
        hsv1 = torch.cat([hsv[:, 0:1, :, :], enhanced_s, hsv[:, 2:3, :, :]], dim=1)
        full_color = self.hsv_to_rgb(hsv1)

        param = param.unsqueeze(-1).unsqueeze(-1)
        return img * (1.0 - param) + full_color * param
