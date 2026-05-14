import torch
import torch.nn as nn
import torch.nn.functional as F
from loss.vgg_arch import VGGFeatureExtractor, Registry
from loss.loss_utils import *


_reduction_modes = ['none', 'mean', 'sum']

class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * l1_loss(
            pred, target, weight, reduction=self.reduction)


class CharbonnierLoss(nn.Module):
    """Smooth L1-style Charbonnier loss."""
    def __init__(self, loss_weight=1.0, eps=1e-6):
        super(CharbonnierLoss, self).__init__()
        self.loss_weight = loss_weight
        self.eps = eps
        
    def forward(self, pred, target):
        diff = pred - target
        loss = torch.mean(torch.sqrt(diff * diff + self.eps))
        return self.loss_weight * loss


class ColorConsistencyLoss(nn.Module):
    """Color consistency loss based on channel statistics."""
    def __init__(self, loss_weight=1.0):
        super(ColorConsistencyLoss, self).__init__()
        self.loss_weight = loss_weight
        
    def forward(self, pred, target):
        eps = 1e-8
        
        pred_mean = torch.mean(pred, dim=[2, 3])
        target_mean = torch.mean(target, dim=[2, 3])
        mean_loss = F.mse_loss(pred_mean, target_mean)
        
        pred_std = torch.std(pred, dim=[2, 3]) + eps
        target_std = torch.std(target, dim=[2, 3]) + eps
        std_loss = F.mse_loss(pred_std, target_std)
        
        def channel_correlation(x):
            b, c, h, w = x.shape
            x_flat = x.view(b, c, -1)
            x_mean = x_flat.mean(dim=2, keepdim=True)
            x_centered = x_flat - x_mean
            cov = torch.bmm(x_centered, x_centered.transpose(1, 2)) / (h * w + eps)
            return cov
        
        pred_cov = channel_correlation(pred)
        target_cov = channel_correlation(target)
        cov_loss = F.mse_loss(pred_cov, target_cov)
        
        return self.loss_weight * (mean_loss + std_loss + 0.5 * cov_loss)


class LuminanceConsistencyLoss(nn.Module):
    """Luminance consistency loss for low-light enhancement."""
    def __init__(self, loss_weight=1.0):
        super(LuminanceConsistencyLoss, self).__init__()
        self.loss_weight = loss_weight
        self.register_buffer('lum_weights', torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))
        
    def forward(self, pred, target):
        eps = 1e-8
        
        weights = self.lum_weights.to(pred.dtype)
        pred_lum = torch.sum(pred * weights, dim=1, keepdim=True)
        target_lum = torch.sum(target * weights, dim=1, keepdim=True)
        
        lum_loss = F.l1_loss(pred_lum, target_lum)
        
        def local_contrast(x, kernel_size=5):
            padding = kernel_size // 2
            mean = F.avg_pool2d(x, kernel_size, stride=1, padding=padding)
            sq_mean = F.avg_pool2d(x ** 2, kernel_size, stride=1, padding=padding)
            variance = torch.clamp(sq_mean - mean ** 2, min=0)
            return variance
        
        pred_contrast = local_contrast(pred_lum)
        target_contrast = local_contrast(target_lum)
        contrast_loss = F.l1_loss(pred_contrast, target_contrast)
        
        return self.loss_weight * (lum_loss + 0.5 * contrast_loss)


class FrequencyLoss(nn.Module):
    """Frequency loss using a Laplacian high-pass filter."""
    def __init__(self, loss_weight=1.0):
        super(FrequencyLoss, self).__init__()
        self.loss_weight = loss_weight
        kernel = torch.tensor([[0, 1, 0],
                               [1, -4, 1],
                               [0, 1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('kernel', kernel)
        
    def forward(self, pred, target):
        c = pred.shape[1]
        kernel = self.kernel.repeat(c, 1, 1, 1).to(pred.device)
        pred_hf = F.conv2d(pred, kernel, padding=1, groups=c)
        target_hf = F.conv2d(target, kernel, padding=1, groups=c)
        
        return self.loss_weight * F.l1_loss(pred_hf, target_hf)


class FocalFrequencyLoss(nn.Module):
    """Focal frequency loss."""
    def __init__(self, loss_weight=1.0, alpha=1.0):
        super(FocalFrequencyLoss, self).__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        
    def forward(self, pred, target):
        pred_freq = torch.fft.rfft2(pred.contiguous(), norm='ortho')
        target_freq = torch.fft.rfft2(target.contiguous(), norm='ortho')
        
        freq_dist = (pred_freq.real - target_freq.real) ** 2 + \
                    (pred_freq.imag - target_freq.imag) ** 2
        
        weight = freq_dist / (freq_dist.amax(dim=(-2, -1), keepdim=True) + 1e-8)
        weight = weight.detach()
        weight = weight ** self.alpha
        
        loss = (weight * freq_dist).mean()
        return self.loss_weight * loss
        
        
        
class EdgeLoss(nn.Module):
    def __init__(self,loss_weight=1.0, reduction='mean'):
        super(EdgeLoss, self).__init__()
        k = torch.Tensor([[.05, .25, .4, .25, .05]])
        self.kernel = torch.matmul(k.t(),k).unsqueeze(0).repeat(3,1,1,1).cuda()

        self.weight = loss_weight
        
    def conv_gauss(self, img):
        n_channels, _, kw, kh = self.kernel.shape
        img = F.pad(img, (kw//2, kh//2, kw//2, kh//2), mode='replicate')
        return F.conv2d(img, self.kernel, groups=n_channels)

    def laplacian_kernel(self, current):
        filtered    = self.conv_gauss(current)
        down        = filtered[:,:,::2,::2]
        new_filter  = torch.zeros_like(filtered)
        new_filter[:,:,::2,::2] = down*4
        filtered    = self.conv_gauss(new_filter)
        diff = current - filtered
        return diff

    def forward(self, x, y):
        loss = mse_loss(self.laplacian_kernel(x), self.laplacian_kernel(y))
        return loss*self.weight


class PerceptualLoss(nn.Module):
    """Perceptual loss with commonly used style loss.

    Args:
        layer_weights (dict): The weight for each layer of vgg feature.
            Here is an example: {'conv5_4': 1.}, which means the conv5_4
            feature layer (before relu5_4) will be extracted with weight
            1.0 in calculting losses.
        vgg_type (str): The type of vgg network used as feature extractor.
            Default: 'vgg19'.
        use_input_norm (bool):  If True, normalize the input image in vgg.
            Default: True.
        range_norm (bool): If True, norm images with range [-1, 1] to [0, 1].
            Default: False.
        perceptual_weight (float): If `perceptual_weight > 0`, the perceptual
            loss will be calculated and the loss will multiplied by the
            weight. Default: 1.0.
        style_weight (float): If `style_weight > 0`, the style loss will be
            calculated and the loss will multiplied by the weight.
            Default: 0.
        criterion (str): Criterion used for perceptual loss. Default: 'l1'.
    """

    def __init__(self,
                 layer_weights,
                 vgg_type='vgg19',
                 use_input_norm=True,
                 range_norm=True,
                 perceptual_weight=1.0,
                 style_weight=0.,
                 criterion='l1'):
        super(PerceptualLoss, self).__init__()
        self.perceptual_weight = perceptual_weight
        self.style_weight = style_weight
        self.layer_weights = layer_weights
        self.vgg = VGGFeatureExtractor(
            layer_name_list=list(layer_weights.keys()),
            vgg_type=vgg_type,
            use_input_norm=use_input_norm,
            range_norm=range_norm)

        self.criterion_type = criterion
        if self.criterion_type == 'l1':
            self.criterion = torch.nn.L1Loss()
        elif self.criterion_type == 'l2':
            self.criterion = torch.nn.L2loss()
        elif self.criterion_type == 'mse':
            self.criterion = torch.nn.MSELoss(reduction='mean')
        elif self.criterion_type == 'fro':
            self.criterion = None
        else:
            raise NotImplementedError(f'{criterion} criterion has not been supported.')

    def forward(self, x, gt):
        """Forward function.

        Args:
            x (Tensor): Input tensor with shape (n, c, h, w).
            gt (Tensor): Ground-truth tensor with shape (n, c, h, w).

        Returns:
            Tensor: Forward results.
        """
        # extract vgg features
        x_features = self.vgg(x)
        gt_features = self.vgg(gt.detach())

        # calculate perceptual loss
        if self.perceptual_weight > 0:
            percep_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    percep_loss += torch.norm(x_features[k] - gt_features[k], p='fro') * self.layer_weights[k]
                else:
                    percep_loss += self.criterion(x_features[k], gt_features[k]) * self.layer_weights[k]
            percep_loss *= self.perceptual_weight
        else:
            percep_loss = None

        # calculate style loss
        if self.style_weight > 0:
            style_loss = 0
            for k in x_features.keys():
                if self.criterion_type == 'fro':
                    style_loss += torch.norm(
                        self._gram_mat(x_features[k]) - self._gram_mat(gt_features[k]), p='fro') * self.layer_weights[k]
                else:
                    style_loss += self.criterion(self._gram_mat(x_features[k]), self._gram_mat(
                        gt_features[k])) * self.layer_weights[k]
            style_loss *= self.style_weight
        else:
            style_loss = None

        return percep_loss, style_loss




class SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True,weight=1.):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)
        self.weight = weight

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel

        return (1. - map_ssim(img1, img2, window, self.window_size, channel, self.size_average)) * self.weight


class MS_SSIM(torch.nn.Module):
    """Multi-scale SSIM loss."""
    def __init__(self, window_size=11, size_average=True, weight=1.0, levels=5):
        super(MS_SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.weight = weight
        self.levels = levels
        self.level_weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        
    def forward(self, img1, img2):
        device = img1.device
        b, c, h, w = img1.shape
        
        min_size = self.window_size * (2 ** (self.levels - 1))
        if h < min_size or w < min_size:
            window = create_window(self.window_size, c).to(device).type_as(img1)
            return (1.0 - map_ssim(img1, img2, window, self.window_size, c, self.size_average)) * self.weight
        
        msssim_vals = []
        for i in range(self.levels):
            window = create_window(self.window_size, c).to(device).type_as(img1)
            ssim_val = map_ssim(img1, img2, window, self.window_size, c, self.size_average)
            msssim_vals.append(ssim_val)
            
            if i < self.levels - 1:
                img1 = F.avg_pool2d(img1, 2)
                img2 = F.avg_pool2d(img2, 2)
        
        msssim = 1.0
        for i, (ssim_val, wt) in enumerate(zip(msssim_vals, self.level_weights[:self.levels])):
            msssim = msssim * (ssim_val.clamp(min=1e-8) ** wt)
        
        return (1.0 - msssim) * self.weight


class CombinedSSIMLoss(torch.nn.Module):
    """Combined single-scale and multi-scale SSIM loss."""
    def __init__(self, weight=1.0, alpha=0.5):
        super(CombinedSSIMLoss, self).__init__()
        self.ssim = SSIM(weight=1.0)
        self.ms_ssim = MS_SSIM(weight=1.0, levels=4)
        self.weight = weight
        self.alpha = alpha
        
    def forward(self, img1, img2):
        ssim_loss = self.ssim(img1, img2)
        ms_ssim_loss = self.ms_ssim(img1, img2)
        return self.weight * (self.alpha * ssim_loss + (1 - self.alpha) * ms_ssim_loss)


