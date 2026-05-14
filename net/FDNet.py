"""FDNet for low-light image enhancement."""
import os
import sys

if __package__ is None or __package__ == '':
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from net.HVI_transform import RGB_HVI
from net.transformer_utils import *
from net.LCA import HV_LCA, I_LCA
from net.HLFAE import HLFAE, HLFAE_Lite
from huggingface_hub import PyTorchModelHubMixin


class DetailEnhanceModule(nn.Module):
    """Lightweight detail enhancement head."""
    def __init__(self, channels=3):
        super(DetailEnhanceModule, self).__init__()
        
        self.detail_conv = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
            nn.GELU(),
            nn.Conv2d(32, channels, 3, padding=1, bias=False)
        )
        self.scale = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        return x + self.scale * self.detail_conv(x)


class ChannelsFirstLayerNorm(nn.Module):
    """LayerNorm for channels_first (BCHW) tensor format."""
    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class MLKA(nn.Module):
    """Multi-scale large kernel attention refinement module."""
    def __init__(self, n_feats, use_multi_scale_lka: bool = True, use_multiplicative_modulation: bool = True):
        super().__init__()
        self.use_multi_scale_lka = use_multi_scale_lka
        self.use_multiplicative_modulation = use_multiplicative_modulation
        i_feats = 2 * n_feats

        self.norm = ChannelsFirstLayerNorm(n_feats)
        self.proj_first = nn.Conv2d(n_feats, i_feats, 1, 1, 0)

        if self.use_multi_scale_lka:
            # LKA3 effective receptive field: about 13x13.
            self.LKA3 = nn.Sequential(
                nn.Conv2d(n_feats // 3, n_feats // 3, 3, 1, 1, groups=n_feats // 3),
                nn.Conv2d(n_feats // 3, n_feats // 3, 5, 1, 4, groups=n_feats // 3, dilation=2),
                nn.Conv2d(n_feats // 3, n_feats // 3, 1, 1, 0))
            self.X3 = nn.Conv2d(n_feats // 3, n_feats // 3, 3, 1, 1, groups=n_feats // 3)

            # LKA5 effective receptive field: about 21x21.
            self.LKA5 = nn.Sequential(
                nn.Conv2d(n_feats // 3, n_feats // 3, 5, 1, 2, groups=n_feats // 3),
                nn.Conv2d(n_feats // 3, n_feats // 3, 7, 1, 9, groups=n_feats // 3, dilation=3),
                nn.Conv2d(n_feats // 3, n_feats // 3, 1, 1, 0))
            self.X5 = nn.Conv2d(n_feats // 3, n_feats // 3, 5, 1, 2, groups=n_feats // 3)

            # LKA7 effective receptive field: about 33x33.
            self.LKA7 = nn.Sequential(
                nn.Conv2d(n_feats // 3, n_feats // 3, 7, 1, 3, groups=n_feats // 3),
                nn.Conv2d(n_feats // 3, n_feats // 3, 9, 1, 16, groups=n_feats // 3, dilation=4),
                nn.Conv2d(n_feats // 3, n_feats // 3, 1, 1, 0))
            self.X7 = nn.Conv2d(n_feats // 3, n_feats // 3, 7, 1, 3, groups=n_feats // 3)
        else:
            self.LKA5_s1 = self._make_lka5_branch(n_feats)
            self.X5_s1 = nn.Conv2d(n_feats // 3, n_feats // 3, 5, 1, 2, groups=n_feats // 3)
            self.LKA5_s2 = self._make_lka5_branch(n_feats)
            self.X5_s2 = nn.Conv2d(n_feats // 3, n_feats // 3, 5, 1, 2, groups=n_feats // 3)
            self.LKA5_s3 = self._make_lka5_branch(n_feats)
            self.X5_s3 = nn.Conv2d(n_feats // 3, n_feats // 3, 5, 1, 2, groups=n_feats // 3)

        self.proj_last = nn.Conv2d(n_feats, n_feats, 1, 1, 0)
        self.scale = nn.Parameter(torch.zeros((1, n_feats, 1, 1)))
    
    def _make_lka5_branch(self, n_feats):
        branch_feats = n_feats // 3
        return nn.Sequential(
            nn.Conv2d(branch_feats, branch_feats, 5, 1, 2, groups=branch_feats),
            nn.Conv2d(branch_feats, branch_feats, 7, 1, 9, groups=branch_feats, dilation=3),
            nn.Conv2d(branch_feats, branch_feats, 1, 1, 0))

    def forward(self, x):
        shortcut = x
        x = self.norm(x)
        x = self.proj_first(x)
        a, x = torch.chunk(x, 2, dim=1)
        a_1, a_2, a_3 = torch.chunk(a, 3, dim=1)
        if self.use_multi_scale_lka:
            a = torch.cat([
                self.LKA3(a_1) * self.X3(a_1),
                self.LKA5(a_2) * self.X5(a_2),
                self.LKA7(a_3) * self.X7(a_3)
            ], dim=1)
        else:
            a = torch.cat([
                self.LKA5_s1(a_1) * self.X5_s1(a_1),
                self.LKA5_s2(a_2) * self.X5_s2(a_2),
                self.LKA5_s3(a_3) * self.X5_s3(a_3)
            ], dim=1)
        
        if self.use_multiplicative_modulation:
            fused = x * a
        else:
            fused = x + a
        
        x = self.proj_last(fused) * self.scale + shortcut
        return x


class FDNet(nn.Module, PyTorchModelHubMixin):
    """HVI-FDNet frequency decoupling network."""
    def __init__(self, 
                 channels=[36, 36, 72, 144],
                 heads=[1, 2, 4, 8],
                 norm=False,
                 use_hlfae=True,
                 use_mlka=True,
                 hlfae_edge_prior: bool = True,
                 hlfae_adaptive_gate: bool = True,
                 mlka_multi_scale: bool = True,
                 mlka_multiplicative: bool = True):
        super(FDNet, self).__init__()
        
        [ch1, ch2, ch3, ch4] = channels
        [head1, head2, head3, head4] = heads
        self.use_hlfae = use_hlfae
        self.use_mlka = use_mlka
        
        # ==================== HV Path ====================
        self.HVE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(3, ch1, 3, stride=1, padding=0, bias=False)
        )
        self.HVE_block1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.HVE_block2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.HVE_block3 = NormDownsample(ch3, ch4, use_norm=norm)
        
        self.HV_HLFAE0 = HLFAE(ch1, use_edge_prior=hlfae_edge_prior, use_adaptive_gate=hlfae_adaptive_gate)
        self.HV_HLFAE1 = HLFAE(ch2, use_edge_prior=hlfae_edge_prior, use_adaptive_gate=hlfae_adaptive_gate)
        
        self.HVD_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.HVD_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.HVD_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.HVD_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 2, 3, stride=1, padding=0, bias=False)
        )
        
        self.HV_HLFAE_D0 = HLFAE_Lite(ch1)
        
        # ==================== I Path ====================
        self.IE_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(1, ch1, 3, stride=1, padding=0, bias=False),
        )
        self.IE_block1 = NormDownsample(ch1, ch2, use_norm=norm)
        self.IE_block2 = NormDownsample(ch2, ch3, use_norm=norm)
        self.IE_block3 = NormDownsample(ch3, ch4, use_norm=norm)
        
        self.I_HLFAE0 = HLFAE(ch1, use_edge_prior=hlfae_edge_prior, use_adaptive_gate=hlfae_adaptive_gate)
        self.I_HLFAE1 = HLFAE(ch2, use_edge_prior=hlfae_edge_prior, use_adaptive_gate=hlfae_adaptive_gate)
        
        self.ID_block3 = NormUpsample(ch4, ch3, use_norm=norm)
        self.ID_block2 = NormUpsample(ch3, ch2, use_norm=norm)
        self.ID_block1 = NormUpsample(ch2, ch1, use_norm=norm)
        self.ID_block0 = nn.Sequential(
            nn.ReplicationPad2d(1),
            nn.Conv2d(ch1, 1, 3, stride=1, padding=0, bias=False),
        )
        
        self.I_HLFAE_D0 = HLFAE_Lite(ch1)
        
        # ==================== Cross Attention ====================
        self.HV_LCA1 = HV_LCA(ch2, head2)
        self.HV_LCA2 = HV_LCA(ch3, head3)
        self.HV_LCA3 = HV_LCA(ch4, head4)
        self.HV_LCA4 = HV_LCA(ch4, head4)
        self.HV_LCA5 = HV_LCA(ch3, head3)
        self.HV_LCA6 = HV_LCA(ch2, head2)
        
        self.I_LCA1 = I_LCA(ch2, head2)
        self.I_LCA2 = I_LCA(ch3, head3)
        self.I_LCA3 = I_LCA(ch4, head4)
        self.I_LCA4 = I_LCA(ch4, head4)
        self.I_LCA5 = I_LCA(ch3, head3)
        self.I_LCA6 = I_LCA(ch2, head2)
        
        # ==================== Output Refinement ====================
        self.I_refine = MLKA(
            ch1,
            use_multi_scale_lka=mlka_multi_scale,
            use_multiplicative_modulation=mlka_multiplicative
        )
        self.HV_refine = MLKA(
            ch1,
            use_multi_scale_lka=mlka_multi_scale,
            use_multiplicative_modulation=mlka_multiplicative
        )
        
        self.trans = RGB_HVI()
        self.detail_enhance = DetailEnhanceModule(channels=3)
    
    def set_module_switches(self, use_hlfae=None, use_mlka=None):
        if use_hlfae is not None:
            self.use_hlfae = use_hlfae
        if use_mlka is not None:
            self.use_mlka = use_mlka
    
    def _apply_hlfae(self, module, x):
        if self.use_hlfae:
            return module(x)
        return x
    
    def _apply_mlka(self, module, x):
        if self.use_mlka:
            return module(x)
        return x
        
    def forward(self, x):
        # RGB -> HVI
        hvi = self.trans.HVIT(x)
        i = hvi[:, 2:3, :, :]
        
        # ==================== Encoder ====================
        i_enc0 = self._apply_hlfae(self.I_HLFAE0, self.IE_block0(i))
        hv_0 = self._apply_hlfae(self.HV_HLFAE0, self.HVE_block0(hvi))
        
        i_jump0, hv_jump0 = i_enc0, hv_0
        
        i_enc1 = self._apply_hlfae(self.I_HLFAE1, self.IE_block1(i_enc0))
        hv_1 = self._apply_hlfae(self.HV_HLFAE1, self.HVE_block1(hv_0))
        
        i_enc2 = self.I_LCA1(i_enc1, hv_1)
        hv_2 = self.HV_LCA1(hv_1, i_enc1)
        
        v_jump1, hv_jump1 = i_enc2, hv_2
        
        i_enc2 = self.IE_block2(i_enc2)
        hv_2 = self.HVE_block2(hv_2)
        
        i_enc3 = self.I_LCA2(i_enc2, hv_2)
        hv_3 = self.HV_LCA2(hv_2, i_enc2)
        
        v_jump2, hv_jump2 = i_enc3, hv_3
        
        i_enc3 = self.IE_block3(i_enc2)
        hv_3 = self.HVE_block3(hv_2)
        
        i_enc4 = self.I_LCA3(i_enc3, hv_3)
        hv_4 = self.HV_LCA3(hv_3, i_enc3)
        
        # ==================== Decoder ====================
        i_dec4 = self.I_LCA4(i_enc4, hv_4)
        hv_4 = self.HV_LCA4(hv_4, i_enc4)
        
        hv_3 = self.HVD_block3(hv_4, hv_jump2)
        i_dec3 = self.ID_block3(i_dec4, v_jump2)
        
        i_dec2 = self.I_LCA5(i_dec3, hv_3)
        hv_2 = self.HV_LCA5(hv_3, i_dec3)
        
        hv_2 = self.HVD_block2(hv_2, hv_jump1)
        i_dec2 = self.ID_block2(i_dec2, v_jump1)
        
        i_dec1 = self.I_LCA6(i_dec2, hv_2)
        hv_1 = self.HV_LCA6(hv_2, i_dec2)
        
        i_dec1 = self._apply_hlfae(self.I_HLFAE_D0, self.ID_block1(i_dec1, i_jump0))
        i_dec1 = self._apply_mlka(self.I_refine, i_dec1)
        i_dec0 = self.ID_block0(i_dec1)
        
        hv_1 = self._apply_hlfae(self.HV_HLFAE_D0, self.HVD_block1(hv_1, hv_jump0))
        hv_1 = self._apply_mlka(self.HV_refine, hv_1)
        hv_0 = self.HVD_block0(hv_1)
        
        # Output
        output_hvi = torch.cat([hv_0, i_dec0], dim=1) + hvi
        output_rgb = self.trans.PHVIT(output_hvi)
        output_rgb = self.detail_enhance(output_rgb)
        
        return output_rgb
    
    def HVIT(self, x):
        return self.trans.HVIT(x)
    
    def PHVIT(self, x):
        return self.trans.PHVIT(x)


if __name__ == '__main__':
    x = torch.randn(1, 3, 256, 256)
    configs = {
        'Full model': dict(
            use_hlfae=True,
            use_mlka=True,
            hlfae_edge_prior=True,
            hlfae_adaptive_gate=True,
            mlka_multi_scale=True,
            mlka_multiplicative=True
        ),
        'HLFAE w/o edge prior': dict(
            use_hlfae=True,
            use_mlka=True,
            hlfae_edge_prior=False,
            hlfae_adaptive_gate=True,
            mlka_multi_scale=True,
            mlka_multiplicative=True
        ),
        'HLFAE w/o adaptive gate': dict(
            use_hlfae=True,
            use_mlka=True,
            hlfae_edge_prior=True,
            hlfae_adaptive_gate=False,
            mlka_multi_scale=True,
            mlka_multiplicative=True
        ),
        'Single-scale MLKA': dict(
            use_hlfae=True,
            use_mlka=True,
            hlfae_edge_prior=True,
            hlfae_adaptive_gate=True,
            mlka_multi_scale=False,
            mlka_multiplicative=True
        ),
        'Additive-fusion MLKA': dict(
            use_hlfae=True,
            use_mlka=True,
            hlfae_edge_prior=True,
            hlfae_adaptive_gate=True,
            mlka_multi_scale=True,
            mlka_multiplicative=False
        )
    }
    
    with torch.no_grad():
        for name, kwargs in configs.items():
            model = FDNet(**kwargs)
            model.eval()
            y = model(x)
            assert list(y.shape) == [1, 3, 256, 256], f'{name} output shape mismatch: {y.shape}'
            params = sum(p.numel() for p in model.parameters()) / 1e6
            print(f'{name}: Input: {x.shape}, Output: {y.shape}, Parameters: {params:.2f}M')
