"""Frequency-guided ROI and prototype refinement modules for DE-ViT."""

import torch
from torch import nn
from torch.nn import functional as F

class FFTLowPass(nn.Module):
    """Apply a centered 2-D FFT low-pass filter to ROI feature maps."""

    def __init__(self, keep_ratio=0.5):
        super().__init__()
        self.keep_ratio = keep_ratio

    def forward(self, x):
        _, _, height, width = x.shape
        spectrum = torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1)), dim=(-2, -1))

        keep_h = max(1, int(height * self.keep_ratio / 2))
        keep_w = max(1, int(width * self.keep_ratio / 2))
        center_h, center_w = height // 2, width // 2
        mask = torch.zeros_like(spectrum)
        mask[
            ...,
            center_h - keep_h : center_h + keep_h + (height % 2 == 1),
            center_w - keep_w : center_w + keep_w + (width % 2 == 1),
        ] = 1

        filtered = torch.fft.ifftshift(spectrum * mask, dim=(-2, -1))
        return torch.fft.ifft2(filtered, dim=(-2, -1)).real


class ROIFrequencyEnhancer(nn.Module):
    """Historical ROI high-frequency residual refinement used by the full model."""

    VALID_VARIANTS = {
        "baseline",
        "se",
        "cbam",
        "spatial_attention",
        "ordinary_residual",
        "parameter_matched",
        "low_frequency",
        "high_frequency_residual",
        "non_fft_highpass_residual",
        "random_frequency",
        "no_channel_attention",
        "no_spatial_attention",
        "no_gate",
        "full",
    }

    def __init__(self, dim, reduction=4, keep_ratio=0.5, variant="full",
                 random_frequency_seed=0, residual_scale=1.0):
        super().__init__()
        if variant not in self.VALID_VARIANTS:
            raise ValueError(
                f"Unknown ROI refinement variant {variant!r}; expected one of "
                f"{sorted(self.VALID_VARIANTS)}"
            )
        if random_frequency_seed < 0:
            raise ValueError("random_frequency_seed must be non-negative")
        if residual_scale < 0:
            raise ValueError("residual_scale must be non-negative")
        hidden_dim = max(dim // reduction, 16)
        self.variant = variant
        self.random_frequency_seed = random_frequency_seed
        self.residual_scale = residual_scale
        self.lowpass = FFTLowPass(keep_ratio=keep_ratio)
        self.diff_proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid(),
        )

        # Standard CBAM controls are auxiliary to the historical full branch.
        # Restore the CPU RNG afterwards so adding these controls does not
        # change prototype/common-layer initialization or the full-model run.
        cpu_rng_state = torch.get_rng_state()
        try:
            self.cbam_channel_mlp = nn.Sequential(
                nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
            )
            self.plain_spatial_conv = nn.Conv2d(
                2, 1, kernel_size=7, padding=3, bias=False
            )
        finally:
            torch.set_rng_state(cpu_rng_state)

        active_groups = {
            "diff_proj": {
                "ordinary_residual", "parameter_matched", "low_frequency",
                "high_frequency_residual", "non_fft_highpass_residual",
                "random_frequency", "no_channel_attention",
                "no_spatial_attention", "no_gate", "full",
            },
            "channel_attn": {
                "se", "parameter_matched", "low_frequency",
                "random_frequency", "no_spatial_attention", "no_gate", "full",
            },
            "spatial_attn": {
                "parameter_matched", "low_frequency", "random_frequency",
                "no_channel_attention", "no_gate", "full",
            },
            "gate": {
                "parameter_matched", "low_frequency", "random_frequency",
                "no_channel_attention", "no_spatial_attention", "full",
            },
            "cbam_channel_mlp": {"cbam"},
            "plain_spatial_conv": {"cbam", "spatial_attention"},
        }
        for module_name, active_variants in active_groups.items():
            if self.variant not in active_variants:
                for parameter in getattr(self, module_name).parameters():
                    parameter.requires_grad = False

    def _standard_spatial_weight(self, x):
        average = x.mean(dim=1, keepdim=True)
        maximum = x.max(dim=1, keepdim=True).values
        return torch.sigmoid(
            self.plain_spatial_conv(torch.cat([average, maximum], dim=1))
        )

    def _cbam(self, x):
        average = F.adaptive_avg_pool2d(x, 1)
        maximum = F.adaptive_max_pool2d(x, 1)
        channel_weight = torch.sigmoid(
            self.cbam_channel_mlp(average)
            + self.cbam_channel_mlp(maximum)
        )
        x_attended = x * channel_weight
        return x_attended * self._standard_spatial_weight(x_attended)

    def _random_frequency_component(self, x):
        _, _, height, width = x.shape
        spectrum = torch.fft.fftshift(
            torch.fft.fft2(x, dim=(-2, -1)), dim=(-2, -1)
        )
        keep_h = max(1, int(height * self.lowpass.keep_ratio / 2))
        keep_w = max(1, int(width * self.lowpass.keep_ratio / 2))
        kept_height = min(height, 2 * keep_h + (height % 2 == 1))
        kept_width = min(width, 2 * keep_w + (width % 2 == 1))
        keep_count = kept_height * kept_width

        generator = torch.Generator()
        generator.manual_seed(
            self.random_frequency_seed + height * 1009 + width * 9176
        )
        selected = torch.randperm(height * width, generator=generator)[
            :keep_count
        ]
        mask = torch.zeros(height * width, dtype=torch.float32)
        mask[selected] = 1.0
        mask = mask.reshape(1, 1, height, width).to(
            device=x.device, dtype=spectrum.dtype
        )
        filtered = torch.fft.ifftshift(spectrum * mask, dim=(-2, -1))
        return torch.fft.ifft2(filtered, dim=(-2, -1)).real

    def _frequency_guided_fusion(self, x, context, use_channel=True,
                                 use_spatial=True, use_gate=True):
        context = self.diff_proj(context)
        x_attended = x
        if use_channel:
            x_attended = x_attended * self.channel_attn(context)
        if use_spatial:
            x_attended = x_attended * self.spatial_attn(context)
        if use_gate:
            gate = self.gate(torch.cat([x, x_attended], dim=1))
            x_attended = gate * x_attended
        return x + self.residual_scale * x_attended

    def forward(self, x):
        if self.variant == "baseline":
            return x
        if self.variant == "se":
            return x * self.channel_attn(x)
        if self.variant == "cbam":
            return self._cbam(x)
        if self.variant == "spatial_attention":
            return x * self._standard_spatial_weight(x)
        if self.variant == "ordinary_residual":
            return x + self.residual_scale * self.diff_proj(x)

        x_low = self.lowpass(x)
        high_frequency = x - x_low
        if self.variant == "parameter_matched":
            return self._frequency_guided_fusion(x, x)
        if self.variant == "low_frequency":
            return self._frequency_guided_fusion(x, x_low)
        if self.variant == "high_frequency_residual":
            return x + self.residual_scale * self.diff_proj(high_frequency)
        if self.variant == "non_fft_highpass_residual":
            local_low_frequency = F.avg_pool2d(
                x,
                kernel_size=3,
                stride=1,
                padding=1,
                count_include_pad=False,
            )
            return x + self.residual_scale * self.diff_proj(
                x - local_low_frequency
            )
        if self.variant == "random_frequency":
            random_component = self._random_frequency_component(x)
            return self._frequency_guided_fusion(
                x, x - random_component
            )
        if self.variant == "no_channel_attention":
            return self._frequency_guided_fusion(
                x, high_frequency, use_channel=False
            )
        if self.variant == "no_spatial_attention":
            return self._frequency_guided_fusion(
                x, high_frequency, use_spatial=False
            )
        if self.variant == "no_gate":
            return self._frequency_guided_fusion(
                x, high_frequency, use_gate=False
            )
        return self._frequency_guided_fusion(x, high_frequency)


class afterPrototypeFrequencyEnhancer(nn.Module):
    """
    Prototype-level frequency enhancement.
    Input : [num_classes, dim]
    Output: [num_classes, dim]
    """
    def __init__(self, dim, reduction=4, max_scale=0.8, warmup_iters=80):
        super().__init__()
        hidden_dim = max(dim // reduction, 16)

        self.max_scale = max_scale
        self.warmup_iters = warmup_iters

        self.amp_mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, dim, bias=False)
        )

        self.phase_mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, dim, bias=False)
        )

    def forward(self, proto, cur_iter=None):
        proto_fft = torch.fft.fft(proto, dim=-1)

        amp = torch.abs(proto_fft)
        phase = torch.angle(proto_fft)

        amp_enh = amp + self.amp_mlp(amp)
        phase_enh = phase + self.phase_mlp(phase)

        real = amp_enh * torch.cos(phase_enh)
        imag = amp_enh * torch.sin(phase_enh)
        proto_fft_enh = torch.complex(real, imag)

        proto_rec = torch.fft.ifft(proto_fft_enh, dim=-1).real
        delta = proto_rec - proto

        if cur_iter is None:
            warmup_ratio = 1.0
        else:
            warmup_ratio = min(1.0, float(cur_iter) / float(self.warmup_iters))

        current_scale = self.max_scale * warmup_ratio

        out = proto + current_scale * delta
        out = F.normalize(out, dim=-1)

        return out, delta, current_scale 
class PrototypeFrequencyEnhancer(nn.Module):
    """
    Prototype-level frequency enhancement.
    Input : [num_classes, dim]
    Output: [num_classes, dim]
    """
    VALID_VARIANTS = {
        "original",
        "mlp",
        "amplitude_only",
        "phase_only",
        "amplitude_phase",
        "no_residual",
        "full",
    }

    def __init__(self, dim, reduction=4, permute_channels=False,
                 channel_permutation_seed=0, variant="full"):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, got {reduction}")
        if permute_channels and channel_permutation_seed < 0:
            raise ValueError(
                "channel_permutation_seed must be non-negative when channel "
                "permutation is enabled"
            )
        if variant not in self.VALID_VARIANTS:
            raise ValueError(
                f"Unknown prototype refinement variant {variant!r}; expected "
                f"one of {sorted(self.VALID_VARIANTS)}"
            )

        hidden_dim = max(dim // reduction, 16)

        # Use a private CPU generator so constructing this ablation does not
        # consume or change the model/data-loader RNG streams.  The buffers are
        # intentionally non-persistent: the experiment config is authoritative,
        # so a common initialization checkpoint cannot overwrite a requested
        # permutation with the permutation from the checkpoint that created it.
        if permute_channels:
            generator = torch.Generator()
            generator.manual_seed(channel_permutation_seed)
            channel_permutation = torch.randperm(dim, generator=generator)
        else:
            channel_permutation = torch.arange(dim)
        inverse_channel_permutation = torch.argsort(channel_permutation)
        self.register_buffer("channel_permutation", channel_permutation, False)
        self.register_buffer(
            "inverse_channel_permutation", inverse_channel_permutation, False
        )
        self.permute_channels = permute_channels
        self.channel_permutation_seed = channel_permutation_seed
        self.variant = variant

        # amplitude branch
        self.amp_mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, dim, bias=False)
        )

        # phase branch
        self.phase_mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, dim, bias=False)
        )

        # residual gate
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim, bias=False),
            nn.Sigmoid()
        )
        self.res_scale = nn.Parameter(torch.tensor(1.0))

        active_groups = {
            "amp_mlp": {
                "mlp", "amplitude_only", "amplitude_phase",
                "no_residual", "full",
            },
            "phase_mlp": {
                "mlp", "phase_only", "amplitude_phase",
                "no_residual", "full",
            },
            # The historical gate is declared for compatibility but is not
            # used by any current forward variant.
            "gate": set(),
        }
        for module_name, active_variants in active_groups.items():
            if self.variant not in active_variants:
                for parameter in getattr(self, module_name).parameters():
                    parameter.requires_grad = False
        if self.variant in {"original", "amplitude_phase"}:
            self.res_scale.requires_grad = False

    def forward(self, proto):
        """
        proto: [Ncls, C]
        """
        if proto.shape[-1] != self.channel_permutation.numel():
            raise ValueError(
                "Prototype embedding dimension does not match the configured "
                f"permutation: {proto.shape[-1]} vs "
                f"{self.channel_permutation.numel()}"
            )

        if self.variant == "original":
            return proto

        # All classes use the same fixed coordinate permutation.  Everything
        # in the frequency module, including residual fusion and normalization,
        # operates in that permuted coordinate system.
        proto_permuted = proto.index_select(-1, self.channel_permutation)

        if self.variant == "mlp":
            # Direct embedding-space refinement using both MLP parameter sets.
            # Their summed outputs are equivalent to one two-layer MLP with a
            # 2*hidden bottleneck, matching the two spectral branches' learned
            # parameter count while removing FFT-specific processing.
            delta = (
                self.amp_mlp(proto_permuted)
                + self.phase_mlp(proto_permuted)
            )
            out = proto_permuted + self.res_scale * delta
            out = F.normalize(out, dim=-1)
            return out.index_select(-1, self.inverse_channel_permutation)

        # 1D FFT along embedding dimension
        proto_fft = torch.fft.fft(proto_permuted, dim=-1)

        amp = torch.abs(proto_fft)          # [Ncls, C]
        phase = torch.angle(proto_fft)      # [Ncls, C]

        # Branch ablations retain the same reconstruction and residual path;
        # only the selected spectral component is learnably refined.
        use_amplitude = self.variant in {
            "amplitude_only", "amplitude_phase", "no_residual", "full"
        }
        use_phase = self.variant in {
            "phase_only", "amplitude_phase", "no_residual", "full"
        }
        amp_enh = amp + self.amp_mlp(amp) if use_amplitude else amp
        phase_enh = phase + self.phase_mlp(phase) if use_phase else phase
        #创新2.1phase_enh = phase
        # reconstruct complex spectrum
        real = amp_enh * torch.cos(phase_enh)
        imag = amp_enh * torch.sin(phase_enh)
        proto_fft_enh = torch.complex(real, imag)

        # inverse FFT
        proto_rec = torch.fft.ifft(proto_fft_enh, dim=-1).real
        delta = proto_rec - proto_permuted
        # gated residual fusion
        #gate = self.gate(torch.cat([proto, proto_rec], dim=-1))
        """#创新2.2
       
        delta = proto_rec - proto
        gate = self.gate(torch.cat([proto, delta], dim=-1))
        print("proto gate mean:", gate.mean().item())
        print("proto gate std :", gate.std().item())
        print("proto delta norm:", delta.norm(dim=-1).mean().item())
        out = proto + self.res_scale * gate * delta#结束"""
        if self.variant == "amplitude_phase":
            # Both spectral branches with direct reconstruction. Since
            # delta = P_rec - P, the unit residual update below is exactly
            # P + delta = P_rec (before normalization).
            out = proto_permuted + delta
        elif self.variant == "no_residual":
            # Remove the identity shortcut P from P + alpha * Delta P.
            out = self.res_scale * delta
        else:
            out = proto_permuted + self.res_scale * delta
        #out = proto + gate * proto_rec

        # normalize for cosine-like matching
        out = F.normalize(out, dim=-1)

        # Restore the backbone's original coordinate order before matching
        # against query ROI features.
        return out.index_select(-1, self.inverse_channel_permutation)
