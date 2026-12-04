"""
Selected Method 2: Pix2Pix, a conditional GAN for colorization (Isola et al., 2017).

Two networks are trained against each other:

- Generator G: the same U-Net with a pretrained ResNet-18 encoder as Method 1. It turns L into ab.
  Using the same generator means the only difference from Method 1 is the adversarial loss, so the
  comparison shows what the GAN adds.
- Discriminator D: a PatchGAN. It looks at [L, ab] and outputs a grid of real/fake scores, one per
  70x70 patch, so it judges local color and texture instead of the whole image at once.

Losses (BCE = binary cross-entropy on logits):
    D: 0.5 * (BCE(D(L, ab_real), 1) + BCE(D(L, G(L)), 0))       learn to tell real from generated
    G: BCE(D(L, G(L)), 1) + l1_weight * |G(L) - ab_real|         fool D, but stay close to the truth

The L1 term keeps the colors faithful; the adversarial term pushes them away from the dull average
that a pure L1/MSE model predicts. `l1_weight` (lambda, 100 in the paper) balances the two
and is varied in Scenario 5.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.unet_resnet18 import UNetResNet18


class PatchDiscriminator(nn.Module):
    """
    PatchGAN discriminator.

    With `num_layers=3` every output score sees a 70x70 patch of the input; a 256x256 image gives a
    30x30 grid of scores. Input is [L, ab] (3 channels) so D judges whether the colors fit the image.
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64, num_layers: int = 3) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        channels = base_channels
        for i in range(1, num_layers + 1):
            out_channels = min(base_channels * 2 ** i, base_channels * 8)
            stride = 2 if i < num_layers else 1  # the last block keeps the resolution
            layers += [
                nn.Conv2d(channels, out_channels, kernel_size=4, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            channels = out_channels
        layers.append(nn.Conv2d(channels, 1, kernel_size=4, stride=1, padding=1))  # one logit per patch
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Pix2Pix initialization: weights from N(0, 0.02)."""
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight, 1.0, 0.02)
            nn.init.zeros_(module.bias)

    def forward(self, L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([L, ab], dim=1))


class Pix2PixColorizer(nn.Module):
    """
    Generator + discriminator in one module, so one checkpoint holds both.

    `forward(L)` runs only the generator, so evaluation and inference treat Pix2Pix exactly like the
    regression models. The training loop uses `discriminator_loss` and `generator_loss`.
    """

    is_gan = True

    def __init__(self, pretrained: bool = True, disc_base_channels: int = 64, disc_layers: int = 3) -> None:
        super().__init__()
        self.generator = UNetResNet18(pretrained=pretrained)
        self.discriminator = PatchDiscriminator(3, disc_base_channels, disc_layers)

    def forward(self, L: torch.Tensor) -> torch.Tensor:
        return self.generator(L)

    def discriminator_loss(self, L: torch.Tensor, ab_real: torch.Tensor, ab_fake: torch.Tensor) -> torch.Tensor:
        """`ab_fake` must be detached, so this loss only updates the discriminator."""
        real_logits = self.discriminator(L, ab_real)
        fake_logits = self.discriminator(L, ab_fake)
        real_loss = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
        fake_loss = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
        return 0.5 * (real_loss + fake_loss)

    def generator_loss(
        self,
        L: torch.Tensor,
        ab_real: torch.Tensor,
        ab_fake: torch.Tensor,
        l1_weight: float,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Returns (total generator loss, {"adv": adversarial part, "l1": L1 part})."""
        fake_logits = self.discriminator(L, ab_fake)
        adv_loss = F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))
        l1_loss = F.l1_loss(ab_fake, ab_real)
        return adv_loss + l1_weight * l1_loss, {"adv": adv_loss, "l1": l1_loss}
