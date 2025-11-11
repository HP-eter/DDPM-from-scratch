import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianFourrierProjection(nn.Module):
    def __init__(self, embed_dim, scale=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, x):
        x_proj = x[:, None] * self.W[None, :] * 2 * torch.pi
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


class Dense(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.dense = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x = self.dense(x)[
            ..., None, None
        ]  # (B, C, 1, 1) for easy add with (B, C, H, W)
        return x


class SimpleUnet(nn.Module):
    """
    Time and label conditioned U-Net
    """

    def __init__(self, channels=[32, 64, 128, 256], embed_dim=256, num_classes=10):
        super().__init__()
        self.embed = nn.Sequential(
            GaussianFourrierProjection(embed_dim), nn.Linear(embed_dim, embed_dim)
        )
        # label embeddings: classes 0..9 plus a learned null token at index num_classes
        self.num_classes = num_classes
        self.null_label_id = num_classes
        self.label_emb = nn.Embedding(
            num_embeddings=num_classes + 1, embedding_dim=embed_dim
        )

        # U-Net Encoding
        self.conv1 = nn.Conv2d(1, channels[0], 3, stride=1, bias=False)
        self.dense1 = Dense(embed_dim, channels[0])
        self.gnorm1 = nn.GroupNorm(num_groups=4, num_channels=channels[0])

        self.conv2 = nn.Conv2d(
            in_channels=channels[0],
            out_channels=channels[1],
            kernel_size=3,
            stride=2,
            bias=False,
        )
        self.dense2 = Dense(embed_dim, channels[1])
        self.gnorm2 = nn.GroupNorm(num_groups=32, num_channels=channels[1])

        self.conv3 = nn.Conv2d(
            in_channels=channels[1],
            out_channels=channels[2],
            kernel_size=3,
            stride=2,
            bias=False,
        )
        self.dense3 = Dense(embed_dim, channels[2])
        self.gnorm3 = nn.GroupNorm(num_groups=32, num_channels=channels[2])

        self.conv4 = nn.Conv2d(
            in_channels=channels[2],
            out_channels=channels[3],
            kernel_size=3,
            stride=2,
            bias=False,
        )
        self.dense4 = Dense(embed_dim, channels[3])
        self.gnorm4 = nn.GroupNorm(num_groups=32, num_channels=channels[3])

        # U-Net Decoding
        self.tconv4 = nn.ConvTranspose2d(
            in_channels=channels[3],
            out_channels=channels[2],
            kernel_size=3,
            stride=2,
            bias=False,
        )
        self.dense5 = Dense(embed_dim, channels[2])
        self.tgnorm4 = nn.GroupNorm(32, num_channels=channels[2])

        self.tconv3 = nn.ConvTranspose2d(
            in_channels=channels[2] + channels[2],
            out_channels=channels[1],
            kernel_size=3,
            stride=2,
            bias=False,
            output_padding=1,
        )
        self.dense6 = Dense(embed_dim, channels[1])
        self.tgnorm3 = nn.GroupNorm(32, num_channels=channels[1])

        self.tconv2 = nn.ConvTranspose2d(
            in_channels=channels[1] + channels[1],
            out_channels=channels[0],
            kernel_size=3,
            stride=2,
            bias=False,
            output_padding=1,
        )
        self.dense7 = Dense(embed_dim, channels[0])
        self.tgnorm2 = nn.GroupNorm(32, num_channels=channels[0])

        self.tconv1 = nn.ConvTranspose2d(channels[0] + channels[0], 1, 3, stride=1)

        self.act = lambda x: x * torch.sigmoid(x)  # swich activation

    def forward(self, x, t, y=None):
        B = x.shape[0]
        # t en float (B,) — accepte scalaire
        t = t.to(x.device, torch.float32).flatten()
        if t.numel() == 1:
            t = t.expand(B)
        assert t.numel() == B, f"t size {t.numel()} != batch {B}"
        # y en long (B,) — accepte None ou scalaire
        y = (
            torch.full((B,), self.null_label_id, device=x.device, dtype=torch.long)
            if y is None
            else y.to(x.device, torch.long).flatten()
        )
        if y.numel() == 1:
            y = y.expand(B)
        assert y.numel() == B, f"y size {y.numel()} != batch {B}"

        embed_t = self.embed(t)  # (B, embed_dim)
        embed_y = self.label_emb(y)  # (B, embed_dim)
        embed = self.act(embed_t + embed_y)

        # Downsampling
        h1 = self.conv1(x)
        h1 += self.dense1(embed)  # Incorporating the timesetp information
        h1 = self.gnorm1(h1)
        h1 = self.act(h1)

        h2 = self.conv2(h1)
        h2 += self.dense2(embed)
        h2 = self.gnorm2(h2)
        h2 = self.act(h2)

        h3 = self.conv3(h2)
        h3 += self.dense3(embed)
        h3 = self.gnorm3(h3)
        h3 = self.act(h3)

        h4 = self.conv4(h3)
        h4 += self.dense4(embed)
        h4 = self.gnorm4(h4)
        h4 = self.act(h4)

        # Upsampling
        h = self.tconv4(h4)
        h += self.dense5(embed)
        h = self.tgnorm4(h)
        h = self.act(h)

        h = self.tconv3(torch.cat([h, h3], dim=1))  # U-Net skip
        h += self.dense6(embed)
        h = self.tgnorm3(h)
        h = self.act(h)

        h = self.tconv2(torch.cat([h, h2], dim=1))
        h += self.dense7(embed)
        h = self.tgnorm2(h)
        h = self.act(h)

        h = self.tconv1(torch.cat([h, h1], dim=1))

        return h
