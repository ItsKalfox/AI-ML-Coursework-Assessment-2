import torch.nn as nn


class ExpressionCNN(nn.Module):
    def __init__(self, num_classes=7, use_batch_norm=False, dropout_conv=0.0, dropout_fc=0.0):
        super().__init__()
        self.num_classes = int(num_classes)
        self.use_batch_norm = bool(use_batch_norm)
        self.dropout_conv = float(dropout_conv)
        self.dropout_fc = float(dropout_fc)

        self.block1 = self._make_block(1, 32)
        self.block2 = self._make_block(32, 64)
        self.block3 = self._make_block(64, 128)

        fc = [nn.Flatten(), nn.Linear(128 * 6 * 6, 256, bias=not self.use_batch_norm)]
        if self.use_batch_norm:
            fc.append(nn.BatchNorm1d(256))
        fc.append(nn.ReLU(inplace=True))
        if self.dropout_fc > 0.0:
            fc.append(nn.Dropout(p=self.dropout_fc))
        fc.append(nn.Linear(256, self.num_classes))

        self.classifier = nn.Sequential(*fc)
        self._init_weights()

    def _make_block(self, in_ch, out_ch):
        use_bias = not self.use_batch_norm
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=use_bias)]
        if self.use_batch_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=use_bias))
        if self.use_batch_norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))

        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        if self.dropout_conv > 0.0:
            layers.append(nn.Dropout2d(p=self.dropout_conv))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)

    def get_config(self):
        return {
            "architecture": "ExpressionCNN",
            "num_classes": self.num_classes,
            "use_batch_norm": self.use_batch_norm,
            "dropout_conv": self.dropout_conv,
            "dropout_fc": self.dropout_fc,
        }

    @classmethod
    def from_config(cls, config):
        return cls(
            num_classes=int(config.get("num_classes", 7)),
            use_batch_norm=bool(config.get("use_batch_norm", False)),
            dropout_conv=float(config.get("dropout_conv", 0.0)),
            dropout_fc=float(config.get("dropout_fc", 0.0)),
        )


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
