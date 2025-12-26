"""
Pix2Pix Generator (U-Net) and Discriminator (PatchGAN)
"""
import torch
import torch.nn as nn


class UNetBlock(nn.Module):
    """U-Net building block"""
    def __init__(self, in_channels, out_channels, down=True, use_dropout=False):
        super(UNetBlock, self).__init__()
        self.down = down
        
        if down:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True)
            )
        else:
            self.conv = nn.Sequential(
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            self.dropout = nn.Dropout(0.5) if use_dropout else nn.Identity()
    
    def forward(self, x, skip=None):
        if self.down:
            return self.conv(x)
        else:
            x = self.conv(x)
            if skip is not None:
                x = torch.cat([x, skip], dim=1)
            x = self.dropout(x)
            return x


class Generator(nn.Module):
    """
    U-Net Generator for Pix2Pix
    Standard architecture: 8 encoder layers, 8 decoder layers with skip connections
    """
    def __init__(self, input_channels=3, output_channels=3, ngf=64):
        super(Generator, self).__init__()
        
        # Encoder (downsampling) - 7 layers: 256->128->64->32->16->8->4->2
        self.down1 = nn.Conv2d(input_channels, ngf, kernel_size=4, stride=2, padding=1, bias=False)
        self.down2 = UNetBlock(ngf, ngf * 2, down=True)
        self.down3 = UNetBlock(ngf * 2, ngf * 4, down=True)
        self.down4 = UNetBlock(ngf * 4, ngf * 8, down=True)
        self.down5 = UNetBlock(ngf * 8, ngf * 8, down=True)
        self.down6 = UNetBlock(ngf * 8, ngf * 8, down=True)
        self.down7 = UNetBlock(ngf * 8, ngf * 8, down=True)
        
        # Decoder (upsampling) with skip connections - 7 layers: 2->4->8->16->32->64->128->256
        # Each up layer: input -> transposed_conv -> output, then concat with skip -> new_channels
        self.up1 = UNetBlock(ngf * 8, ngf * 8, down=False, use_dropout=True)      # d7(ngf*8) -> ngf*8, concat d6(ngf*8) -> ngf*16
        self.up2 = UNetBlock(ngf * 16, ngf * 8, down=False, use_dropout=True)     # u1(ngf*16) -> ngf*8, concat d5(ngf*8) -> ngf*16
        self.up3 = UNetBlock(ngf * 16, ngf * 8, down=False, use_dropout=True)     # u2(ngf*16) -> ngf*8, concat d4(ngf*8) -> ngf*16
        self.up4 = UNetBlock(ngf * 16, ngf * 4, down=False)                       # u3(ngf*16) -> ngf*4, concat d3(ngf*4) -> ngf*8
        self.up5 = UNetBlock(ngf * 8, ngf * 2, down=False)                        # u4(ngf*8) -> ngf*2, concat d2(ngf*2) -> ngf*4
        self.up6 = UNetBlock(ngf * 4, ngf, down=False)                            # u5(ngf*4) -> ngf, concat d1(ngf) -> ngf*2
        self.up7 = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, output_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh()
        )
    
    def forward(self, x):
        # Encoder: 256->128->64->32->16->8->4->2
        d1 = nn.LeakyReLU(0.2)(self.down1(x))      # 128x128, ngf
        d2 = self.down2(d1)                        # 64x64, ngf*2
        d3 = self.down3(d2)                        # 32x32, ngf*4
        d4 = self.down4(d3)                        # 16x16, ngf*8
        d5 = self.down5(d4)                        # 8x8, ngf*8
        d6 = self.down6(d5)                        # 4x4, ngf*8
        d7 = self.down7(d6)                        # 2x2, ngf*8
        
        # Decoder with skip connections: 2->4->8->16->32->64->128->256
        u1 = self.up1(d7, d6)                      # 4x4, ngf*16->ngf*8
        u2 = self.up2(u1, d5)                      # 8x8, ngf*16->ngf*8
        u3 = self.up3(u2, d4)                      # 16x16, ngf*16->ngf*8
        u4 = self.up4(u3, d3)                      # 32x32, ngf*16->ngf*4
        u5 = self.up5(u4, d2)                      # 64x64, ngf*8->ngf*2
        u6 = self.up6(u5, d1)                      # 128x128, ngf*4->ngf*2
        u7 = self.up7(u6)                          # 256x256, ngf*2->3
        
        return u7


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator for Pix2Pix
    Classifies overlapping image patches as real or fake
    """
    def __init__(self, input_channels=3, output_channels=3, ndf=64):
        super(Discriminator, self).__init__()
        
        # Concatenate input and output images
        in_channels = input_channels + output_channels
        
        self.model = nn.Sequential(
            # First layer
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Second layer
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Third layer
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Fourth layer
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Output layer
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, input_img, output_img):
        # Concatenate input and output images
        x = torch.cat([input_img, output_img], dim=1)
        return self.model(x)


def init_weights(net, init_type='normal', init_gain=0.02):
    """Initialize network weights"""
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError(f'initialization method {init_type} is not implemented')
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            nn.init.normal_(m.weight.data, 1.0, init_gain)
            nn.init.constant_(m.bias.data, 0.0)
    
    net.apply(init_func)
    return net
