"""Course VGG16 with a real eight-channel bottleneck at features[27]."""
import copy
import torch
from torch import nn
from quant_layer import QuantConv2d


def signed_input_quant(x, alpha):
    # Normalized RGB can be negative. Use 15 signed levels, all encodable in
    # four bits; the course activation quantizer only bounds its upper end.
    bounded=(x/alpha).clamp(-1,1)
    quantized=bounded+(torch.round(bounded*7)/7-bounded).detach()
    return quantized*alpha


class VGG16(nn.Module):
    def __init__(self, narrow=False):
        super().__init__()
        cfg = [64,64,'M',128,128,'M',256,256,256,'M',512,512,512,'M',512,512,512,'M']
        layers, ci = [], 3
        for co in cfg:
            if co == 'M':
                layers.append(nn.MaxPool2d(2))
            else:
                index = len(layers)
                co = 8 if narrow and index in (24,27) else co
                layers.extend([QuantConv2d(ci,co,3,padding=1),
                    nn.Identity() if narrow and index == 27 else nn.BatchNorm2d(co),
                    nn.ReLU(inplace=False)])
                ci=co
        layers.append(nn.AvgPool2d(1))
        self.features=nn.Sequential(*layers)
        self.classifier=nn.Linear(512,10)
        if narrow:self.features[0].act_alq=signed_input_quant

    def forward(self,x):
        return self.classifier(self.features(x).flatten(1))

    def suffix(self,x):
        return self.classifier(self.features[24:](x).flatten(1))


def load_baseline(path):
    model=VGG16()
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['state_dict'])
    return model


def squeeze(teacher):
    """Keep high-gain channels and preserve all compatible pretrained tensors."""
    student=VGG16(narrow=True)
    source=teacher.state_dict()
    target=student.state_dict()
    selections={}
    for index in (24,27):
        bn=teacher.features[index+1]
        score=bn.weight.detach().abs()/torch.sqrt(bn.running_var+bn.eps)
        selections[index]=score.topk(8).indices.sort().values
    for key,value in target.items():
        if key not in source: continue
        src=source[key]
        if key.startswith(('features.24.weight','features.27.weight','features.30.weight')) and src.ndim==4:
            index=int(key.split('.')[1])
            if index in selections: src=src[selections[index]]
            if index==27: src=src[:,selections[24]]
            if index==30: src=src[:,selections[27]]
        elif key.startswith('features.25.') and src.ndim==1:
            src=src[selections[24]]
        if src.shape==value.shape: target[key]=src.clone()
    student.load_state_dict(target)
    # The removed BN's channel gains would otherwise disappear completely.
    # QAT relearns the target weight/activation scales and downstream BN.
    for p in student.features[:24].parameters(): p.requires_grad_(False)
    return student
