"""Evaluate the selected full network and compare integer recovery with hooks."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from torchvision import transforms
from model import VGG16

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--data',required=True);ap.add_argument('--out',default='results/model')
    ap.add_argument('--threads',type=int,default=4)
    args=ap.parse_args();torch.set_num_threads(args.threads)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    model=VGG16(narrow=True).eval();model.load_state_dict(ckpt['state_dict'])
    transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(
        (0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))])
    dataset=CIFAR10(args.data,train=False,transform=transform,download=False)
    correct=0;started=time.time()
    with torch.no_grad():
        for x,y in DataLoader(dataset,batch_size=128,num_workers=2):
            correct+=(model(x).argmax(1)==y).sum().item()
    print('Full model test',correct,'/',len(dataset),flush=True)
    examples=torch.stack([dataset[i][0] for i in range(16)])
    records={}
    hooks=[]
    quantized_indices=[i for i,layer in enumerate(model.features) if hasattr(layer,'act_alq')]
    for index in quantized_indices:
        def capture(mod,inputs,index=index):records[index]=inputs[0].detach().clone()
        hooks.append(model.features[index].register_forward_pre_hook(capture))
    with torch.no_grad():model(examples)
    for hook in hooks:hook.remove()
    errors=[];npz={};precision_audit=[]
    with torch.no_grad():
        for index in quantized_indices:
            layer=model.features[index]
            divisor=7 if index==0 else 15
            aq=layer.act_alq(records[index],layer.act_alpha)
            ai=torch.round(aq/(layer.act_alpha/divisor)).to(torch.int64)
            wq=layer.weight_quant(layer.weight)
            wi=torch.round(wq/(layer.weight_quant.wgt_alpha/7)).to(torch.int64)
            lower=-7 if index==0 else 0;upper=7 if index==0 else 15
            assert ai.min()>=lower and ai.max()<=upper
            assert wi.min()>=-7 and wi.max()<=7
            precision_audit.append({'layer':index,'activation_min':ai.min().item(),
                'activation_max':ai.max().item(),'weight_min':wi.min().item(),'weight_max':wi.max().item()})
    for index in (24,27,30):
        layer=model.features[index]
        with torch.no_grad():
            xq=layer.act_alq(records[index],layer.act_alpha)
            wq=layer.weight_quant(layer.weight)
        xs=layer.act_alpha.detach()/15;ws=layer.weight_quant.wgt_alpha.detach()/7
        xi=torch.round(xq/xs).to(torch.int64);wi=torch.round(wq/ws).to(torch.int64)
        assert xi.min()>=0 and xi.max()<=15 and wi.min()>=-7 and wi.max()<=7
        npz[f'x_{index}']=xi.numpy();npz[f'w_{index}']=wi.numpy()
        if index==27:
            # Exact integer convolution: float64 multiplication/sums are exact
            # for these small integer operands, then round back to int64.
            integer=F.conv2d(xi.double(),wi.double(),padding=1).round().to(torch.int64)
            recovered=integer.to(torch.float32)*xs*ws
            recovered=recovered.relu()
            reference=records[30]
            for i in range(len(examples)):
                diff=(recovered[i]-reference[i]).abs()
                errors.append({'sample':i,'maximum_absolute_error':diff.max().item(),
                               'mean_absolute_error':diff.mean().item()})
            np.savez(out/'layer27.npz',x_int=xi[0].numpy(),w_int=wi.numpy())
            torch.save({'input_scale':xs.item(),'weight_scale':ws.item(),
                        'next_layer_prehook':reference,'psum_recovered':recovered},out/'recovery_tensors.pt')
    np.savez_compressed(out/'mapped_layers.npz',**npz)
    metrics={'test_correct':correct,'test_count':len(dataset),'test_accuracy':100*correct/len(dataset),
        'selected_epoch':ckpt['epoch'],'validation_accuracy':ckpt.get('val_accuracy'),
        'evaluation_seconds':time.time()-started,'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
        'target_layer':'features[27]','in_channels':8,'out_channels':8,'kernel':[3,3],
        'feature_map':[4,4],'activation_bits':4,'weight_bits':4,'removed_bn':'features[28]',
        'first_input_quantization':'signed 4-bit (-7..7); normalized RGB is clipped on both ends',
        'precision_audit':precision_audit,'classifier_and_batchnorm_precision':'float32 (course model)',
        'prehook_reference':'features[30] input (after ReLU, before next activation quantizer)',
        'recovery_max_abs_error':max(x['maximum_absolute_error'] for x in errors),
        'recovery_samples':errors,'recovery_threshold':1e-3,
        'training_note':'The HW6 initialization saw the full CIFAR-10 training set. The 5,000-image holdout is withheld only from the project fine-tuning updates.'}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics),flush=True)
    if metrics['recovery_max_abs_error']>=1e-3:raise RuntimeError('Recovery mismatch')
if __name__=='__main__':main()
