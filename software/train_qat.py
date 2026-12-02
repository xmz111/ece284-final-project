"""Fine-tune a narrow VGG suffix on cached, frozen-prefix features.

Epoch selection uses 5,000 images withheld from these fine-tuning updates.
The HW6 initialization already saw those images. Test data does not select
the epoch. Cache the student prefix features and the HW6 teacher logits.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader,TensorDataset,Subset
from torchvision.datasets import CIFAR10
from torchvision import transforms
from model import VGG16,load_baseline,squeeze


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline',required=True)
    ap.add_argument('--data',required=True)
    ap.add_argument('--out',default='results/qat')
    ap.add_argument('--epochs',type=int,default=60)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--cache',default='build/features_signed4.pt')
    ap.add_argument('--teacher-cache',default=None)
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(284); np.random.seed(284); random.seed(284)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    teacher=load_baseline(args.baseline).eval()
    student=squeeze(teacher)
    prefix=student.features[:24].eval()
    print('PyTorch',torch.__version__,'threads',args.threads,flush=True)
    print('Target',student.features[27], 'following',student.features[28],flush=True)
    cache=Path(args.cache)
    if cache.exists():
        datasets=torch.load(cache,map_location='cpu',weights_only=False)
    else:
        transform=transforms.Compose([transforms.ToTensor(),transforms.Normalize(
            (0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))])
        train=CIFAR10(args.data,train=True,transform=transform,download=False)
        test=CIFAR10(args.data,train=False,transform=transform,download=False)
        indices=torch.randperm(50000,generator=torch.Generator().manual_seed(284))
        splits={'train':Subset(train,indices[5000:]),'val':Subset(train,indices[:5000]),'test':test}
        datasets={}
        teacher_cache=torch.load(args.teacher_cache,map_location='cpu',weights_only=False) if args.teacher_cache else None
        with torch.no_grad():
            for name,dataset in splits.items():
                features,labels,logits=[],[],[]
                started=time.time()
                for batch,(x,y) in enumerate(DataLoader(dataset,batch_size=128,num_workers=2)):
                    z=prefix(x)
                    if teacher_cache is not None:
                        offset=batch*128
                        assert torch.equal(y,teacher_cache[name][1][offset:offset+len(y)])
                        pred=teacher_cache[name][2][offset:offset+len(y)].float()
                    else:pred=teacher(x)
                    features.append(z.half());labels.append(y);logits.append(pred.half())
                    if batch%50==0:print('cache',name,batch,'seconds',round(time.time()-started),flush=True)
                datasets[name]=[torch.cat(v) for v in (features,labels,logits)]
                print('cached',name,datasets[name][0].shape,flush=True)
        cache.parent.mkdir(parents=True,exist_ok=True);torch.save(datasets,cache)
    def loader(name,shuffle=False):
        return DataLoader(TensorDataset(*datasets[name]),batch_size=256,shuffle=shuffle,num_workers=0)
    @torch.no_grad()
    def evaluate(net,name):
        net.eval();correct=0
        for x,y,_ in loader(name):correct+=(net.suffix(x.float()).argmax(1)==y).sum().item()
        return correct/len(datasets[name][1])*100
    baseline_correct=(datasets['test'][2].argmax(1)==datasets['test'][1]).sum().item()
    print('baseline_test',baseline_correct/100,flush=True)
    # Keep frozen prefix BN in eval mode. Only the suffix is optimized.
    optimizer=torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],lr=0.001,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=1e-5)
    history=[];best=-1;best_epoch=0
    for epoch in range(1,args.epochs+1):
        start=time.time();student.train();student.features[:24].eval()
        total_loss=correct=seen=0
        for x,y,t in loader('train',True):
            x=x.float();t=t.float()
            optimizer.zero_grad(set_to_none=True)
            pred=student.suffix(x)
            loss=F.cross_entropy(pred,y)+0.7*9*F.kl_div(
                F.log_softmax(pred/3,dim=1),F.softmax(t/3,dim=1),reduction='batchmean')
            loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),5)
            optimizer.step()
            with torch.no_grad():
                for name,p in student.named_parameters():
                    if name.endswith(('act_alpha','wgt_alpha')):p.clamp_(min=0.05)
            seen+=len(y);correct+=(pred.argmax(1)==y).sum().item();total_loss+=loss.item()*len(y)
        val=evaluate(student,'val')
        row={'epoch':epoch,'loss':total_loss/seen,'train_accuracy':100*correct/seen,
             'val_accuracy':val,'seconds':time.time()-start,'lr':optimizer.param_groups[0]['lr']}
        history.append(row);print(json.dumps(row),flush=True)
        if val>best:
            best=val;best_epoch=epoch
            torch.save({'state_dict':student.state_dict(),'epoch':epoch,'val_accuracy':val,
                        'architecture':'features24/27 output8; features28 Identity','seed':284},out/'best.pth')
        (out/'history.json').write_text(json.dumps(history,indent=2))
        schedule.step()
        if epoch>=12 and best>=91.5 and epoch-best_epoch>=5:break
    checkpoint=torch.load(out/'best.pth',map_location='cpu',weights_only=False)
    student.load_state_dict(checkpoint['state_dict'])
    accuracy=evaluate(student,'test')
    result={'test_accuracy':accuracy,'test_count':10000,'test_correct':round(accuracy*100),
            'val_accuracy':best,'selected_epoch':best_epoch,'baseline_test_accuracy':baseline_correct/100,
            'target_layer':'features[27]','in_channels':8,'out_channels':8,'target_bn_removed':True,
            'activation_bits':4,'weight_bits':4,'frozen_prefix':'features[:24]',
            'selection':'maximum validation accuracy; test evaluated after selection'}
    result['first_input_quantization']='signed 4-bit, -7..7; later activations unsigned 4-bit, 0..15'
    checkpoint.update(result);torch.save(checkpoint,out/'best.pth')
    (out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
