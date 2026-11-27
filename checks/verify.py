import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml
from model import build_model
from src.zoo.rtdetr.srs_modules import DFC, DMSF, DynamicUpsample
from src.zoo.rtdetr.srs_criterion import gwiou_loss


def run():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    results = {'torch':torch.__version__, 'device':'cpu', 'checks':[]}
    def passed(name, **info):
        results['checks'].append({'name':name,'status':'passed', **info})
        print('PASS', name, flush=True)


    up = DynamicUpsample(8, 2)
    torch.nn.init.zeros_(up.offset.weight)
    x = torch.randn(2,8,5,7)
    torch.testing.assert_close(up(x), torch.nn.functional.interpolate(x,scale_factor=2,
                                mode='bilinear', align_corners=False), atol=2e-6, rtol=1e-5)
    passed('dynamic_sampling_coordinate_order')

    for shape in [(2,32,5,7), (2,32,1,1)]:
        x = torch.randn(shape, requires_grad=True)
        module = DFC(32, heads=4, groups=2, dim_feedforward=64)
        y = module(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
        y.square().mean().backward()
        for p in module.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
    passed('dfc_odd_and_single_cell_forward_backward')

    for fusion in ['sequence', 'sum']:
        m = DMSF(32, fusion=fusion)
        feats = [torch.randn(2,32,h,w,requires_grad=True) for h,w in [(19,21),(10,11),(5,6)]]
        y = m(feats)
        assert y.shape == feats[0].shape
        y.square().mean().backward()
        for f in feats:
            assert f.grad is not None and f.grad.abs().sum() > 0
        for name,p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    passed('dmsf_three_scale_gradients_and_rounding')

    p = torch.tensor([[.5,.5,.04,.04]], requires_grad=True)
    zero = gwiou_loss(p, p.detach(), (512,512))
    torch.testing.assert_close(zero, torch.zeros_like(zero),atol=1e-6,rtol=0)
    zero.sum().backward()
    assert torch.isfinite(p.grad).all()
    far = torch.tensor([[.7,.7,.04,.04]])
    near = torch.tensor([[.501,.501,.04,.04]])
    assert gwiou_loss(p,far,(512,512)).item() > gwiou_loss(p,near,(512,512)).item() > 0
    passed('gwiou_identity_distance_and_finite_gradient')

    base = yaml.safe_load(Path('configs/srs_levir.yaml').read_text())
    model, criterion, post = build_model(base)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        for h,w in [(512,512), (608,608), (640,640), (160,192)]:
            out = model(torch.randn(1,3,h,w))
            assert out['pred_boxes'].shape == (1,300,4)
            assert out['pred_logits'].shape == (1,300,1)
            assert all(torch.isfinite(v).all() for v in out.values() if isinstance(v,torch.Tensor))
            detections = post(out, torch.tensor([[w,h]]))
            assert len(detections)==1 and detections[0]['boxes'].shape == (300,4)
            passed(f'full_model_eval_{h}x{w}', parameters=params)
    rsod = yaml.safe_load(Path('configs/srs_rsod.yaml').read_text())
    four,_,_ = build_model(rsod)
    with torch.no_grad():
        out=four.eval()(torch.randn(1,3,128,128))
        assert out['pred_logits'].shape == (1,300,4)
    passed('rsod_four_class_output')


    base.update(image_size=[128,128], num_queries=20, num_denoising=10)
    model,criterion,_ = build_model(base)
    model.train()
    targets = [dict(labels=torch.tensor([0]), boxes=torch.tensor([[.5,.5,.1,.12]])),
               dict(labels=torch.empty(0,dtype=torch.long), boxes=torch.empty(0,4))]
    out = model(torch.randn(2,3,128,128), targets)
    losses = criterion(out,targets)
    for key in ['loss_gwiou','loss_gwiou_aux_0','loss_gwiou_dn_0']:
        assert key in losses, key
    assert all(torch.isfinite(v) for v in losses.values())
    sum(losses.values()).backward()
    gradient_names=[]
    for name,p in model.named_parameters():
        if 'encoder.dfc.attention.offset_net' in name or 'encoder.dmsf.up' in name:
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
            gradient_names.append(name)
    assert model.encoder.dfc.attention.offset_net[0].weight.grad.abs().sum()>0
    assert model.encoder.dmsf.up4.offset.weight.grad.abs().sum()>0
    passed('full_graph_loss_aux_dn_and_backward', loss_keys=list(losses),
           verified_sampling_gradients=gradient_names)
    empty=[dict(labels=torch.empty(0,dtype=torch.long), boxes=torch.empty(0,4)) for _ in range(2)]
    empty_losses=criterion(model(torch.randn(2,3,128,128),empty),empty)
    assert all(torch.isfinite(v) for v in empty_losses.values())
    assert empty_losses['loss_gwiou'].item()==0
    passed('all_empty_targets')


    for encoder,loss in [({'dfc_multiply_input':False,'dmsf_gaussian':False,'dmsf_fusion':'sum'}, {}),
                         ({'use_dfc':False,'use_dmsf':False}, {'use_gwiou':False})]:
        cfg=dict(base,encoder=encoder,loss=loss)
        m,c,_=build_model(cfg)
        with torch.no_grad():
            o=m.eval()(torch.randn(2,3,128,128))
            ls=c(o,targets)
        assert all(torch.isfinite(v) for v in ls.values())
    passed('configuration_variants')
    results['status']='passed'
    Path('docs/verification.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks':len(results['checks']),'parameters':params}))


if __name__=='__main__':
    run()
