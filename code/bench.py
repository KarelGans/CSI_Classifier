import torch, timm, time, sys
dev="cuda"; torch.backends.cudnn.benchmark=True
def bench(cl, dtype, comp, B=96, W=128):
    m=timm.create_model("convnext_nano.in12k_ft_in1k",pretrained=False,num_classes=5,in_chans=1).to(dev)
    if cl: m=m.to(memory_format=torch.channels_last)
    f=torch.compile(m) if comp else m
    opt=torch.optim.AdamW(m.parameters(),1e-4)
    x=torch.randn(B,1,480,W,device=dev)
    if cl: x=x.contiguous(memory_format=torch.channels_last)
    for i in range(25):
        if i==5: torch.cuda.synchronize(); t=time.time()
        with torch.autocast("cuda",dtype=dtype,enabled=dtype!=torch.float32):
            l=f(x).float().mean()
        opt.zero_grad(); l.backward(); opt.step()
    torch.cuda.synchronize(); return (time.time()-t)/20
for cl in (True,False):
    for dt in (torch.bfloat16,torch.float32):
        print(f"channels_last={cl} dtype={dt} : {bench(cl,dt,False):.3f}s/step", flush=True)
print("compile channels_last bf16:", f"{bench(True,torch.bfloat16,True):.3f}s/step", flush=True)
print("compile contiguous bf16:", f"{bench(False,torch.bfloat16,True):.3f}s/step", flush=True)
