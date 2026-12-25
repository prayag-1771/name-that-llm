"""Where does the time go when a reader trains on a T4, and what makes a step faster? The weights are random, only the clock matters here.

Each GPU runs its own part: "model" times whole training steps with one change after another, "parts" shows a profile and times single operations.
"""
import os, subprocess, sys, time


def setup(keep):
    import numpy as np, torch
    from transformers import AutoModel, AutoTokenizer
    import groups as G, reader as R, resumable, validate as V
    gpu = torch.cuda.is_available(); dev = "cuda:0" if gpu else "cpu"; name = os.environ["NTL_MODEL"]
    R.KEEP, R.AutoModel.from_pretrained = keep, staticmethod(lambda folder, config, dtype, attn_implementation: AutoModel.from_config(config, dtype=dtype, attn_implementation=attn_implementation))
    torch.manual_seed(0)
    with torch.device(dev): net = R.Reader(name).to(dev).train()
    tok = AutoTokenizer.from_pretrained(name); lay = G.Layout(tok); _, text, y, prompts = V.load(os.path.join(resumable.data("name-that-llm"), "train.csv")); X = G.tokenise(tok, text)

    def batches(tokens, n=4):
        """n real batches, from short to long sequences."""
        s = [b for st in G.steps([G.split_all(np.arange(len(y)), y, prompts, 0)], lay.length(X), tokens, 1, np.random.default_rng(0)) for b in st]; s.sort(key=lambda b: max(map(lay.length(X), b)))
        out = []
        for i in np.linspace(0.05, 0.95, n) * (len(s) - 1):
            *t, rows = lay.arrays(X, s[int(i)]); out.append(([torch.from_numpy(a).to(dev) for a in t], torch.as_tensor(y[rows], device=dev)))
        return out
    return torch, R, net, batches, gpu


def step(torch, R, net, b):
    a, y = b; loss = R.losses(net(*a).float(), y, torch.zeros(1, 18, device=y.device)).sum(); (loss * 64.0).backward(); return loss


def clock(torch, R, net, bs, gpu, say, what):
    """Seconds and passages per second for one round over the batches, after a warm-up."""
    sync = torch.cuda.synchronize if gpu else (lambda: None); step(torch, R, net, bs[-1]); net.zero_grad(set_to_none=True); sync()
    if gpu: torch.cuda.reset_peak_memory_stats()
    t, tokens, each = time.time(), sum(b[0][0].numel() for b in bs), []
    for b in bs: s = time.time(); step(torch, R, net, b); sync(); each.append(round(time.time() - s, 3))
    t = time.time() - t; net.zero_grad(set_to_none=True)
    say(f"{what:46s} {t:6.2f} s  {tokens / t:6.0f} tokens/s  {each}  peak {torch.cuda.max_memory_allocated() / 1e9 if gpu else 0:.1f} GB"); return t


def lean(torch, R, net):
    """The same calculations with fewer trips through memory. Each entry changes one thing and returns how to undo it."""
    from torch.nn import functional as F
    import importlib
    mod = importlib.import_module(type(net.lm).__module__); Norm, Mlp = type(net.lm.layers[0].input_layernorm), type(net.lm.layers[0].mlp)

    def put(owner, name, new):
        old = getattr(owner, name); setattr(owner, name, new); return lambda: setattr(owner, name, old)

    def lora(self, x):
        flat = x.flatten(0, -2); y = F.linear(flat, self.base.weight, self.base.bias); low = flat @ self.a.to(x.dtype).T
        return y.addmm_(low, self.b.to(x.dtype).T, alpha=2.0).view(*x.shape[:-1], -1)

    def rope(q, k, cos, sin, unsqueeze_dim=1, **kw):
        half = q.shape[-1] // 2; c, s = cos.unsqueeze(unsqueeze_dim)[..., :half], sin.unsqueeze(unsqueeze_dim)[..., :half]

        def turn(x): a, b = x.split(half, -1); return torch.cat([torch.addcmul(a * c, b, s, value=-1), torch.addcmul(b * c, a, s)], -1)
        return turn(q), turn(k)
    return {"fused norm": lambda: put(Norm, "forward", lambda self, x: F.rms_norm(x, (x.shape[-1],), self.weight, self.variance_epsilon)),
            "LoRA added in place": lambda: put(R.Lora, "forward", lora), "rotation in fewer steps": lambda: put(mod, "apply_rotary_pos_emb", rope)}


def model(say):
    torch, R, net, batches, gpu = setup(8); bs = batches(4096); say("8 layers; sequence lengths", [tuple(b[0][0].shape) for b in bs]); say("fused norm kernel in this PyTorch:", hasattr(torch, "_fused_rms_norm"))

    def results():
        net.eval(); s = net(*bs[1][0]).float(); net.zero_grad(set_to_none=True); R.losses(s, bs[1][1], torch.zeros(1, 18, device=s.device)).sum().mul(64.0).backward(); net.train()
        g = torch.cat([p.grad.flatten().float() for p in net.parameters() if p.grad is not None]); net.zero_grad(set_to_none=True); return s.detach(), g
    with torch.no_grad():
        for m in net.modules():  # otherwise the changes of the layers are zero and nothing would be checked
            if isinstance(m, R.Lora): m.b.normal_(0, 1e-3)
        net.alone.weight.normal_(0, 1e-3); net.versus.weight.normal_(0, 1e-3)
    s0, g0 = results()
    for ck in (99, 0): R.CKPT = ck; clock(torch, R, net, bs, gpu, say, f"as it is, {'all' if ck else 'no'} layers recomputed")
    undo = []
    for name, change in lean(torch, R, net).items():
        try:
            undo.append(change()); clock(torch, R, net, bs, gpu, say, "+ " + name); s, g = results()
            say(f"    scores differ by {float((s - s0).abs().max() / s0.abs().max()):.4f} at most, gradients agree {float(torch.nn.functional.cosine_similarity(g, g0, dim=0)):.5f}")
        except Exception as x: say(name, "failed:", repr(x)[:300]); undo.pop()() if len(undo) else None
    small = batches(2048, 8); clock(torch, R, net, small, gpu, say, "+ batches of half the size")
    if gpu:
        del net, s0, g0; torch.cuda.empty_cache(); torch, R, net, batches, gpu = setup(24)
        for ck, tokens, n in ((16, 4096, 4), (0, 2048, 8), (0, 1536, 10)):
            R.CKPT = ck
            try: clock(torch, R, net, batches(tokens, n), gpu, say, f"24 layers, {ck} recomputed, batches of {tokens}")
            except torch.OutOfMemoryError: say("24 layers", ck, tokens, "does not fit"); net.zero_grad(set_to_none=True); torch.cuda.empty_cache()


def parts(say):
    torch, R, net, batches, gpu = setup(6); bs = batches(4096); R.CKPT = 0; F = torch.nn.functional
    if gpu: say(subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
    base = clock(torch, R, net, bs, gpu, say, "6 layers, as it is")
    from torch.profiler import ProfilerActivity as A, profile
    with profile(activities=[A.CPU] + [A.CUDA] * gpu) as p: step(torch, R, net, bs[2])
    net.zero_grad(set_to_none=True); say(p.key_averages().table(sort_by="self_cuda_time_total" if gpu else "self_cpu_time_total", row_limit=28, max_name_column_width=50)[:9000])
    d, half = next(net.parameters()).device, torch.float16; N = 4096 if gpu else 64; x, W = torch.randn(N, 2560, device=d, dtype=half), torch.randn(9728, 2560, device=d, dtype=half) / 50

    def timed(what, f, flop=0, n=20 if gpu else 1):
        f(); torch.cuda.synchronize() if gpu else None; t = time.time()
        for _ in range(n): f()
        torch.cuda.synchronize() if gpu else None; t = (time.time() - t) / n; say(f"  {what:44s} {t * 1000:7.2f} ms" + (f"  {flop / t / 1e12:5.1f} TFLOPS" if flop else ""))
    y, z = x @ W.T, torch.randn(1, 32, N, 128, device=d, dtype=half); f32 = x.float(); q = z.view(8, 32, N // 8, 128); see = torch.ones(8, 1, 1, N // 8, dtype=torch.bool, device=d); see[:, :, :, -3:] = False
    timed("matrix product 2560 -> 9728", lambda: x @ W.T, 2 * N * 2560 * 9728); timed("matrix product 9728 -> 2560", lambda: y @ W, 2 * N * 2560 * 9728); timed("silu, then product", lambda: F.silu(y) * y); timed("sum of two tensors", lambda: y + y)
    timed("norm by hand", lambda: (f := x.float()) * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-6)); timed("fused norm", lambda: F.rms_norm(x, (2560,), x[0], 1e-6))
    timed("attention with a mask", lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=see)); timed("attention without a mask", lambda: F.scaled_dot_product_attention(q, q, q))
    if gpu:
        t = time.time(); n = 0
        while time.time() - t < 12: [x @ W.T for _ in range(20)]; torch.cuda.synchronize(); n += 20
        say(f"  matrix products for 12 s: {n * 2 * N * 2560 * 9728 / (time.time() - t) / 1e12:.1f} TFLOPS;", subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
    del x, y, z, f32, q
    try:  # fuses the small operations by itself; one compiled layer must serve all sequence lengths
        t = time.time()
        for l in net.lm.layers: l.compile(dynamic=True)
        for b in bs: step(torch, R, net, b)
        say(f"compiled in {time.time() - t:.0f} s"); fast = clock(torch, R, net, bs, gpu, say, "6 layers, compiled"); say(f"compiled layers need {fast / base:.2f} of the time")
        t = time.time(); more = batches(4096, 14); [step(torch, R, net, b) for b in more]; say(f"14 other batches: {time.time() - t:.1f} s, so {'no' if time.time() - t < 14 * fast / 4 * 1.6 else 'more'} compiling for new lengths")
    except Exception as x: say("compiling failed:", repr(x)[:600])


if __name__ == "__main__":
    if part := os.environ.get("PART"):
        t0 = time.time(); say = lambda *a: print(f"[{part} {time.time() - t0:4.0f}s]", *a, flush=True); {"model": model, "parts": parts}[part](say); sys.exit()
    import resumable
    run = resumable.Run(); os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    ps = [subprocess.Popen([sys.executable, "-u", __file__], env=dict(os.environ, PART=p, CUDA_VISIBLE_DEVICES=str(g)), stderr=subprocess.STDOUT) for g, p in enumerate(("model", "parts"))]
    codes = [p.wait() for p in ps]; print("exit codes", codes, flush=True); assert not any(codes); run.finish()
