"""What the GPU trainers share: one copy of a network per GPU, and a training loop with 16-bit numbers, pacing and checkpoints."""
import gc, os, time
from concurrent.futures import ThreadPoolExecutor, wait
import torch

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
PROBES = env("PROBES", 12)  # held-out scores during a training


def devices():
    return [d for d in env("DEVICES", ",".join(f"cuda:{g}" for g in range(torch.cuda.device_count()))).split(",") if d]


def compile_layers(nets, layers, batches, score):
    """Turns the layers into faster code, one GPU after the other, because only running compiled code is safe in several threads. A shape that was not seen here runs as before.
    layers(net): the layers of a network. score(net, g, batch): a forward pass on GPU g that ends in one number.
    Not for a network that computes some layers twice to save memory: PyTorch 2.11 then looks for compiled code inside checkpoint() too, and now and then stops with a CheckpointError."""
    torch._dynamo.config.recompile_limit = 64
    for g, net in enumerate(nets):
        for layer in layers(net): layer.compile(dynamic=True)
        for train in (True, False):
            net.train(train)
            for b in batches:
                with torch.set_grad_enabled(train):
                    z = score(net, g, b)
                    if train: (z * 0).backward()
        net.train(); net.zero_grad(set_to_none=True)
    torch.compiler.set_stance("eager_on_recompile")


class Trainer:
    """The first copy is trained with the gradients of all copies; the others follow it.
    relief(): called when the memory is too small. It makes the networks need less, or returns False if it cannot."""

    def __init__(self, run, say, nets, relief=lambda: False):
        self.relief = relief
        self.run, self.say, self.nets, self.threads = run, say, nets, ThreadPoolExecutor(len(nets)); self.learn = [[p for p in n.parameters() if p.requires_grad] for n in nets]
        self.names = [k for k, p in nets[0].named_parameters() if p.requires_grad]; self.devs = [l[0].device for l in self.learn]

    def everywhere(self, f, train=False):
        """f(net, g) on all GPUs at once, g is the number of the GPU."""
        for n in self.nets: n.train(train)
        jobs = [self.threads.submit(f, n, g) for g, n in enumerate(self.nets)]; wait(jobs); return [j.result() for j in jobs]

    def tidy(self):
        """Gives back the memory of unfinished steps and of earlier optimizers."""
        for n in self.nets: n.zero_grad(set_to_none=True)
        gc.collect(); torch.cuda.empty_cache()

    def get(self):
        return {k: p.detach().cpu().clone() for k, p in zip(self.names, self.learn[0])}

    @torch.no_grad()
    def put(self, state):
        for k, p in zip(self.names, self.learn[0]): p.copy_(state[k])
        self.spread()

    @torch.no_grad()
    def spread(self):
        for other in self.learn[1:]:
            for a, b in zip(other, self.learn[0]): a.copy_(b, non_blocking=True)

    @torch.no_grad()
    def gather(self, scale):
        for other in self.learn[1:]:
            for a, b in zip(self.learn[0], other):
                if b.grad is not None: a.grad = b.grad.to(a.device) if a.grad is None else a.grad.add_(b.grad.to(a.device)); b.grad = None
        for p in self.learn[0]:
            if p.grad is not None: p.grad.div_(scale)
        return torch.nn.utils.clip_grad_norm_(self.learn[0], 1.0)

    def fit(self, total, losses, lr, resume=False, pace=None, probe=None, each=None):
        """losses(net, step, g): the losses of GPU g's batches in a step, one after the other, each divided by the size of the whole step.
        resume: save on the way and go on from there after a break. pace: decides when to stop, from the scores that probe() gives. each: some steps, and what to do after each of them."""
        self.tidy(); run, say = self.run, self.say; opt = torch.optim.AdamW(self.learn[0], lr=lr, weight_decay=0.01); warm, step, scale, good, skipped, used, avg = max(1, total // 10), 0, 2.0 ** 13, 0, 0, 0.0, None
        shape = pace.lr if pace else lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
        if resume and (ck := run.load()):
            self.put(ck["net"]); opt.load_state_dict(ck["opt"]); step, scale, used = ck["step"], ck["scale"], ck["used"]; pace.load(ck["pace"]); say("resumed at step", step)

        def work(net, g):
            """The loss, or None if the memory was too small. That must be noticed here: checkpoint() leaves marks in its thread, which only this thread can remove. Otherwise they keep the whole step in memory."""
            out = 0.0
            try:
                for l in losses(net, step, g): (l * scale).backward(); out += l.item()
                return out
            except torch.cuda.OutOfMemoryError: return None
        t, first = time.time(), step
        while step < total and not (pace and pace.done(step)):
            parts = self.everywhere(work, True)
            if None in parts:  # the same step again, with less memory
                if not self.relief(): raise RuntimeError("the memory of the GPU is too small")
                self.tidy(); continue
            loss = sum(parts)
            if torch.isfinite(self.gather(scale)):
                for group in opt.param_groups: group["lr"] = lr * shape(step)
                opt.step(); self.spread(); good += 1; avg = loss if avg is None else 0.98 * avg + 0.02 * loss
                if good % 500 == 0: scale = min(scale * 2, 2.0 ** 16)
            else:
                scale, skipped, good = scale / 2, skipped + 1, 0
                if scale < 1: raise RuntimeError("gradients are not finite")
            opt.zero_grad(set_to_none=True); step += 1; h = (time.time() - t) / 3600
            if pace and step % 20 == 0: pace.clock(step, used + h, h / (step - first))
            if resume and step % 100 == 0:
                s = h * 3600 / (step - first); say(f"step {step}/{total} loss {avg:.3f}, {s:.2f} s/step, at most {(min(total, pace.end) - step) * s / 60:.0f} min left, skipped {skipped}")
            if probe and step % max(1, total // PROBES) == 0 and step < pace.tail:
                v = probe(); pace.probe(step, v); say(f"held-out score at step {step}: {v:.4f}", f"-> winding down, {pace.why}" if pace.tail == step else "")
            if each and step in each[0]: each[1]()
            if resume and (run.should_save() or run.out_of_time()):
                st = {"net": self.get(), "opt": opt.state_dict(), "step": step, "scale": scale, "used": used + (time.time() - t) / 3600, "pace": pace.state()}
                run.pause(st) if run.out_of_time() else run.save(st)
