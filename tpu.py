"""What the TPU trainers share: the chips, batches that fit them, and a training loop that survives breaks.

A TPU wants fixed shapes, so sequences are padded to a few lengths and every batch of one length has the same size.
All chips work on every step: each copy of the model reads its own part of the batch. A model too big for one chip is
cut over SPLIT chips.
"""
import os, time
import numpy as np
import jax, jax.numpy as jnp
import optax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as S

env = lambda k, d: type(d)(os.environ.get("NTL_" + k, d))
SPLIT, PROBES = env("SPLIT", 1), env("PROBES", 12)  # chips that share one copy of the model; held-out scores during a training
MESH = Mesh(np.array(jax.devices()).reshape(-1, SPLIT), ("data", "model")); COPIES = MESH.shape["data"]
SAME, PARTS = NamedSharding(MESH, S()), NamedSharding(MESH, S("data"))  # the same on all chips; cut into one part per copy


def room(tokens):
    """How many sequences of a given length fit in one batch: the same number for every copy of the model."""
    return lambda T: COPIES * max(1, tokens // T)


def keep(path, net):
    flat, _ = jax.tree_util.tree_flatten_with_path(jax.device_get(net)); np.savez(path, **{jax.tree_util.keystr(k): v for k, v in flat})


def stored(path, like):
    z = np.load(path); flat, tree = jax.tree_util.tree_flatten_with_path(like)
    return jax.device_put(jax.tree.unflatten(tree, [z[jax.tree_util.keystr(k)] for k, _ in flat]), SAME)


class Trainer:
    """Trains the small parts of a model (net) while the big one (params) stays frozen."""

    def __init__(self, run, say, params, loss):
        """loss(params, net, batch, key) gives one number. A batch is what make() of fit() returns, cut over the copies of the model."""
        self.run, self.say, self.params = run, say, params
        self.tx = tx = optax.chain(optax.clip_by_global_norm(1.0), optax.scale_by_adam(), optax.add_decayed_weights(0.01))

        def train(params, net, opt, b, lr, key):
            l, g = jax.value_and_grad(lambda net: loss(params, net, b, key))(net); up, opt = tx.update(g, opt, net)
            return jax.tree.map(lambda p, u: p - lr * u, net, up), opt, l
        self.train = jax.jit(train, donate_argnums=(1, 2), out_shardings=SAME)

    def fit(self, net, total, make, lr, resume=False, pace=None, probe=None, each=None, seed=0):
        """make(step): the arrays of a step. resume: save on the way and go on from there after a break. pace: decides when to stop, from the scores
        that probe(net) gives. each: some steps, and what to do after each of them."""
        run, say, opt = self.run, self.say, jax.device_put(self.tx.init(net), SAME); warm, step, used, avg, key = max(1, total // 10), 0, 0.0, None, jax.random.key(seed)
        shape = pace.lr if pace else lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm)))
        if resume and (ck := run.load()):
            net, opt = jax.device_put(ck["net"], SAME), jax.device_put(jax.tree.unflatten(jax.tree.structure(opt), ck["opt"]), SAME)
            step, used = ck["step"], ck["used"]; pace.load(ck["pace"]); say("resumed at step", step)
        t, first = time.time(), step
        while step < total and not (pace and pace.done(step)):
            net, opt, l = self.train(self.params, net, opt, jax.device_put(make(step), PARTS), np.float32(lr * shape(step)), jax.random.fold_in(key, step)); step += 1
            if step % 20 == 0:  # reading the loss also keeps the queue of pending steps short
                v = float(l); avg = v if avg is None else 0.9 * avg + 0.1 * v
                if not np.isfinite(v): raise RuntimeError("loss is not a number")
                h = (time.time() - t) / 3600
                if pace: pace.clock(step, used + h, h / (step - first))
                if resume and step % 200 == 0:
                    s = h * 3600 / (step - first); say(f"step {step}/{total} loss {avg:.3f}, {s:.2f} s/step, at most {(min(total, pace.end) - step) * s / 60:.0f} min left")
            if probe and step % max(1, total // PROBES) == 0 and step < pace.tail:
                v = probe(net); pace.probe(step, v); say(f"held-out score at step {step}: {v:.4f}", f"-> winding down, {pace.why}" if pace.tail == step else "")
            if each and step in each[0]: each[1](net)
            if resume and (run.should_save() or run.out_of_time()):
                st = {"net": jax.device_get(net), "opt": jax.device_get(jax.tree.leaves(opt)), "step": step, "used": used + (time.time() - t) / 3600, "pace": pace.state()}
                run.pause(st) if run.out_of_time() else run.save(st)
        return net
