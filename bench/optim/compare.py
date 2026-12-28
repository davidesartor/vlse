"""Time whichever vlse is on PYTHONPATH over a fixed grid of problems, or tabulate saved runs."""

import argparse
import json
import os
import pathlib
import time

import numpy as np

# problem: (vlse function, d, box or None for its own domain, bounded)
PROBLEMS = {
    "ackley": ("Ackley", 64, None, True),  # interior minimum, the published benchmark
    "wide": ("Ackley", 1024, None, True),
    "rosen": ("Rosenbrock", 32, None, True),  # long curved solve that brushes the box
    "active": ("Rosenbrock", 32, (-2.0, 0.5), True),  # minimiser on the bounds
    "free": ("Rosenbrock", 32, None, False),
    "gp": (None, 6, (-5.0, 5.0), True),  # an objective that costs more than the solver
}
TOLS = {"f32": 1e-3, "f64": 1e-9}
GPU_BATCHES = {"ackley": (1, 4096, 65536), "gp": (256,)}
CPU_BATCHES = {"gp": (16,), "wide": (32,)}


def gp_objective(dtype):
    """Negative log marginal likelihood of an ARD Gaussian process on 48 points."""
    import jax.numpy as jnp

    rng = np.random.default_rng(0)
    inputs = rng.uniform(size=(48, 4))
    outputs = np.sin(6 * inputs[:, 0]) + inputs[:, 1] ** 2 + 0.05 * rng.normal(size=48)
    inputs, outputs = jnp.asarray(inputs, dtype), jnp.asarray(outputs, dtype)

    def loss(log_params):
        scales, variance, nugget = (
            jnp.exp(log_params[:4]),
            jnp.exp(log_params[4]),
            jnp.exp(log_params[5]) + 1e-4,
        )
        gaps = (inputs[:, None] - inputs[None]) / scales
        covariance = variance * jnp.exp(-0.5 * jnp.sum(gaps**2, -1))
        chol = jnp.linalg.cholesky(covariance + nugget * jnp.eye(48, dtype=dtype))
        white = jnp.linalg.solve(chol, outputs)
        return (0.5 * white @ white + jnp.sum(jnp.log(jnp.diag(chol)))) / 48

    return loss


def run(variant: str, dtype_name: str, problems: list[str], out: pathlib.Path):
    import jax

    jax.config.update("jax_enable_x64", dtype_name == "f64")
    import jax.numpy as jnp

    import vlse
    from vlse.optim import minimise

    on_cpu = jax.default_backend() == "cpu"
    print(f"{variant} {vlse.__file__} {jax.devices()[0]}", flush=True)
    expected = pathlib.Path(os.environ["PYTHONPATH"]).resolve()
    assert pathlib.Path(vlse.__file__).resolve().is_relative_to(expected), "wrong vlse loaded"
    dtype = dict(f32=jnp.float32, f64=jnp.float64)[dtype_name]
    for problem in problems:
        name, d, box, bounded = PROBLEMS[problem]
        fun = getattr(vlse, name)(d=d) if name else gp_objective(dtype)
        lo, hi = box or (np.asarray(b, dtype=np.float64) for b in fun.domain)
        lo, hi = (np.broadcast_to(b, (d,)) for b in (lo, hi))
        bounds = (jnp.asarray(lo, dtype), jnp.asarray(hi, dtype)) if bounded else None
        tol = TOLS[dtype_name] * (64 / d if name == "Ackley" else 1.0)
        batches = CPU_BATCHES.get(problem, (256,)) if on_cpu else GPU_BATCHES.get(problem, (4096,))
        for batch in batches:
            starts = jnp.asarray(np.random.default_rng(0).uniform(lo, hi, (batch, d)), dtype)
            one = lambda x0: minimise(fun, x0, bounds, tol=tol, max_iterations=1000)
            solve = jax.jit((lambda xs: jax.lax.map(one, xs)) if on_cpu else jax.vmap(one))
            t0 = time.perf_counter()
            compiled = solve.lower(starts).compile()
            compile_s = time.perf_counter() - t0
            jax.block_until_ready(compiled(starts))
            seconds, t_end = [], time.perf_counter() + 2.0
            while len(seconds) < 5 or (time.perf_counter() < t_end and len(seconds) < 50):
                t0 = time.perf_counter()
                state = jax.block_until_ready(compiled(starts))
                seconds.append(time.perf_counter() - t0)
            state = jax.device_get(state)
            key = f"{dtype_name}-{problem}-b{batch}"
            row = dict(
                variant=variant,
                config=key,
                ms=1e3 * float(np.median(seconds)),
                spread=float(np.subtract(*np.percentile(seconds, [75, 25])) / np.median(seconds)),
                compile_s=compile_s,
                iter_mean=float(state.iteration.mean()),
                iter_max=int(state.iteration.max()),
                evals_mean=float(state.n_fun_eval.mean()),
                evals_max=int(state.n_fun_eval.max()),
                converged=float((state.error <= tol).mean()),
                nonfinite=float((~np.isfinite(state.f)).mean()),
            )
            print(json.dumps(row), flush=True)
            with (out / f"{variant}-{dtype_name}.jsonl").open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            np.save(out / f"{variant}-{key}.npy", np.asarray(state.f, np.float64))


def table(out: pathlib.Path, baseline: str):
    """Speedup and per-start change of f against the baseline, per config; last run of each wins."""
    rows = {}
    for path in sorted(out.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            rows[row["config"], row["variant"]] = row
    for config in sorted({config for config, _ in rows}):
        print(f"\n{config:20s} {'ms':>9s} {'x':>6s} {'iqr':>5s} {'comp':>5s} {'conv':>6s} "
              f"{'iter':>10s} {'evals':>10s} {'worse':>6s} {'better':>6s}")
        base = rows.get((config, baseline))
        for (_, variant), r in sorted((k, r) for k, r in rows.items() if k[0] == config):
            speedup = worse = better = float("nan")
            if base:
                speedup = base["ms"] / r["ms"]
                f, f_base = (np.load(out / f"{v}-{config}.npy") for v in (variant, baseline))
                gap = (f - f_base) / (1.0 + np.abs(f_base))
                limit = 1e-6 if config.startswith("f64") else 1e-3
                worse, better = (gap > limit).mean(), (gap < -limit).mean()
            print(f"  {variant:18s} {r['ms']:9.2f} {speedup:6.2f} {r['spread']:5.2f} {r['compile_s']:5.1f} "
                  f"{r['converged']:6.3f} {r['iter_mean']:5.1f}/{r['iter_max']:<4d} "
                  f"{r['evals_mean']:5.1f}/{r['evals_max']:<4d} {worse:6.3f} {better:6.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "table"))
    p.add_argument("--variant")
    p.add_argument("--dtype", choices=("f32", "f64"))
    p.add_argument("--problems", default=",".join(PROBLEMS))
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--baseline", default="baseline")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "run":
        run(args.variant, args.dtype, args.problems.split(","), args.out)
    else:
        table(args.out, args.baseline)


if __name__ == "__main__":
    main()
