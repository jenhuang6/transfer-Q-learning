"""Ten-state finite-horizon MDPs and evaluation-only population diagnostics.

Training receives observed logs and FEATURES, never an MDP dictionary. Constants
below are fixed before policy experiments. Exact DP is diagnostic/evaluation only.
"""

import numpy as np


STATES = np.array([(z, u) for z in (-1, 1) for u in (-2, -1, 0, 1, 2)], dtype=float)
FEATURES = STATES / np.array([1., 2.])
SETTINGS = ("mixed", "all_bad")
SOURCES = ("s1", "s2", "s3", "s4")
GAMMA = .95


def generate_log(mdp, n, seed, domain_id="target"):
    """Independent trajectories, uniform actions, N(0,1) reward noise.

    Initial state, actions, transitions and reward shocks have independent RNG
    families. Each stage has its own stream, preserving sample-size prefixes
    and common random numbers across horizons and environment configurations.
    Caller must give distinct seeds to independently sampled domains/datasets.
    ``domain_id`` labels provenance only; it does not perturb random streams.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    H, N, K = mdp["H"], mdp["N"], mdp["K"]
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    state = np.zeros((n, H), dtype=np.int64)
    action = np.zeros_like(state)
    nxt = np.full_like(state, -1)
    reward = np.zeros((n, H), dtype=float)
    initial_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    state[:, 0] = initial_rng.choice(N, size=n, p=mdp["initial"])
    for h in range(H):
        arng, prng, rrng = [np.random.default_rng(np.random.SeedSequence([seed, family, h]))
                            for family in (1, 2, 3)]
        action[:, h] = arng.integers(K, size=n)
        reward[:, h] = mdp["r"][h, state[:, h], action[:, h]] + rrng.normal(size=n)
        if h < H-1:
            cdf = np.cumsum(mdp["p"][h, state[:, h], action[:, h]], axis=-1)
            nxt[:, h] = np.minimum((prng.uniform(size=n)[:, None] > cdf).sum(axis=1), N-1)
            state[:, h+1] = nxt[:, h]
    done = np.zeros((n, H), dtype=bool)
    done[:, -1] = True
    ids = np.array([f"{domain_id}:{seed}:{i}" for i in range(n)])
    return dict(s=state, a=action, r=reward, next=nxt, done=done,
                b=np.full((n, H), 1./K), trajectory_id=ids, id=ids.copy())


def subset(log, ids):
    return {key: np.asarray(value)[ids].copy() for key, value in log.items()}


def greedy_policy(q):
    q = np.asarray(q, dtype=float)
    if q.ndim != 3 or q.shape[-1] != 3 or not np.isfinite(q).all():
        raise ValueError("Q must be finite H x 10 x 3")
    return np.eye(q.shape[-1])[q.argmax(axis=-1)]


def softened_policy(q, epsilon=.75):
    if not 0. <= epsilon <= 1.:
        raise ValueError("epsilon must lie in [0,1]")
    return (1.-epsilon)*greedy_policy(q) + epsilon/3.


def evaluate(mdp, policy):
    """Exact return and own-policy undiscounted stage rewards by forward flow."""
    policy = np.asarray(policy, dtype=float)
    shape = (mdp["H"], mdp["N"], mdp["K"])
    if policy.shape != shape or np.any(policy < 0) or not np.isfinite(policy).all():
        raise ValueError("policy must contain finite nonnegative H x 10 x 3 probabilities")
    np.testing.assert_allclose(policy.sum(axis=-1), 1., atol=1.e-10)
    occupancy = np.zeros((mdp["H"], mdp["N"]))
    occupancy[0] = mdp["initial"]
    stage = np.zeros(mdp["H"])
    for h in range(mdp["H"]):
        joint = occupancy[h, :, None]*policy[h]
        stage[h] = np.sum(joint*mdp["r"][h])
        if h < mdp["H"]-1:
            occupancy[h+1] = np.einsum("sa,saj->j", joint, mdp["p"][h])
    total = float(mdp["gamma"]**np.arange(mdp["H"]) @ stage)
    return dict(total=total, stage_rewards=stage, stage_means=stage, occupancy=occupancy)


def optimal(mdp):
    """Population optimal Q, used only for diagnostics and exact evaluation."""
    q = np.zeros((mdp["H"], mdp["N"], mdp["K"]))
    value = np.zeros(mdp["N"])
    for h in range(mdp["H"]-1, -1, -1):
        q[h] = mdp["r"][h] + mdp["gamma"]*np.einsum("saj,j->sa", mdp["p"][h], value)
        value = q[h].max(axis=-1)
    return q


def correction_truth(target, source, value):
    """Oracle target-minus-source corrections for one common frozen V."""
    value = np.asarray(value, dtype=float)
    if value.shape != (target["H"]+1, target["N"]):
        raise ValueError("value must have shape (H+1,10)")
    if source["H"] != target["H"]:
        raise ValueError("horizon mismatch")
    dr = target["r"] - source["r"]
    dc = np.einsum("hsaj,hj->hsa", target["p"]-source["p"], value[1:])
    dc[-1] = 0.
    return dr, dc
