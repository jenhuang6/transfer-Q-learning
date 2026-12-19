"""Two-fold correction of source Bellman labels using logged trajectories only.

No simulator transition/reward truth enters this module.  The response maps
cache reward and next-state indicators, so multiplying by each frozen value
function is exactly the requested re-fit of a linear continuation regression.
"""

import numpy as np


class _StageCorrection:
    def __init__(self, src, tfit, features, gamma, seed, min_count=5):
        self.src, self.target = src, tfit
        self.features = np.asarray(features, dtype=float)
        self.N = len(self.features)
        self.H = np.asarray(src["s"]).shape[1]
        self.K = 3
        self.gamma = float(gamma)
        self.basis = np.column_stack([np.ones(self.N), self.features])
        self.stage = np.arange(self.H)
        self.s = np.asarray(src["s"], dtype=int)
        self.a = np.asarray(src["a"], dtype=int)
        if self.features.shape != (self.N, 2):
            raise ValueError("features must be [Z, U/2], with two columns")
        if np.asarray(tfit["s"]).shape[1] != self.H:
            raise ValueError("source and target must have the same horizon")
        rng = np.random.default_rng(seed)
        self.splits = []
        for log in (src, tfit):
            if len(log["s"]) < 2:
                raise ValueError("two-fold correction needs >=2 trajectories/domain")
            self.splits.append(np.array_split(rng.permutation(len(log["s"])), 2))
        self.source_fold = np.empty(len(src["s"]), dtype=int)
        self.target_fold = np.empty(len(tfit["s"]), dtype=int)
        for assignment, folds in zip((self.source_fold, self.target_fold), self.splits):
            for fold, ids in enumerate(folds):
                assignment[ids] = fold

        # Support is computed once on full fitting data, not the validation data.
        self.counts = np.zeros((2, self.H, self.K, 2), dtype=int)
        for domain, log in enumerate((src, tfit)):
            for h in self.stage:
                group = (self.features[np.asarray(log["s"])[:, h], 0] > 0).astype(int)
                index = np.asarray(log["a"])[:, h] * 2 + group
                self.counts[domain, h] = np.bincount(index, minlength=self.K*2).reshape(self.K, 2)
        supported = np.all(self.counts >= min_count, axis=0)
        group_s = (self.features[self.s, 0] > 0).astype(int)
        self.weights = supported[self.stage, self.a, group_s].astype(float)

        # fold, stage, action, coefficient, [reward, 10 next-state indicators]
        self.maps = np.zeros((2, self.H, self.K, 3, 1+self.N))
        self.fit_records = []
        for heldout in (0, 1):
            trainfold = 1-heldout
            cs, ys = self._sufficient(src, self.splits[0][trainfold])
            ct, yt = self._sufficient(tfit, self.splits[1][trainfold])
            for h in self.stage:
                for a in range(self.K):
                    ns, nt = int(cs[h, a].sum()), int(ct[h, a].sum())
                    if ns:
                        fallback = ys[h, a].sum(axis=0)/ns
                        mu_s = np.tile(fallback, (self.N, 1))
                        np.divide(ys[h, a], cs[h, a, :, None], out=mu_s,
                                  where=cs[h, a, :, None] > 0)
                    else:
                        mu_s = np.zeros((self.N, 1+self.N))
                        # A missing source action cannot support correction.
                        absent = ((self.source_fold[:, None] == heldout)
                                  & (self.stage[None, :] == h) & (self.a == a))
                        self.weights[absent] = 0.
                    root = np.sqrt(ct[h, a])
                    design = self.basis * root[:, None]
                    residual_sum = yt[h, a] - ct[h, a, :, None]*mu_s
                    response = np.divide(residual_sum, root[:, None],
                                         out=np.zeros_like(residual_sum), where=root[:, None] > 0)
                    rank = int(np.linalg.matrix_rank(design, tol=1.e-9))
                    self.maps[heldout, h, a] = np.linalg.pinv(design, rcond=1.e-9) @ response
                    self.fit_records.append(dict(heldout_fold=heldout, h=int(h+1), action=a,
                                                 n_source=ns, n_target=nt, rank=rank,
                                                 source_fallback_cells=int((cs[h, a] == 0).sum())))
        self.extremes = []

    def _sufficient(self, log, ids):
        counts = np.zeros((self.H, self.K, self.N))
        sums = np.zeros((self.H, self.K, self.N, self.N+1))
        s, a, r, nxt = [np.asarray(log[k])[ids] for k in ("s", "a", "r", "next")]
        done = np.asarray(log.get("done", np.broadcast_to(self.stage == self.H-1,
                                                         np.asarray(log["s"]).shape)))[ids]
        for h in self.stage:
            cell = a[:, h]*self.N+s[:, h]
            counts[h] = np.bincount(cell, minlength=self.K*self.N).reshape(self.K, self.N)
            sums[h, :, :, 0] = np.bincount(cell, weights=r[:, h], minlength=self.K*self.N).reshape(self.K, self.N)
            live = (~done[:, h].astype(bool)) & (nxt[:, h] >= 0) & (nxt[:, h] < self.N)
            if h == self.H-1:
                live[:] = False
            pair = cell[live]*self.N+nxt[live, h]
            sums[h, :, :, 1:] = np.bincount(pair, minlength=self.K*self.N*self.N).reshape(self.K, self.N, self.N)
        return counts, sums

    def next_values(self, log, value):
        nxt = np.asarray(log["next"], dtype=int)
        live = (nxt >= 0) & (nxt < self.N)
        if "done" in log:
            live &= ~np.asarray(log["done"], dtype=bool)
        live[:, -1] = False
        return np.where(live, value[self.stage+1, np.clip(nxt, 0, self.N-1)], 0.)

    def components(self, value):
        """Return cross-fitted reward and continuation shifts on source rows."""
        value = np.asarray(value, dtype=float)
        if value.shape != (self.H+1, self.N):
            raise ValueError("value must have shape (H+1, N)")
        dr = np.einsum("sp,fhap->fhas", self.basis, self.maps[..., 0])
        ccoef = np.einsum("fhapj,hj->fhap", self.maps[..., 1:], value[1:])
        dc = np.einsum("sp,fhap->fhas", self.basis, ccoef)
        dc[:, -1] = 0.
        index = (self.source_fold[:, None], self.stage, self.a, self.s)
        return dr[index], dc[index]

    def labels(self, value, mode):
        base = np.asarray(self.src["r"], dtype=float) + self.gamma*self.next_values(self.src, value)
        if mode == "pooling":
            return base, np.ones_like(base)
        if mode == "raw":
            return base, self.weights.copy()
        if mode != "corrected":
            raise ValueError("unknown source-label mode: "+mode)
        dr, dc = self.components(value)
        delta = dr+self.gamma*dc
        supported = self.weights > 0
        self.extremes.append(dict(
            min=float(delta.min()), max=float(delta.max()),
            absmax=float(np.abs(delta).max()), reward_absmax=float(np.abs(dr).max()),
            continuation_absmax=float(np.abs(dc).max()),
            supported_absmax=float(np.abs(delta[supported]).max()) if supported.any() else 0.))
        return base+delta, self.weights.copy()

    def diagnostics(self):
        return dict(support_fraction_by_stage=self.weights.mean(axis=0).tolist(),
                    support_counts=self.counts.tolist(), fit_records=self.fit_records,
                    rank_deficient_fits=sum(x["rank"] < 3 for x in self.fit_records),
                    missing_source_action_fits=sum(x["n_source"] == 0 for x in self.fit_records),
                    missing_target_action_fits=sum(x["n_target"] == 0 for x in self.fit_records),
                    correction_blocks=self.extremes,
                    correction_absmax=max((x["absmax"] for x in self.extremes), default=0.))


class Correction(_StageCorrection):
    """Observed-data-only correction with joint bootstrap and normal-means EB.

    The inherited point regression is the exact v2 estimator. Bootstrap draws
    resample whole trajectories independently in the two domains; the SAME
    paired domain draws feed reward, stage continuation, and pooled transition
    fits, retaining their covariance. Prior scales are pooled across eligible
    stage/action blocks within each fitting fold, never using held-out data.
    """
    MODES = ('raw', 'corrected', 'fixed', 'shrunk_stage', 'pooled', 'shrunk_pooled')

    def __init__(self, src, tfit, features, gamma, seed, min_count=5, boot=64):
        super().__init__(src, tfit, features, gamma, seed, min_count)
        self.B = int(boot)
        if self.B < 2:
            raise ValueError('paired bootstrap needs at least two replicates')
        self.seed = int(seed)
        self.z_index = (self.features[:, 0] > 0).astype(int)
        self.u_values = np.unique(self.features[:, 1])
        self.u_index = np.searchsorted(self.u_values, self.features[:, 1])
        if self.N != 10 or len(self.u_values) != 5:
            raise ValueError('pooled model requires the specified 2 x 5 Cartesian state space')
        self.z_indicator = np.eye(2)[self.z_index]
        self.u_indicator = np.eye(5)[self.u_index]
        self.target_state_weights = np.zeros((2, self.H, self.N, self.K))
        self.stage_identifiable = np.zeros((2, self.H, self.N, self.K), dtype=bool)
        self.pooled_identifiable = np.zeros_like(self.stage_identifiable)
        self.pooled_difference = np.zeros((2, self.N, self.K, self.N))
        self.factor_counts = []
        self.fold_suff = []
        for heldout in (0, 1):
            fitfold = 1-heldout
            cs, ys = self._sufficient(src, self.splits[0][fitfold])
            ct, yt = self._sufficient(tfit, self.splits[1][fitfold])
            self.fold_suff.append(((cs, ys), (ct, yt)))
            denom = ct.sum(axis=-1)
            self.target_state_weights[heldout] = np.divide(
                ct, denom[..., None], out=np.zeros_like(ct), where=denom[..., None] > 0).transpose(0, 2, 1)
            ps, zs, us = self._pooled_kernel(ys[None])
            pt, zt, ut = self._pooled_kernel(yt[None])
            self.pooled_difference[heldout] = pt[0]-ps[0]
            source_distinct = self._distinct_factor_trajectories(src, self.splits[0][fitfold])
            target_distinct = self._distinct_factor_trajectories(tfit, self.splits[1][fitfold])
            local_ok = ((source_distinct[0][self.z_index] >= 2)
                        & (target_distinct[0][self.z_index] >= 2)
                        & (source_distinct[1][self.u_index, None] >= 2)
                        & (target_distinct[1][self.u_index, None] >= 2))
            self.pooled_identifiable[heldout] = local_ok[None]
            self.pooled_identifiable[heldout, -1] = False
            self.factor_counts.append(dict(
                heldout_fold=heldout, source_z_transitions=zs[0].sum(axis=-1).tolist(),
                target_z_transitions=zt[0].sum(axis=-1).tolist(),
                source_u_transitions=us[0].sum(axis=-1).tolist(),
                target_u_transitions=ut[0].sum(axis=-1).tolist(),
                source_z_trajectories=source_distinct[0].tolist(), target_z_trajectories=target_distinct[0].tolist(),
                source_u_trajectories=source_distinct[1].tolist(), target_u_trajectories=target_distinct[1].tolist()))
        for record in self.fit_records:
            self.stage_identifiable[record['heldout_fold'], record['h']-1, :, record['action']] = (
                record['rank'] == 3 and record['n_target'] >= 4 and record['n_source'] > 0)
        self.support_grid = np.zeros((2, self.H, self.N, self.K), dtype=float)
        eligible = np.all(self.counts >= min_count, axis=0)
        self.support_grid[:] = eligible[:, :, self.z_index].transpose(0, 2, 1)[None]
        for record in self.fit_records:
            if not record['n_source']:
                self.support_grid[record['heldout_fold'], record['h']-1, :, record['action']] = 0.
        self._bootstrap_ready = False
        self._grid_cache = None
        self.reset_diagnostics()

    def reset_diagnostics(self):
        """Clear run-specific traces without changing fits, bootstrap draws or RNG."""
        self.history = {mode: [] for mode in self.MODES}
        self.extremes = []

    def _distinct_factor_trajectories(self, log, ids):
        state, action, nxt = [np.asarray(log[k])[ids] for k in ('s', 'a', 'next')]
        live = (nxt >= 0) & (nxt < self.N)
        if 'done' in log:
            live &= ~np.asarray(log['done'])[ids]
        live[:, -1] = False
        z, u = self.z_index[state], self.u_index[state]
        zcounts = np.array([[np.any(live & (z == group) & (action == a), axis=1).sum()
                             for a in range(self.K)] for group in range(2)])
        ucounts = np.array([np.any(live & (u == group), axis=1).sum() for group in range(5)])
        return zcounts, ucounts

    def _pooled_kernel(self, responses):
        # responses: replicate, stage, action, state, [reward, next-state indicators].
        transitions = responses[..., 1:].sum(axis=1)
        zcounts = np.einsum('bast,si,tj->biaj', transitions, self.z_indicator, self.z_indicator)
        ucounts = np.einsum('bast,si,tj->bij', transitions, self.u_indicator, self.u_indicator)
        pz = (zcounts+.5)/(zcounts.sum(axis=-1, keepdims=True)+1.)
        pu = (ucounts+.2)/(ucounts.sum(axis=-1, keepdims=True)+1.)
        pz_grid = pz[:, self.z_index][:, :, :, self.z_index]
        pu_grid = pu[:, self.u_index][:, :, self.u_index]
        kernel = pz_grid*pu_grid[:, :, None, :]
        np.testing.assert_allclose(kernel.sum(axis=-1), 1., atol=1.e-13)
        return kernel, zcounts, ucounts

    def _bootstrap_sufficient(self, log, ids, rng):
        n = len(ids)
        # A single trajectory multiplicity drives ALL stages and responses.
        multiplicity = rng.multinomial(n, np.full(n, 1./n), size=self.B)
        counts = np.zeros((self.B, self.H, self.K, self.N))
        sums = np.zeros((self.B, self.H, self.K, self.N, self.N+1))
        state, action, reward, nxt = [np.asarray(log[k])[ids] for k in ('s', 'a', 'r', 'next')]
        done = np.asarray(log.get('done', np.broadcast_to(self.stage == self.H-1,
                                                         np.asarray(log['s']).shape)))[ids]
        for h in self.stage:
            cell = action[:, h]*self.N+state[:, h]
            live = (~done[:, h].astype(bool)) & (nxt[:, h] >= 0) & (nxt[:, h] < self.N)
            if h == self.H-1:
                live[:] = False
            pair = cell[live]*self.N+nxt[live, h]
            for b, weight in enumerate(multiplicity):
                counts[b, h] = np.bincount(cell, weights=weight, minlength=self.K*self.N).reshape(self.K, self.N)
                sums[b, h, :, :, 0] = np.bincount(cell, weights=weight*reward[:, h], minlength=self.K*self.N).reshape(self.K, self.N)
                sums[b, h, :, :, 1:] = np.bincount(pair, weights=weight[live], minlength=self.K*self.N*self.N).reshape(self.K, self.N, self.N)
        return counts, sums

    def _ensure_bootstrap(self):
        if self._bootstrap_ready:
            return
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 31073]))
        maps, kernels, ranks = [], [], []
        for heldout in (0, 1):
            fitfold = 1-heldout
            cs, ys = self._bootstrap_sufficient(self.src, self.splits[0][fitfold], rng)
            ct, yt = self._bootstrap_sufficient(self.target, self.splits[1][fitfold], rng)
            totals = cs.sum(axis=-1)
            fallback = np.divide(ys.sum(axis=-2), totals[..., None],
                                 out=np.zeros_like(ys.sum(axis=-2)), where=totals[..., None] > 0)
            mu_s = np.broadcast_to(fallback[..., None, :], ys.shape).copy()
            np.divide(ys, cs[..., None], out=mu_s, where=cs[..., None] > 0)
            root = np.sqrt(ct)
            design = root[..., None]*self.basis
            residual = yt-ct[..., None]*mu_s
            response = np.divide(residual, root[..., None], out=np.zeros_like(residual), where=root[..., None] > 0)
            maps.append(np.linalg.pinv(design, rcond=1.e-9) @ response)
            ranks.append(np.linalg.matrix_rank(design, tol=1.e-9))
            ps, _, _ = self._pooled_kernel(ys)
            pt, _, _ = self._pooled_kernel(yt)
            kernels.append(pt-ps)
        self.bootstrap_maps = np.stack(maps)
        self.bootstrap_pooled_difference = np.stack(kernels)
        self.bootstrap_ranks = np.stack(ranks)
        self.bootstrap_reward = np.einsum('sp,fbhap->fbhsa', self.basis, self.bootstrap_maps[..., 0])
        self.bootstrap_reward_centered = self.bootstrap_reward-self.bootstrap_reward.mean(axis=1, keepdims=True)
        self.reward_variance = self.bootstrap_reward.var(axis=1, ddof=1)
        self._bootstrap_ready = True

    def _prior(self, delta, variance, identifiable, terminal=False):
        """Correlated normal-means moment EB; no independence across gridpoints claimed."""
        valid = identifiable.copy()
        if terminal:
            valid[:, -1] = False
        weight = self.target_state_weights*valid
        mass = weight.sum(axis=2, keepdims=True)
        weight = np.divide(weight, mass, out=np.zeros_like(weight), where=mass > 0)
        block_moment = np.sum(weight*(delta**2-variance), axis=2)
        blocks = mass[:, :, 0, :] > 0
        n_blocks = blocks.sum(axis=(1, 2))
        raw = np.divide((block_moment*blocks).sum(axis=(1, 2)), n_blocks,
                        out=np.zeros(2), where=n_blocks > 0)
        tau = np.maximum(raw, 0.)
        tau_grid = np.broadcast_to(tau[:, None, None, None], delta.shape)
        denominator = tau_grid+variance
        kappa = np.divide(tau_grid, denominator, out=np.zeros_like(delta), where=denominator > 0)*valid
        return kappa, tau_grid, dict(raw_moment=raw.tolist(), tau_squared=tau.tolist(),
                                    eligible_blocks=n_blocks.tolist())

    def grids(self, value, mode):
        """Pure diagnostic calculation; all grid arrays have axes fold,h,state,action.

        Variances condition on this supplied V. The shrunk-combination variance
        fixes the plug-in kappas; it does not include EB-scale fitting uncertainty.
        """
        if mode not in self.MODES:
            raise ValueError('unknown correction mode: '+mode)
        value = np.asarray(value, dtype=float)
        if value.shape != (self.H+1, self.N) or not np.isfinite(value).all():
            raise ValueError('finite value must have shape (H+1,N)')
        if self._grid_cache is not None:
            old_value, old_mode, grid = self._grid_cache
            if old_mode == mode and np.array_equal(old_value, value):
                return grid
        self._ensure_bootstrap()
        dr = np.einsum('sp,fhap->fhsa', self.basis, self.maps[..., 0])
        pooled = mode in ('pooled', 'shrunk_pooled')
        if pooled:
            dc = np.einsum('fsaj,hj->fhsa', self.pooled_difference, value[1:])
            bc = np.einsum('fbsaj,hj->fbhsa', self.bootstrap_pooled_difference, value[1:])
        else:
            coef = np.einsum('fhapj,hj->fhap', self.maps[..., 1:], value[1:])
            dc = np.einsum('sp,fhap->fhsa', self.basis, coef)
            bcoef = np.einsum('fbhapj,hj->fbhap', self.bootstrap_maps[..., 1:], value[1:])
            bc = np.einsum('sp,fbhap->fbhsa', self.basis, bcoef)
        dc[:, -1] = 0.
        bc[:, :, -1] = 0.
        varr, varc = self.reward_variance, bc.var(axis=1, ddof=1)
        bc_centered = bc-bc.mean(axis=1, keepdims=True)
        cov = np.sum(self.bootstrap_reward_centered*bc_centered, axis=1)/(self.B-1)
        c_identifiable = (self.pooled_identifiable if pooled else self.stage_identifiable).copy()
        c_identifiable[:, -1] = False
        kr_adaptive, taur, prior_r = self._prior(dr, varr, self.stage_identifiable)
        kc_adaptive, tauc, prior_c = self._prior(dc, varc, c_identifiable, terminal=True)
        if mode.startswith('shrunk'):
            kr, kc = kr_adaptive, kc_adaptive
        elif mode == 'fixed':
            kr, kc = np.full_like(dr, .25), np.full_like(dc, .25)
        elif mode == 'raw':
            kr, kc = np.zeros_like(dr), np.zeros_like(dc)
        else:
            kr, kc = np.ones_like(dr), np.ones_like(dc)
        kc[:, -1] = 0.
        totalvar = np.maximum(varr+self.gamma**2*varc+2*self.gamma*cov, 0.)
        shrunk_totalvar = np.maximum(kr**2*varr+self.gamma**2*kc**2*varc+2*self.gamma*kr*kc*cov, 0.)
        grid = dict(dr=dr, dc=dc, effective_dr=kr*dr, effective_dc=kc*dc,
                    kappa_r=kr, kappa_c=kc, var_r=varr, var_c=varc, cov_rc=cov,
                    total_var=totalvar, shrunk_total_var=shrunk_totalvar,
                    tau_r=taur, tau_c=tauc, prior_r=prior_r, prior_c=prior_c,
                    stage_identifiable=self.stage_identifiable, continuation_identifiable=c_identifiable,
                    support_grid=self.support_grid, weights=self.weights,
                    mode=mode, pooled_continuation=pooled)
        self._grid_cache = (value.copy(), mode, grid)
        self.last_grid = grid
        return grid

    def labels(self, value, mode):
        grid = self.grids(value, mode)
        index = (self.source_fold[:, None], self.stage, self.s, self.a)
        dr, dc = grid['effective_dr'][index], grid['effective_dc'][index]
        base = np.asarray(self.src['r'], dtype=float)+self.gamma*self.next_values(self.src, np.asarray(value))
        delta = dr+self.gamma*dc
        supported = self.weights > 0
        kr, kc = grid['kappa_r'][index], grid['kappa_c'][index]
        record = dict(mode=mode, block=len(self.history[mode])+1,
                      correction_absmax=float(np.abs(delta).max()),
                      supported_correction_absmax=float(np.abs(delta[supported]).max()) if supported.any() else 0.,
                      kappa_r_mean=float(kr.mean()), kappa_c_nonterminal_mean=float(kc[:, :-1].mean()) if self.H>1 else 0.,
                      kappa_r_supported_mean=float(kr[supported].mean()) if supported.any() else 0.,
                      kappa_c_supported_mean=float(kc[supported].mean()) if supported.any() else 0.,
                      prior_r=grid['prior_r'], prior_c=grid['prior_c'])
        self.history[mode].append(record)
        return base+delta, self.weights.copy()

    def diagnostics(self):
        return dict(support_fraction_by_stage=self.weights.mean(axis=0).tolist(),
                    support_counts=self.counts.tolist(), fit_records=self.fit_records,
                    rank_deficient_fits=sum(x['rank'] < 3 for x in self.fit_records),
                    stage_shrinkage_unidentifiable_blocks=int((~self.stage_identifiable[:, :, 0, :]).sum()),
                    factor_counts=self.factor_counts, bootstrap_replicates=self.B,
                    bootstrap_rank_deficient_fraction=(self.bootstrap_ranks < 3).mean(axis=1).tolist()
                        if self._bootstrap_ready else None,
                    prior_scale='one per inner fold/component; equal-weight eligible h,a blocks',
                    uncertainty='paired trajectory bootstrap conditional on supplied V; fixed-kappa plug-in shrunk variance',
                    mode_history={key: list(value) for key, value in self.history.items()})
