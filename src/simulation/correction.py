"""Unchanged v3 EB estimator, with one prespecified stage-prior sensitivity."""
import numpy as np
try:
    from ._correction_v3 import Correction as BaseCorrection
except ImportError:
    from _correction_v3 import Correction as BaseCorrection

class Correction(BaseCorrection):
    MODES = BaseCorrection.MODES + ('stageaware',)
    def _prior(self, delta, variance, identifiable, terminal=False):
        if not getattr(self, '_stageaware', False):
            return super()._prior(delta, variance, identifiable, terminal)
        valid = identifiable.copy()
        if terminal: valid[:, -1] = False
        w = self.target_state_weights * valid
        mass = w.sum(2, keepdims=True)
        w = np.divide(w, mass, out=np.zeros_like(w), where=mass>0)
        moment = (w*(delta**2-variance)).sum(2)
        good = mass[:,:,0,:]>0
        n = good.sum((1,2))
        global_m = np.divide((moment*good).sum((1,2)), n, out=np.zeros(2), where=n>0)
        nh = good.sum(2)
        # Four pseudo action-blocks toward the global raw moment; fixed in protocol.
        stage_tau = np.maximum(((moment*good).sum(2)+4*global_m[:,None])/(nh+4),0)
        tau = np.broadcast_to(stage_tau[:,:,None,None],delta.shape)
        k = np.divide(tau,tau+variance,out=np.zeros_like(tau),where=tau+variance>0)*valid
        return k,tau,dict(tau_squared=stage_tau.tolist(),pseudo_blocks=4)
    def grids(self, value, mode):
        self._stageaware = mode == 'stageaware'
        # Base code uses startswith('shrunk') to activate the EB factor.
        if not self._stageaware: return super().grids(value,mode)
        self._grid_cache = None
        result = super().grids(value,'shrunk_stage')
        result['mode'] = mode
        self._grid_cache = None
        return result
