"""Analytic-gradient drop-in for the compact v1.1 optimizer."""
import numpy as np
from scipy.optimize import minimize
from mrbi.v1_1 import MRBIOptimizer
from mrbi.analytic_objective import value_gradient

class AnalyticMRBIOptimizer(MRBIOptimizer):
    def objective_gradient(self,z,sigma,*,detector_override=None):
        self.objective_calls+=1
        active=self.cfg.use_detector and self.cfg.gamma!=0 and detector_override is not False
        probes=self._get_probes(float(sigma)) if active else np.empty((0,self.d))
        if active and not self.cfg.use_fixed_probes_per_scale:
            raise ValueError("Analytic MRBI requires fixed probes")
        return value_gradient(z,sigma,probes,self.residual,self.jacobian,self.cfg,self.zero_residual_norm)

    def _optimize_single_scale(self,z0,sigma,maxiter,*,detector_override=None):
        res=minimize(lambda z:self.objective_gradient(z,sigma,detector_override=detector_override),
                     np.asarray(z0,dtype=np.float64),method="L-BFGS-B",jac=True,
                     bounds=[(-self.cfg.search_radius,self.cfg.search_radius)]*self.d,
                     options={"maxiter":int(maxiter),"ftol":float(self.cfg.optimizer_ftol)})
        return np.clip(res.x,-self.cfg.search_radius,self.cfg.search_radius)
