import logging
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Tuple

import gtsam
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from gtsam import NonlinearFactorGraph, Values, noiseModel
# NOTE: Import our custom SL4 class and bindings (assumed already wrapped)
# `gtsam` should be installed via `gtsam_with_sl4` repository
from gtsam import SL4, PriorFactorSL4, BetweenFactorSL4
from gtsam.symbol_shorthand import X

from vggt_slam import factors as slam_factors
from vggt_slam.sl4_utils import SL4NoiseConfig, make_sl4_noise, project_sl4_to_sim3

logger = logging.getLogger(__name__)

@dataclass
class SL4OptimizerSettings:
    noise: SL4NoiseConfig = field(default_factory=SL4NoiseConfig)
    projective_reg_weight: float = 0.0
    soft_rails: bool = False
    soft_rail_sigma: float = 0.1
    soft_rail_projective_sigma: float = 10.0

    @property
    def projective_reg_sigma(self) -> Optional[float]:
        if self.projective_reg_weight <= 0:
            return None
        return 1.0 / self.projective_reg_weight


class PoseGraph:
    def __init__(self, settings: Optional[SL4OptimizerSettings] = None):
        """Initialize a factor graph for SL(4) nodes with configurable regularization."""
        self.settings = settings or SL4OptimizerSettings()
        self.graph = NonlinearFactorGraph()
        self.values = Values()

        noise_cfg = self.settings.noise
        projective_sigma = noise_cfg.projective_sigma()
        self.relative_noise = make_sl4_noise(
            base_sigma=noise_cfg.base_sigma,
            projective_sigma=projective_sigma,
            projective_indices=noise_cfg.projective_indices,
        )
        anchor_sigmas = np.full(15, noise_cfg.anchor_sigma, dtype=float)
        self.anchor_noise = noiseModel.Diagonal.Sigmas(anchor_sigmas)
        self.projective_regularizer_sigma = self.settings.projective_reg_sigma
        self.projective_indices = tuple(noise_cfg.projective_indices)
        self.soft_rail_noise = None
        if self.settings.soft_rails:
            self.soft_rail_noise = make_sl4_noise(
                base_sigma=self.settings.soft_rail_sigma,
                projective_sigma=self.settings.soft_rail_projective_sigma,
                projective_indices=noise_cfg.projective_indices,
            )
        self.initialized_nodes = set()
        self.num_loop_closures = 0 # Just used for debugging and analysis
        self.last_optimization_stats = None

    def add_homography(self, key, global_h):
        """Add a new homography node to the graph."""
        print("det(global_h)", np.linalg.det(global_h))
        key = X(key)
        if key in self.initialized_nodes:
            print(f"SL4 {key} already exists.")
            return
        self.values.insert(key, SL4(global_h))
        self.initialized_nodes.add(key)
        self._maybe_add_projective_regularizer(key)

    def add_between_factor(self, key1, key2, relative_h, noise):
        """Add a relative SL4 constraint between two nodes."""
        key1 = X(key1)
        key2 = X(key2)
        if key1 not in self.initialized_nodes or key2 not in self.initialized_nodes:
            raise ValueError(f"Both poses {key1} and {key2} must exist before adding a factor.")
        between = gtsam.BetweenFactorSL4(key1, key2, SL4(relative_h), noise)
        self.graph.add(between)
        if self.soft_rail_noise is not None:
            sim3_matrix = project_sl4_to_sim3(relative_h)
            sim_factor = gtsam.BetweenFactorSL4(key1, key2, SL4(sim3_matrix), self.soft_rail_noise)
            self.graph.add(sim_factor)
    
    def add_prior_factor(self, key, global_h, noise):
        key = X(key)
        if key not in self.initialized_nodes:
            raise ValueError(f"Trying to add prior factor for key {key} but it is not in the graph.")
        self.graph.add(PriorFactorSL4(key, SL4(global_h), noise))

    def get_homography(self, node_id):
        """
        Get the optimized SL4 homography at a specific node.
        :param node_id: The ID of the node.
        :return: gtsam.SL4 homography of the node.
        """
        # if node_id >= self.pose_count:
        #     raise ValueError(f"Node ID {node_id} does not exist in the graph.")

        node_id = X(node_id)
        return self.values.atSL4(node_id)
    
    def optimize(self):
        """Optimize the graph and update estimates."""
        optimizer = gtsam.LevenbergMarquardtOptimizer(self.graph, self.values)
        initial_error = float(optimizer.error())
        initial_values = Values(self.values)

        start_time = time.perf_counter()
        result = optimizer.optimize()
        runtime_sec = time.perf_counter() - start_time

        final_error = float(optimizer.error())
        self.values = result  # Update values with optimized results

        factor_errors_before = self._factor_error_snapshot(initial_values)
        factor_errors_after = self._factor_error_snapshot(result)
        iterations = getattr(optimizer, "iterations", lambda: None)()
        marginals = self._compute_marginals()

        self.last_optimization_stats = {
            "initial_error": initial_error,
            "final_error": final_error,
            "runtime_sec": runtime_sec,
            "iterations": iterations,
            "factor_errors_before": factor_errors_before,
            "factor_errors_after": factor_errors_after,
            "state_marginals": marginals,
        }

        logger.info(
            "PoseGraph LM optimize: error %.6f -> %.6f%s (%.3fs)",
            initial_error,
            final_error,
            "" if iterations is None else f" over {iterations} iterations",
            runtime_sec,
        )

        return self.last_optimization_stats

    def get_last_optimization_stats(self):
        """Return diagnostics from the most recent optimization run."""
        return self.last_optimization_stats

    def _compute_marginals(self):
        """Compute marginal covariances for each SL(4) node."""
        try:
            marginals = gtsam.Marginals(self.graph, self.values)
        except RuntimeError as exc:  # gtsam throws when factor graph is singular
            logger.warning("Failed to compute SL4 marginals: %s", exc)
            return None

        summary = {}
        for key in sorted(self.initialized_nodes):
            cov = marginals.marginalCovariance(key)
            diag = np.sqrt(np.maximum(np.diag(cov), 0.0))
            summary[self._format_key(key)] = diag.tolist()
        return summary

    def _format_key(self, key: int) -> str:
        try:
            symbol = gtsam.Symbol(key)
            return f"{symbol.chr()}{symbol.index()}"
        except Exception:  # pragma: no cover
            return str(key)

    def _maybe_add_projective_regularizer(self, key: int) -> None:
        if self.projective_regularizer_sigma is None:
            return
        factor = slam_factors.create_projective_regularizer_factor(key, self.projective_regularizer_sigma)
        self.graph.add(factor)

    def _factor_error_snapshot(self, values: Values):
        """Capture per-factor residuals against a provided set of values."""
        snapshot = []
        for idx in range(self.graph.size()):
            factor = self.graph.at(idx)
            snapshot.append({
                "index": idx,
                "type": type(factor).__name__,
                "keys": self._format_factor_keys(factor),
                "error": float(factor.error(values)),
            })
        return snapshot

    @staticmethod
    def _format_factor_keys(factor) -> list:
        formatted = []
        for key in factor.keys():
            try:
                symbol = gtsam.Symbol(key)
                formatted.append(f"{symbol.chr()}{symbol.index()}")
            except Exception:  # pragma: no cover - defensive for non-symbol keys
                formatted.append(str(key))
        return formatted

    def print_estimates(self):
        """Print the optimized poses."""
        for key in sorted(self.initialized_nodes):
            print(f"Homography{key}:\n{self.values.atSL4(key)}\n")
    
    def increment_loop_closure(self):
        """Increment the loop closure count."""
        self.num_loop_closures += 1
    
    def get_num_loops(self):
        """Get the number of loop closures."""
        return self.num_loop_closures


if __name__ == "__main__":
        # Random noise generator
    rng = np.random.default_rng(seed=42)
    def random_noise_vector(dim=15):
        return rng.uniform(low=-0.1, high=0.1, size=dim)

    # Create PoseGraph instance
    pg = PoseGraph()

    # SL4 transformations
    H12 = np.array([[1.0, 0.1, 0.0, 2.0],
                    [0.0, 1.0, 0.0, 3.0],
                    [0.0, 0.0, 1.0, 5.0],
                    [0.001, 0.002, 0.0, 1.0]])

    H23 = np.array([[0.9, 0.2, 0.0, 1.5],
                    [0.1, 1.1, 0.0, -2.0],
                    [0.0, 0.0, 0.8, 4.0],
                    [0.002, 0.003, 0.0005, 1.0]])

    H34 = np.array([[1.05, -0.1, 0.0, 3.0],
                    [0.2, 0.95, 0.0, 1.0],
                    [0.0, 0.0, 0.9, 2.5],
                    [0.0015, -0.001, 0.0003, 1.0]])

    H45 = np.array([[0.98, 0.05, 0.0, -1.0],
                    [-0.05, 1.02, 0.0, 2.0],
                    [0.0, 0.0, 1.1, 0.5],
                    [0.0008, 0.0015, -0.0002, 1.0]])

    # Compose ground-truth poses
    H1 = SL4(np.eye(4))
    H12_SL4 = SL4(H12)
    H23_SL4 = SL4(H23)
    H34_SL4 = SL4(H34)
    H45_SL4 = SL4(H45)

    H2 = H1.compose(H12_SL4)
    H3 = H2.compose(H23_SL4)
    H4 = H3.compose(H34_SL4)
    H5 = H4.compose(H45_SL4)
    H52 = H5.inverse().compose(H2)

    gt_poses = [H1, H2, H3, H4, H5]

    # Add initial nodes
    for i, pose in enumerate(gt_poses, 1):
        noise = random_noise_vector()
        noisy_pose = pose.compose(SL4.Expmap(noise))
        pg.add_homography(i, noisy_pose.matrix())

    # Add prior on node 1
    pg.add_prior_factor(1, np.eye(4), pg.anchor_noise)

    # Add odometry edges
    pg.add_between_factor(1, 2, H12, pg.relative_noise)
    pg.add_between_factor(2, 3, H23, pg.relative_noise)
    pg.add_between_factor(3, 4, H34, pg.relative_noise)
    pg.add_between_factor(4, 5, H45, pg.relative_noise)
    pg.add_between_factor(5, 2, H52.matrix(), pg.relative_noise)  # loop closure

    # Optimize
    pg.optimize()

    # Check results
    for i, gt_pose in enumerate(gt_poses, 1):
        est_pose = pg.get_homography(i)
        if not gt_pose.equals(est_pose, 1e-8):
            print(f"\033[1;31mPose {i} is outside tolerance!")

    print("\033[1;32mSuccessfully optimized!\033[0m")
