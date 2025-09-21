import os
import logging
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import open3d as o3d
from scipy.spatial.transform import Rotation as R

class GraphMap:
    def __init__(self):
        self.submaps = dict()
        self.logger = logging.getLogger(__name__)
    
    def get_num_submaps(self):
        return len(self.submaps)

    def add_submap(self, submap):
        submap_id = submap.get_id()
        self.submaps[submap_id] = submap
    
    def get_largest_key(self):
        if len(self.submaps) == 0:
            return -1
        return max(self.submaps.keys())
    
    def get_submap(self, id):
        return self.submaps[id]

    def get_latest_submap(self):
        return self.get_submap(self.get_largest_key())
    
    def retrieve_best_score_frame(self, query_vector, current_submap_id, ignore_last_submap=True):
        overall_best_score = 1000
        overall_best_submap_id = 0
        overall_best_frame_index = 0
        # search for best image to target image
        for submap_key in self.submaps.keys():
            if submap_key == current_submap_id:
                continue

            if ignore_last_submap and (submap_key == current_submap_id-1):
                continue

            else:
                submap = self.submaps[submap_key]
                submap_embeddings = submap.get_all_retrieval_vectors()
                scores = []
                for embedding in submap_embeddings:
                    score = torch.linalg.norm(embedding-query_vector)
                    scores.append(score.item())
                
                best_score_id = np.argmin(scores)
                best_score = scores[best_score_id]

                if best_score < overall_best_score:
                    overall_best_score = best_score
                    overall_best_submap_id = submap_key
                    overall_best_frame_index = best_score_id

        return overall_best_score, overall_best_submap_id, overall_best_frame_index

    def get_frames_from_loops(self, loops):
        frames = []
        for detected_loop in loops:
            frames.append(self.submaps[detected_loop.detected_submap_id].get_frame_at_index(detected_loop.detected_submap_frame))
        
        return frames
    
    def update_submap_homographies(self, graph):
        for submap_key in self.submaps.keys():
            submap = self.submaps[submap_key]
            submap.set_reference_homography(graph.get_homography(submap_key).matrix())
    
    def get_submaps(self):
        return self.submaps.values()

    def ordered_submaps_by_key(self):
        for k in sorted(self.submaps):
            yield self.submaps[k]

    def write_poses_to_file(self, file_name: str, include_metrics: bool = False) -> None:
        """Serialize frame poses to disk with optional homography metrics.

        When ``include_metrics`` is ``True`` additional diagnostic columns are appended
        per frame: singular values of the linear 3x3 block (ordered descending) and
        norms of the projective row of the optimized homography associated with the
        submap. This enables downstream scripts to track scale and shear drift.
        """

        header_written = False
        with open(file_name, "w") as f:
            for submap in self.ordered_submaps_by_key():
                poses = submap.get_all_poses_world(ignore_loop_closure_frames=True)
                frame_ids = submap.get_frame_ids()
                assert len(poses) == len(frame_ids), "Number of provided poses and number of frame ids do not match"

                homography_metrics = (
                    self._compute_homography_metrics(submap.get_reference_homography())
                    if include_metrics else None
                )

                if include_metrics and not header_written:
                    columns = [
                        "# frame_id", "tx", "ty", "tz", "qx", "qy", "qz", "qw",
                        "sigma_0", "sigma_1", "sigma_2",
                        "proj_row_norm_xyz", "proj_row_norm",
                        "proj_row_w"
                    ]
                    f.write(" ".join(columns) + "\n")
                    header_written = True

                for frame_id, pose in zip(frame_ids, poses):
                    x, y, z = pose[0:3, 3]
                    rotation_matrix = pose[0:3, 0:3]
                    quaternion = R.from_matrix(rotation_matrix).as_quat() # x, y, z, w
                    values: List[float] = [float(frame_id), x, y, z, *quaternion]

                    if include_metrics:
                        if homography_metrics is None:
                            self.logger.warning(
                                "Submap %s lacks a reference homography; emitting NaN diagnostics",
                                submap.get_id(),
                            )
                            metrics = [np.nan] * 6
                        else:
                            singular_values = homography_metrics["singular_values"]
                            metrics = [
                                float(singular_values[0]),
                                float(singular_values[1]),
                                float(singular_values[2]),
                                float(homography_metrics["proj_row_norm_xyz"]),
                                float(homography_metrics["proj_row_norm"]),
                                float(homography_metrics["proj_row_w"]),
                            ]
                        values.extend(metrics)
                    f.write(" ".join(f"{v:.8f}" for v in values) + "\n")

    @staticmethod
    def _compute_homography_metrics(
        h_matrix: Optional[np.ndarray],
    ) -> Optional[Dict[str, Union[float, List[float]]]]:
        """Compute scale/shear metrics for a homography.

        Returns a dictionary containing singular values of the 3x3 linear block,
        the norm of the projective row (first three components and full row),
        and the raw projective ``w`` component. ``None`` is returned when the
        homography has not been initialized.
        """

        if h_matrix is None:
            return None

        if h_matrix.shape != (4, 4):
            raise ValueError("Expected a 4x4 homography matrix for diagnostics")

        linear_block = h_matrix[:3, :3]
        singular_values = [float(s) for s in np.linalg.svd(linear_block, compute_uv=False)]
        proj_row = h_matrix[3, :]

        return {
            "singular_values": singular_values,
            "proj_row_norm_xyz": float(np.linalg.norm(proj_row[:3])),
            "proj_row_norm": float(np.linalg.norm(proj_row)),
            "proj_row_w": float(proj_row[3]),
        }

    def save_framewise_pointclouds(self, file_name):
        os.makedirs(file_name, exist_ok=True)
        for submap in self.ordered_submaps_by_key():
            pointclouds, frame_ids, conf_masks = submap.get_points_list_in_world_frame(ignore_loop_closure_frames=True)
            for frame_id, pointcloud, conf_masks in zip(frame_ids, pointclouds, conf_masks):
                # save pcd as numpy array
                np.savez(f"{file_name}/{frame_id}.npz", pointcloud=pointcloud, mask=conf_masks)
                

    def write_points_to_file(self, file_name):
        pcd_all = []
        colors_all = []
        for submap in self.ordered_submaps_by_key():
            pcd = submap.get_points_in_world_frame()
            pcd = pcd.reshape(-1, 3)
            pcd_all.append(pcd)
            colors_all.append(submap.get_points_colors())
        pcd_all = np.concatenate(pcd_all, axis=0)
        colors_all = np.concatenate(colors_all, axis=0)
        if colors_all.max() > 1.0:
            colors_all = colors_all / 255.0
        pcd_all = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pcd_all))
        pcd_all.colors = o3d.utility.Vector3dVector(colors_all)
        o3d.io.write_point_cloud(file_name, pcd_all)
