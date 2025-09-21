import re
import os
from typing import Dict, List, Optional

import cv2
import torch
import numpy as np
import open3d as o3d

class Submap:
    def __init__(self, submap_id):
        self.submap_id = submap_id
        self.H_world_map = None
        self.R_world_map = None
        self.poses = None
        self.frames = None
        self.vggt_intrinscs = None
        self.retrieval_vectors = None
        self.colors = None # (S, H, W, 3)
        self.conf = None # (S, H, W)
        self.conf_masks = None # (S, H, W)
        self.conf_threshold = None
        self.pointclouds = None # (S, H, W, 3)
        self.voxelized_points = None
        self.last_non_loop_frame_index = None
        self.frame_ids = None
        self.intrinsics_raw = None
        self.intrinsics_processed = None
        self.intrinsics_stats = None
        self.review_flags: List[Dict[str, object]] = []
    
    def add_all_poses(self, poses):
        self.poses = poses

    def add_all_points(self, points, colors, conf, conf_threshold_percentile, intrinsics, intrinsics_raw: Optional[np.ndarray] = None):
        self.pointclouds = points
        self.colors = colors
        self.conf = conf
        self.conf_threshold = np.percentile(self.conf, conf_threshold_percentile)
        self.set_intrinsics(intrinsics, intrinsics_raw)
    
    def set_intrinsics(self, intrinsics: np.ndarray, intrinsics_raw: Optional[np.ndarray] = None):
        if intrinsics is None:
            return
        self.vggt_intrinscs = intrinsics
        self.intrinsics_processed = intrinsics
        if intrinsics_raw is not None:
            self.intrinsics_raw = intrinsics_raw
        elif self.intrinsics_raw is None:
            self.intrinsics_raw = intrinsics
        self.intrinsics_stats = self._compute_intrinsics_summary()
            
    def add_all_frames(self, frames):
        self.frames = frames
    
    def add_all_retrieval_vectors(self, retrieval_vectors):
        self.retrieval_vectors = retrieval_vectors
    
    def get_id(self):
        return self.submap_id

    def get_conf_threshold(self):
        return self.conf_threshold
    
    def get_frame_at_index(self, index):
        return self.frames[index, ...]
    
    def get_last_non_loop_frame_index(self):
        return self.last_non_loop_frame_index

    def get_all_frames(self):
        return self.frames
    
    def get_all_retrieval_vectors(self):
        return self.retrieval_vectors

    def get_all_poses_world(self, ignore_loop_closure_frames=False):
        projection_mat_list = self.vggt_intrinscs @ np.linalg.inv(self.poses)[:,0:3,:] @ np.linalg.inv(self.H_world_map)
        poses = []
        for index, projection_mat in enumerate(projection_mat_list):
            cal, rot, trans = cv2.decomposeProjectionMatrix(projection_mat)[0:3]
            # print("cal", cal/cal[2,2])
            trans = trans/trans[3,0] # TODO see if we should normalize the rotation too with this.
            pose = np.eye(4)
            pose[0:3, 0:3] = np.linalg.inv(rot)
            pose[0:3,3] = trans[0:3,0]
            poses.append(pose)
            if ignore_loop_closure_frames and index == self.last_non_loop_frame_index:
                break
        return np.stack(poses, axis=0)
    
    def get_frame_pointcloud(self, pose_index):
        return self.pointclouds[pose_index]

    def set_frame_ids(self, file_paths):
        """
        Extract the frame number (integer or decimal) from the file names, 
        removing any leading zeros, and add them all to a list.

        Note: This does not include any of the loop closure frames.
        """
        frame_ids = []
        for path in file_paths:
            filename = os.path.basename(path)
            match = re.search(r'\d+(?:\.\d+)?', filename)  # matches integers and decimals
            if match:
                frame_ids.append(float(match.group()))
            else:
                raise ValueError(f"No number found in image name: {filename}")
        self.frame_ids = frame_ids

    def set_last_non_loop_frame_index(self, last_non_loop_frame_index):
        self.last_non_loop_frame_index = last_non_loop_frame_index

    def set_reference_homography(self, H_world_map):
        self.H_world_map = H_world_map
    
    def set_all_retrieval_vectors(self, retrieval_vectors):
        self.retrieval_vectors = retrieval_vectors
    
    def set_conf_masks(self, conf_masks):
        self.conf_masks = conf_masks

    def add_review_flag(self, flag: Dict[str, object]) -> None:
        self.review_flags.append(flag)

    def get_reference_homography(self):
        return self.H_world_map

    def get_pose_subframe(self, pose_index):
        return np.linalg.inv(self.poses[pose_index])
    
    def get_frame_ids(self):
        # Note this does not include any of the loop closure frames
        return self.frame_ids

    def filter_data_by_confidence(self, data, stride = 1):
        if stride == 1:
            init_conf_mask = self.conf >= self.conf_threshold
            return data[init_conf_mask]
        else:
            conf_sub = self.conf[:, ::stride, ::stride]
            data_sub = data[:, ::stride, ::stride, :]

            init_conf_mask = conf_sub >= self.conf_threshold
            return data_sub[init_conf_mask]

    def get_points_list_in_world_frame(self, ignore_loop_closure_frames=False):
        point_list = []
        frame_id_list = []
        frame_conf_mask = []
        for index,points in enumerate(self.pointclouds):
            points_flat = points.reshape(-1, 3)
            points_homogeneous = np.hstack([points_flat, np.ones((points_flat.shape[0], 1))])
            points_transformed = (self.H_world_map @ points_homogeneous.T).T
            point_list.append((points_transformed[:, :3] / points_transformed[:, 3:]).reshape(points.shape))
            frame_id_list.append(self.frame_ids[index])
            conf_mask = self.conf_masks[index] >= self.conf_threshold
            frame_conf_mask.append(conf_mask)
            if ignore_loop_closure_frames and index == self.last_non_loop_frame_index:
                break
        return point_list, frame_id_list, frame_conf_mask

    def get_points_in_world_frame(self, stride = 1):
        points = self.filter_data_by_confidence(self.pointclouds, stride)

        points_flat = points.reshape(-1, 3)
        points_homogeneous = np.hstack([points_flat, np.ones((points_flat.shape[0], 1))])
        points_transformed = (self.H_world_map @ points_homogeneous.T).T
        return points_transformed[:, :3] / points_transformed[:, 3:]

    def get_voxel_points_in_world_frame(self, voxel_size, nb_points=8, factor_for_outlier_rejection=2.0):
        if self.voxelized_points is None:
            if voxel_size > 0.0:
                points = self.filter_data_by_confidence(self.pointclouds)
                points_flat = points.reshape(-1, 3)
                colors = self.filter_data_by_confidence(self.colors)
                colors_flat = colors.reshape(-1, 3) / 255.0

                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points_flat)
                pcd.colors = o3d.utility.Vector3dVector(colors_flat)
                self.voxelized_points = pcd.voxel_down_sample(voxel_size=voxel_size)
                if (nb_points > 0):
                    self.voxelized_points, _ = self.voxelized_points.remove_radius_outlier(nb_points=nb_points,
                                                                                           radius=voxel_size * factor_for_outlier_rejection)
            else:
                raise RuntimeError("`voxel_size` should be larger than 0.0.")

        points_flat = np.asarray(self.voxelized_points.points)
        points_homogeneous = np.hstack([points_flat, np.ones((points_flat.shape[0], 1))])
        points_transformed = (self.H_world_map @ points_homogeneous.T).T

        voxelized_points_in_world_frame = o3d.geometry.PointCloud()
        voxelized_points_in_world_frame.points = o3d.utility.Vector3dVector(points_transformed[:, :3] / points_transformed[:, 3:])
        voxelized_points_in_world_frame.colors = self.voxelized_points.colors
        return voxelized_points_in_world_frame
    
    def get_points_colors(self, stride = 1):
        colors = self.filter_data_by_confidence(self.colors, stride)
        return colors.reshape(-1, 3)

    def get_intrinsics_sequence(self) -> Optional[np.ndarray]:
        return self.intrinsics_processed

    def _intrinsic_components(self, intrinsics: np.ndarray) -> Dict[str, np.ndarray]:
        fx = intrinsics[:, 0, 0]
        fy = intrinsics[:, 1, 1]
        cx = intrinsics[:, 0, 2]
        cy = intrinsics[:, 1, 2]
        return {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
        }

    def _stats_dict(self, values: np.ndarray) -> Dict[str, float]:
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    def _compute_intrinsics_summary(self) -> Optional[Dict[str, object]]:
        if self.intrinsics_processed is None:
            return None

        summary: Dict[str, object] = {
            "frames": int(self.intrinsics_processed.shape[0]),
        }

        if self.intrinsics_raw is not None:
            raw_components = self._intrinsic_components(np.asarray(self.intrinsics_raw))
            summary["raw"] = {name: self._stats_dict(vals) for name, vals in raw_components.items()}

        processed_components = self._intrinsic_components(np.asarray(self.intrinsics_processed))
        summary["processed"] = {name: self._stats_dict(vals) for name, vals in processed_components.items()}
        summary["review_flags"] = list(self.review_flags)
        return summary

    def get_intrinsics_summary(self) -> Optional[Dict[str, object]]:
        if self.intrinsics_stats is None:
            return None
        # Always include up-to-date review flags
        stats = dict(self.intrinsics_stats)
        stats["review_flags"] = list(self.review_flags)
        return stats
