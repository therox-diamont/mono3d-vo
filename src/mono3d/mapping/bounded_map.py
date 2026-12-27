"""Strictly O(1) bounded 3D memory architecture for continuous embedded operation:
1. Pre-allocated SoA Active Point Pool (fixed capacity, free-list recycling, 3-frame probation).
2. Pre-allocated Spatial Voxel Hash Map with LRU eviction (fixed capacity, e.g. 32,768 voxels).
3. Fixed-capacity Keyframe Sliding Window & Circular Trajectory History.
"""

from __future__ import annotations

from collections import OrderedDict
import numpy as np

from mono3d.config import MemoryConfig
from mono3d.contracts import CandidatePoints3D, KeyframeRecord, PointSlotState


class BoundedVoxelHashMap:
    """Fixed-capacity spatial 3D voxel hash table backed by pre-allocated SoA arrays and LRU."""

    def __init__(self, max_voxels: int, voxel_size: float) -> None:
        self.max_voxels = int(max_voxels)
        self.inv_voxel_size = 1.0 / max(1e-5, float(voxel_size))

        self._xyz = np.zeros((self.max_voxels, 3), dtype=np.float32)
        self._intensity = np.zeros(self.max_voxels, dtype=np.float32)
        self._hits = np.zeros(self.max_voxels, dtype=np.uint16)
        self._occupied = np.zeros(self.max_voxels, dtype=bool)

        self._free_slots: list[int] = list(range(self.max_voxels - 1, -1, -1))
        self._lru: OrderedDict[tuple[int, int, int], int] = OrderedDict()

    @property
    def size(self) -> int:
        return len(self._lru)

    def clear(self) -> None:
        self._occupied.fill(False)
        self._hits.fill(0)
        self._free_slots = list(range(self.max_voxels - 1, -1, -1))
        self._lru.clear()

    def upsert_points(self, xyz_w: np.ndarray, intensities: np.ndarray) -> None:
        """Insert or merge confirmed 3D points into quantized voxels with O(1) LRU eviction."""
        n = xyz_w.shape[0]
        if n == 0:
            return

        valid = np.all(np.isfinite(xyz_w), axis=1)
        pts = xyz_w[valid]
        ints = intensities[valid]
        if pts.shape[0] == 0:
            return

        q = np.floor(pts * self.inv_voxel_size).astype(np.int32)

        for i in range(pts.shape[0]):
            key = (int(q[i, 0]), int(q[i, 1]), int(q[i, 2]))
            slot = self._lru.get(key)
            if slot is not None:
                # Running exponential/weighted centroid refinement inside existing voxel
                self._lru.move_to_end(key)
                h = int(self._hits[slot])
                w_new = 1.0 / float(min(h + 1, 16))
                self._xyz[slot] = (1.0 - w_new) * self._xyz[slot] + w_new * pts[i]
                self._intensity[slot] = (1.0 - w_new) * self._intensity[slot] + w_new * float(ints[i])
                if h < 65534:
                    self._hits[slot] = h + 1
            else:
                if self._free_slots:
                    slot = self._free_slots.pop()
                else:
                    # Table at strict capacity -> evict Least-Recently-Used voxel slot
                    _, slot = self._lru.popitem(last=False)

                self._xyz[slot] = pts[i]
                self._intensity[slot] = float(ints[i])
                self._hits[slot] = 1
                self._occupied[slot] = True
                self._lru[key] = slot

    def export_cloud(self) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous copies of all occupied voxel centroids and uint8 intensities."""
        if not self._lru:
            return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.uint8)
        xyz = np.ascontiguousarray(self._xyz[self._occupied], dtype=np.float32)
        lum = np.ascontiguousarray(
            np.clip(self._intensity[self._occupied], 0, 255), dtype=np.uint8
        )
        return xyz, lum


class BoundedMapManager:
    """Manages active SoA tracking slots (with probation), keyframe window, and voxel map."""

    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        cap = int(cfg.max_active_points)
        self.max_active_points = cap

        # Pre-allocated SoA buffers for active 3D tracking points (zero dynamic resize)
        self.xyz_w = np.zeros((cap, 3), dtype=np.float32)
        self.track_id = np.full(cap, -1, dtype=np.int32)
        self.state = np.zeros(cap, dtype=np.uint8)
        self.intensity = np.zeros(cap, dtype=np.uint8)
        self.age = np.zeros(cap, dtype=np.uint16)
        self.vis_count = np.zeros(cap, dtype=np.uint16)
        self.inl_count = np.zeros(cap, dtype=np.uint16)
        self.missed_streak = np.zeros(cap, dtype=np.uint16)

        self._free_slots: list[int] = list(range(cap - 1, -1, -1))
        self._tid_to_slot: dict[int, int] = {}

        # Bounded sliding window of Keyframes
        self.keyframes: list[KeyframeRecord] = []

        # Persistent bounded 3D voxel hash map
        self.voxel_map = BoundedVoxelHashMap(
            max_voxels=cfg.max_voxels, voxel_size=cfg.voxel_size
        )

        # Bounded circular trajectory buffer
        self._traj_cap = int(cfg.max_trajectory_history)
        self._traj_buf = np.zeros((self._traj_cap, 3), dtype=np.float32)
        self._traj_head = 0
        self._traj_count = 0

    def reset(self) -> None:
        """Reset active slots, keyframes, voxel map, and trajectory in-place (zero allocation)."""
        self.track_id.fill(-1)
        self.state.fill(int(PointSlotState.EMPTY))
        self.age.fill(0)
        self.vis_count.fill(0)
        self.inl_count.fill(0)
        self.missed_streak.fill(0)
        self._free_slots = list(range(self.max_active_points - 1, -1, -1))
        self._tid_to_slot.clear()
        self.keyframes.clear()
        self.voxel_map.clear()
        self._traj_head = 0
        self._traj_count = 0

    @property
    def num_active_points(self) -> int:
        return len(self._tid_to_slot)

    @property
    def mapped_track_ids(self) -> set[int]:
        return set(self._tid_to_slot.keys())

    def append_trajectory_point(self, center_w: np.ndarray) -> None:
        """Append camera center to fixed-size circular buffer."""
        self._traj_buf[self._traj_head] = center_w.astype(np.float32)
        self._traj_head = (self._traj_head + 1) % self._traj_cap
        if self._traj_count < self._traj_cap:
            self._traj_count += 1

    def get_trajectory(self) -> np.ndarray:
        """Return ordered trajectory points float32[T, 3]."""
        if self._traj_count == 0:
            return np.empty((0, 3), dtype=np.float32)
        if self._traj_count < self._traj_cap:
            return self._traj_buf[: self._traj_count].copy()
        return np.vstack(
            [self._traj_buf[self._traj_head :], self._traj_buf[: self._traj_head]]
        )

    def add_keyframe(self, kf: KeyframeRecord, cull_idx: int | None = None) -> None:
        """Insert keyframe into sliding window, culling redundant or oldest entry if full."""
        if cull_idx is not None and 0 <= cull_idx < len(self.keyframes):
            self.keyframes.pop(cull_idx)
        elif len(self.keyframes) >= self.cfg.max_keyframes:
            self.keyframes.pop(0)
        self.keyframes.append(kf)

    def insert_points(
        self, candidates: CandidatePoints3D, confirm_immediately: bool = False
    ) -> int:
        """Insert newly triangulated 3D points into pre-allocated SoA pool."""
        inserted = 0
        init_state = (
            int(PointSlotState.CONFIRMED)
            if confirm_immediately
            else int(PointSlotState.PROBATION)
        )

        confirmed_xyz: list[np.ndarray] = []
        confirmed_int: list[int] = []

        for i in range(candidates.count):
            tid = int(candidates.track_ids[i])
            if tid in self._tid_to_slot:
                continue
            if not self._free_slots:
                # Reclaim oldest probation slot first, or highest missed_streak slot
                self._evict_one_slot()
                if not self._free_slots:
                    break

            slot = self._free_slots.pop()
            self.xyz_w[slot] = candidates.xyz_w[i]
            self.track_id[slot] = tid
            self.state[slot] = init_state
            self.intensity[slot] = candidates.intensities[i]
            self.age[slot] = 1
            self.vis_count[slot] = 1
            self.inl_count[slot] = 1
            self.missed_streak[slot] = 0
            self._tid_to_slot[tid] = slot
            inserted += 1

            if confirm_immediately:
                confirmed_xyz.append(candidates.xyz_w[i])
                confirmed_int.append(int(candidates.intensities[i]))

        if confirmed_xyz:
            self.voxel_map.upsert_points(
                np.vstack(confirmed_xyz).astype(np.float32),
                np.array(confirmed_int, dtype=np.uint8),
            )
        return inserted

    def match_tracks_for_pnp(
        self, track_ids: np.ndarray, xy_norm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (pts_3d_w, xy_norm_2d, matched_track_ids) for active 3D map points."""
        slots: list[int] = []
        obs_indices: list[int] = []
        tids_list = track_ids.tolist()
        for idx, tid in enumerate(tids_list):
            slot = self._tid_to_slot.get(tid)
            if slot is not None:
                slots.append(slot)
                obs_indices.append(idx)

        if not slots:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 2), dtype=np.float32),
                np.empty(0, dtype=np.int32),
            )

        slot_arr = np.array(slots, dtype=np.int32)
        obs_arr = np.array(obs_indices, dtype=np.int32)
        return (
            self.xyz_w[slot_arr],
            xy_norm[obs_arr],
            track_ids[obs_arr],
        )

    def update_observations_and_cull(
        self,
        visible_track_ids: np.ndarray,
        inlier_track_ids: np.ndarray,
    ) -> None:
        """Advance probation state machine, promote confirmed points to VoxelHashMap,
        and recycle bogus outliers or stale lost 2D tracks in O(N_active).
        """
        if not self._tid_to_slot:
            return

        vis_set = set(visible_track_ids.tolist())
        inl_set = set(inlier_track_ids.tolist())

        to_free: list[int] = []
        promoted_xyz: list[np.ndarray] = []
        promoted_int: list[int] = []

        for tid, slot in list(self._tid_to_slot.items()):
            self.age[slot] = min(65534, int(self.age[slot]) + 1)
            if tid in vis_set:
                self.missed_streak[slot] = 0
                self.vis_count[slot] = min(65534, int(self.vis_count[slot]) + 1)
                if tid in inl_set:
                    self.inl_count[slot] = min(65534, int(self.inl_count[slot]) + 1)
            else:
                self.missed_streak[slot] = min(65534, int(self.missed_streak[slot]) + 1)

            st = int(self.state[slot])
            vis = int(self.vis_count[slot])
            inl = int(self.inl_count[slot])
            ratio = float(inl) / float(max(1, vis))

            if st == int(PointSlotState.PROBATION):
                if inl >= self.cfg.probation_min_inliers and ratio >= self.cfg.probation_min_ratio:
                    self.state[slot] = int(PointSlotState.CONFIRMED)
                    promoted_xyz.append(self.xyz_w[slot].copy())
                    promoted_int.append(int(self.intensity[slot]))
                elif (
                    int(self.age[slot]) >= self.cfg.probation_max_age
                    or int(self.missed_streak[slot]) >= 2
                ):
                    # Failed probation -> reject outlier before it ever pollutes the 3D map
                    to_free.append(slot)
            elif st == int(PointSlotState.CONFIRMED):
                # KLT track IDs are monotonic; once a 2D track disappears for >3 frames,
                # its confirmed 3D point is already stored in VoxelHashMap -> recycle active slot!
                if int(self.missed_streak[slot]) > 3 or ratio < 0.30:
                    to_free.append(slot)

        for slot in to_free:
            self._release_slot(slot)

        if promoted_xyz:
            self.voxel_map.upsert_points(
                np.vstack(promoted_xyz).astype(np.float32),
                np.array(promoted_int, dtype=np.uint8),
            )

    def get_active_arrays_for_ba(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (slots, track_ids, xyz_w) for all active points."""
        if not self._tid_to_slot:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty((0, 3), dtype=np.float32),
            )
        slots = np.array(list(self._tid_to_slot.values()), dtype=np.int32)
        return slots, self.track_id[slots].copy(), self.xyz_w[slots].copy()

    def apply_ba_updates(self, slots: np.ndarray, updated_xyz_w: np.ndarray) -> None:
        """Write Local BA optimized 3D coordinates back to active pool and refresh voxels."""
        if slots.shape[0] == 0:
            return
        valid = np.all(np.isfinite(updated_xyz_w), axis=1)
        v_slots = slots[valid]
        v_xyz = updated_xyz_w[valid]
        self.xyz_w[v_slots] = v_xyz

        conf_mask = self.state[v_slots] == int(PointSlotState.CONFIRMED)
        if np.any(conf_mask):
            self.voxel_map.upsert_points(
                v_xyz[conf_mask], self.intensity[v_slots[conf_mask]]
            )

    def _release_slot(self, slot: int) -> None:
        tid = int(self.track_id[slot])
        if tid in self._tid_to_slot:
            del self._tid_to_slot[tid]
        self.track_id[slot] = -1
        self.state[slot] = int(PointSlotState.EMPTY)
        self.age[slot] = 0
        self.vis_count[slot] = 0
        self.inl_count[slot] = 0
        self.missed_streak[slot] = 0
        self._free_slots.append(slot)

    def _evict_one_slot(self) -> None:
        """Evict least useful active slot when all 2048 tracking slots are busy."""
        best_slot = -1
        best_score = 1e9
        for slot in self._tid_to_slot.values():
            # Prefer evicting probation or missed tracks first
            is_conf = 1.0 if self.state[slot] == int(PointSlotState.CONFIRMED) else 0.0
            score = is_conf * 100.0 + float(self.inl_count[slot]) - 50.0 * float(self.missed_streak[slot])
            if score < best_score:
                best_score = score
                best_slot = slot
        if best_slot >= 0:
            self._release_slot(best_slot)
