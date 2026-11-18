import torch
from go2_mujoco_mimic.tasks.mimic.task import MimicTask
from .config import DEFAULT_MAX_XY_ERROR
from .anchor import features, reanchor


class AnchorTask(MimicTask):
    def __init__(self, cfg, world_tracking=False, max_xy_error=DEFAULT_MAX_XY_ERROR):
        super().__init__(cfg)
        self.world_tracking = world_tracking
        self.max_xy_error = max_xy_error

    def xy_error_margin(self, position, reference):
        delta = position[:, :2] - reference[:, :2]
        return torch.linalg.vector_norm(delta, dim=-1) - self.max_xy_error

    def terminated(self, root_position, root_quat, ref_position, ref_quat):
        failed = super().terminated(root_position, root_quat, ref_position, ref_quat)
        if self.world_tracking and self.cfg.terminate_on_tracking_error:
            failed = failed | (self.xy_error_margin(root_position, ref_position) > 0)
        return failed

    def reward(self, actual, reference, action, previous_action, joint_pos, limits, dt, **kwargs):
        if self.world_tracking:
            target_pose = reanchor(actual, reference)
            tracked_pose = actual
        else:
            tracked_pose, target_pose = features(actual), features(reference)
        total, terms = super().reward(tracked_pose, target_pose, action,
                                     previous_action, joint_pos, limits, dt, **kwargs)
        # Differentiable height-gated foot slip proxy, used in real and imagined
        # transitions alike. This is not a measured contact-force label.
        ids = [4, 8, 12, 16]
        h = actual['pos'][:, ids, 2] - .022
        contact = torch.sigmoid((.015-h)/.01)
        slip = -.1 * (contact * actual['linear_vel'][:, ids, :2].square().sum(-1)).mean(-1)
        terms['foot_slip'] = slip * dt
        return total + terms['foot_slip'], terms
