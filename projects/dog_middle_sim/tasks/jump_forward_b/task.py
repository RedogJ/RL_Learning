from pathlib import Path

from ..motion_tracking import MotionTrackingTask


PROJECT = Path(__file__).resolve().parents[2]


class ForwardJumpTask(MotionTrackingTask):
    motion_path = PROJECT / 'data/go2_jump_forward_b_smooth_trial/motion.npz'

    @classmethod
    def reference_path(cls, cfg):
        return PROJECT / cfg.motion_path if cfg.motion_path else cls.motion_path

    def __init__(self, cfg, env, fk):
        self.motion_path = self.reference_path(cfg)
        super().__init__(cfg, env, fk)

    @classmethod
    def require_training_reference(cls, cfg, *, allow_unverified=False):
        from ...reference import Motion

        path = cls.reference_path(cfg)
        motion = Motion(path)
        if motion.com_spline is None:
            raise ValueError(f'前跳参考缺少连续样条，不能用于训练：{path}。')
        if allow_unverified:
            if not cfg.motion_path:
                raise ValueError('试训必须显式指定 --motion。')
            if motion.metadata.get('contact_force_model') == 'motor_jacobian':
                from ...optimize_jump import JumpRetarget, require_motor_torque_limit

                require_motor_torque_limit(JumpRetarget.inspect_export(motion))
            return
        if motion.metadata.get('continuous_dynamics_passed') is not True:
            raise ValueError(f'前跳参考未通过连续动力学验收，不能用于训练：{path}。'
                             '请用 --motion 指定重新验收通过的连续前跳轨迹。')
        if (motion.metadata.get('contact_force_model') == 'motor_jacobian'
                and motion.metadata.get('pose_tracking_passed') is not True):
            raise ValueError(f'电机 VMC 前跳参考未通过姿态与方向检查，不能用于训练：{path}。')
        # Recompute the current contact checks; do not trust legacy export flags alone.
        from ...optimize_jump import JumpRetarget

        report = JumpRetarget.inspect_export(motion)
        if (report.get('contact_force_model') == 'motor_jacobian'
                and not report['contact_events']['passed']):
            raise ValueError(f'逐足接触复查未通过：预设的离地或触地时刻与足底几何不一致：{path}。')
        if not report['passed']:
            raise ValueError(f'前跳参考未通过当前连续动力学复查：{path}；'
                             f'离地足受力峰值 {report["max_detached_foot_force_n"]:.3f} N。'
                             '请运行 middle check-dynamics 查看完整报告。')


class ThirdJumpTrackingTask(MotionTrackingTask):
    """Track the full sampled hip-layout cycle with the coupled third jump."""
    motion_path = PROJECT / 'data/go2_jump_forward_b_third_joint/motion.npz'
