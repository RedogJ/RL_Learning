"""单步采集可在专用 Warp 流上重放。Replay 写指针和采集步数留在图外。"""
import torch


class Collector:
    def __init__(self, env, task, actor, cfg):
        self.env, self.task, self.actor = env, task, actor
        self.exploration = cfg.train.exploration
        self.episode_steps = round(cfg.env.episode_seconds * cfg.env.control_hz)
        self.episode_return = torch.zeros_like(env.steps, dtype=torch.float32)
        self.use_graph = env.backend == 'warp' and cfg.env.cuda_graph
        self.policy_graph = None
        self.warmup = 2
        self.totals = {}
        # 图的输出会被下一次重放覆盖。每个时间步都要有独立的归一化样本。
        shape = (cfg.train.collect_steps, cfg.env.num_envs)
        self.fresh = tuple(torch.empty(*shape, width, device=env.device)
                           for width in (37, 12, 42, cfg.env.future * 21))

    def _policy(self):
        env, task = self.env, self.task
        state = env.state()
        history, last, step = env.history.clone(), env.last_action.clone(), env.steps.clone()
        tick = task.clock(step)
        goals = task.goal(state, tick)
        residual = self.actor(history, goals) + self.exploration * torch.randn_like(last)
        action = task.command(residual.clamp(-1, 1), tick)
        return action, state, history, last, step, tick, goals

    def _finish(self, following, action, state, history, last, step, tick, goals):
        env, task = self.env, self.task
        terms = task.reward(state, following, action, last, tick)
        reward = sum(terms.values())
        failed = task.termination(following, tick=tick+1)
        done = failed | (env.steps >= self.episode_steps)
        row = dict(state=state, next_state=following, action=action, previous_action=last,
                   history=history, step=step, tick=tick, done=done)
        self.episode_return.add_(reward)
        metrics = dict(count=done.sum(), returns=(self.episode_return*done).sum(),
                       duration=(env.steps*done).sum()*env.dt, fallen=failed.sum(), reward=reward.mean())
        metrics.update({f'term/{k}': v.mean() for k, v in terms.items()})
        if not self.totals:
            self.totals = {k: torch.zeros_like(v) for k, v in metrics.items()}
        for k, v in metrics.items():
            self.totals[k].add_(v)
        self.episode_return.masked_fill_(done, 0)
        task.reset(env, done)
        return row, goals

    def _next(self):
        if not self.use_graph or self.warmup:
            if self.use_graph:
                self.warmup -= 1
            inputs = self._policy()
            return self._finish(self.env.step(inputs[0]), *inputs)
        # Warp 的物理图不能嵌套在 Torch 图中。三段使用同一非阻塞流，顺序执行。
        if self.policy_graph is None:
            self.policy_graph = torch.cuda.CUDAGraph()
            self.finish_graph = torch.cuda.CUDAGraph()
            self.following = torch.empty_like(self.fresh[0][0])
            with torch.cuda.graph(self.policy_graph, stream=self.env.torch_stream):
                self.inputs = self._policy()
            with torch.cuda.graph(self.finish_graph, stream=self.env.torch_stream):
                self.outputs = self._finish(self.following, *self.inputs)
        self.policy_graph.replay()
        self.following.copy_(self.env.step(self.inputs[0]))
        self.finish_graph.replay()
        return self.outputs

    @torch.no_grad()
    def collect(self, replay):
        with self.env.stream():
            for v in self.totals.values():
                v.zero_()
            for i in range(len(self.fresh[0])):
                row, goals = self._next()
                replay.add(row)
                for buf, value in zip(self.fresh, (row['state'], row['action'], row['history'][:, -1], goals)):
                    buf[i].copy_(value)
        return self.fresh, self.totals
