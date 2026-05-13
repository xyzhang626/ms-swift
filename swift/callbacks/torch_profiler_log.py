# Lightweight PyTorch profiler callback for local performance debugging.
import os
import torch
from transformers import TrainerControl, TrainerState
from typing import TYPE_CHECKING

from swift.utils import get_logger
from .base import TrainerCallback

if TYPE_CHECKING:
    from swift.trainers import Trainer, TrainingArguments

logger = get_logger()


class TorchProfilerLogCallback(TrainerCallback):
    """Profile a few training steps with torch.profiler and write summaries."""

    def __init__(self, args: 'TrainingArguments', trainer: 'Trainer'):
        super().__init__(args, trainer)
        self.prof = None
        self.prof_dir = None

    def on_train_begin(self, args: 'TrainingArguments', state: TrainerState, control: TrainerControl, **kwargs):
        if os.environ.get('SWIFT_TORCH_PROFILER', '0') != '1':
            return
        rank = int(os.environ.get('RANK', '0'))
        prof_ranks = os.environ.get('TORCH_PROF_RANKS', '0')
        enabled_ranks = {int(x) for x in prof_ranks.split(',') if x.strip()}
        if rank not in enabled_ranks:
            return
        wait = int(os.environ.get('TORCH_PROF_WAIT', '1'))
        warmup = int(os.environ.get('TORCH_PROF_WARMUP', '1'))
        active = int(os.environ.get('TORCH_PROF_ACTIVE', '3'))
        base_prof_dir = os.environ.get('TORCH_PROF_DIR') or os.path.join(args.output_dir, 'torch_profiler')
        self.prof_dir = os.path.join(base_prof_dir, f'rank{rank}')
        os.makedirs(self.prof_dir, exist_ok=True)
        logger.info(f'Torch profiler enabled: wait={wait}, warmup={warmup}, active={active}, dir={self.prof_dir}')
        self.prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(self.prof_dir),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_flops=True,
        )
        self.prof.__enter__()

    def on_step_end(self, args: 'TrainingArguments', state: TrainerState, control: TrainerControl, **kwargs):
        if self.prof is not None:
            self.prof.step()

    def on_train_end(self, args: 'TrainingArguments', state: TrainerState, control: TrainerControl, **kwargs):
        if self.prof is None:
            return
        try:
            self.prof.__exit__(None, None, None)
            by_cuda = self.prof.key_averages().table(sort_by='cuda_time_total', row_limit=80)
            by_cpu = self.prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=80)
            cuda_path = os.path.join(self.prof_dir, 'key_averages_cuda_time.txt')
            cpu_path = os.path.join(self.prof_dir, 'key_averages_cpu_time.txt')
            with open(cuda_path, 'w') as f:
                f.write(by_cuda)
            with open(cpu_path, 'w') as f:
                f.write(by_cpu)
            logger.info(f'Torch profiler summaries saved: {cuda_path}, {cpu_path}')
            logger.info('\n' + by_cuda)
        finally:
            self.prof = None
