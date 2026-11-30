"""Disk-mapped replay with the original capacity, precision and sampling RNG."""
from pathlib import Path
import numpy as np
import torch


class DiskReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size, dvc, directory):
        self.max_size, self.dvc = max_size, torch.device(dvc)
        self.ptr = self.size = 0
        self.directory = Path(directory)
        self.directory.mkdir(exist_ok=False)
        self.arrays, self.files = {}, []
        self.closed = False
        fields = (('s', state_dim, np.float32), ('a', action_dim, np.float32),
                  ('r', 1, np.float32), ('s_next', state_dim, np.float32), ('dw', 1, np.bool_))
        try:
            for key, width, dtype in fields:
                path = self.directory / (key + '.mmap')
                self.files.append(path)
                value = np.memmap(str(path), mode='w+', dtype=dtype, shape=(max_size, width))
                self.arrays[key] = value
                setattr(self, key, value)
        except BaseException:
            self.close()
            raise

    def add(self, s, a, r, s_next, dw):
        if self.closed:
            raise RuntimeError('Replay buffer is closed')
        for key, value in zip(('s', 'a', 'r', 's_next', 'dw'), (s, a, r, s_next, dw)):
            self.arrays[key][self.ptr] = value
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        if self.closed:
            raise RuntimeError('Replay buffer is closed')
        # Keep the original RNG and device for index generation. Only storage
        # moves; changing the index RNG to NumPy/CPU would change the experiment.
        indices = torch.randint(0, self.size, device=self.dvc, size=(batch_size,)).cpu().numpy()
        return tuple(torch.from_numpy(self.arrays[key][indices]).to(self.dvc)
                     for key in ('s', 'a', 'r', 's_next', 'dw'))

    def close(self):
        if self.closed:
            return
        for value in self.arrays.values():
            # This is disposable replay, not a resume checkpoint. Forcing a
            # synchronous write before deleting it would add needless I/O.
            value._mmap.close()
        # Only delete the exact files created by this object, never a tree.
        for path in self.files:
            if path.is_file():
                path.unlink()
        if self.directory.is_dir() and not any(self.directory.iterdir()):
            self.directory.rmdir()
        self.closed = True
