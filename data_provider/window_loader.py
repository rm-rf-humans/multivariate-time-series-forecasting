import os

import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


class Dataset_WindowNPZ(Dataset):
    """Loads pre-windowed forecasting splits stored in a single NPZ file.

    Expected keys:
      - x_train, y_train
      - x_val, y_val
      - x_test, y_test

    Optional keys:
      - x_mark_train, y_mark_train, ... for val/test
      - feature_names
    """

    def __init__(
        self,
        root_path,
        flag='train',
        size=None,
        features='M',
        data_path='windows.npz',
        target='OT',
        scale=True,
        timeenc=0,
        freq='h',
    ):
        del features, target, timeenc, freq
        if size is None:
            raise ValueError('Dataset_WindowNPZ requires explicit size=[seq_len, label_len, pred_len].')

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]
        self.flag = flag
        self.scale = scale
        self.root_path = root_path
        self.data_path = data_path

        self._read_data()

    def _read_data(self):
        split_key = {'train': 'train', 'val': 'val', 'test': 'test'}[self.flag]
        archive_path = os.path.join(self.root_path, self.data_path)
        blob = np.load(archive_path, allow_pickle=True)

        x_train = blob['x_train'].astype(np.float32)
        y_train = blob['y_train'].astype(np.float32)
        self.data_x = blob[f'x_{split_key}'].astype(np.float32)
        self.data_y = blob[f'y_{split_key}'].astype(np.float32)

        if self.data_x.ndim != 3 or self.data_y.ndim != 3:
            raise ValueError('Window NPZ arrays must have shape [num_windows, length, num_features].')
        if self.data_x.shape[1] != self.seq_len:
            raise ValueError(
                f'x_{split_key} has seq_len={self.data_x.shape[1]}, expected {self.seq_len}.'
            )
        expected_y_len = self.label_len + self.pred_len
        if self.data_y.shape[1] != expected_y_len:
            raise ValueError(
                f'y_{split_key} has length={self.data_y.shape[1]}, expected {expected_y_len}.'
            )

        self.feature_names = list(blob['feature_names']) if 'feature_names' in blob else None

        if self.scale:
            self.scaler = StandardScaler()
            self.scaler.fit(x_train.reshape(-1, x_train.shape[-1]))
            self.data_x = self.scaler.transform(self.data_x.reshape(-1, self.data_x.shape[-1])).reshape(self.data_x.shape)
            self.data_y = self.scaler.transform(self.data_y.reshape(-1, self.data_y.shape[-1])).reshape(self.data_y.shape)
        else:
            self.scaler = None

        self.data_x_mark = self._load_marks(blob, split_key, prefix='x_mark', length=self.seq_len, count=len(self.data_x))
        self.data_y_mark = self._load_marks(
            blob,
            split_key,
            prefix='y_mark',
            length=self.label_len + self.pred_len,
            count=len(self.data_y),
        )

    @staticmethod
    def _load_marks(blob, split_key, prefix, length, count):
        key = f'{prefix}_{split_key}'
        if key in blob:
            return blob[key].astype(np.float32)
        return np.zeros((count, length, 0), dtype=np.float32)

    def __getitem__(self, index):
        return (
            self.data_x[index],
            self.data_y[index],
            self.data_x_mark[index],
            self.data_y_mark[index],
        )

    def __len__(self):
        return len(self.data_x)

    def inverse_transform(self, data):
        if self.scaler is None:
            return data
        original_shape = data.shape
        restored = self.scaler.inverse_transform(data.reshape(-1, original_shape[-1]))
        return restored.reshape(original_shape)
