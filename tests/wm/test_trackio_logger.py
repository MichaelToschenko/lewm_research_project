"""Lightning scalar logging persists across local Trackio resume."""

import uuid

import pytest
import torch


def test_local_trackio_fit_and_resume(tmp_path, monkeypatch):
    pl = pytest.importorskip('lightning')
    pytest.importorskip('trackio')
    from torch.utils.data import DataLoader, TensorDataset
    from trackio.sqlite_storage import SQLiteStorage

    from scripts.train.trackio_logger import TrackioLogger

    # Trackio reads its directory at import time. Patch its storage root here
    # rather than touching the user's real project database.
    monkeypatch.setattr('trackio.sqlite_storage.TRACKIO_DIR', tmp_path)
    monkeypatch.delenv('TRACKIO_SPACE_ID', raising=False)
    monkeypatch.delenv('TRACKIO_SERVER_URL', raising=False)
    project = f'test-{uuid.uuid4().hex}'

    class TinyModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(1, 1)
            self.save_hyperparameters({'test_parameter': 42})

        def training_step(self, batch, batch_idx):
            loss = self.linear(batch[0]).square().mean()
            self.log('train/loss', loss, on_step=True, on_epoch=False)
            return loss

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=0.01)

    loader = DataLoader(TensorDataset(torch.ones(8, 1)), batch_size=2)
    checkpoint = tmp_path / 'last.ckpt'
    for limit in [2, 4]:
        logger = TrackioLogger(project=project, name='resume-check')
        trainer = pl.Trainer(
            accelerator='cpu',
            max_steps=limit,
            logger=logger,
            log_every_n_steps=1,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(
            TinyModule(),
            train_dataloaders=loader,
            ckpt_path=checkpoint if limit == 4 else None,
        )
        trainer.save_checkpoint(checkpoint)
    assert SQLiteStorage.get_runs(project) == ['resume-check']
    logs = SQLiteStorage.get_logs(project, run='resume-check')
    assert {row['step'] for row in logs} == {0, 1, 2, 3}
    assert all('train/loss' in row for row in logs)
    config = SQLiteStorage.get_run_config(project, run='resume-check')
    assert config['test_parameter'] == 42
