"""Local Trackio integration for Lightning trainers."""

import os
from argparse import Namespace

from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities.rank_zero import rank_zero_only


class TrackioLogger(Logger):
    """Log scalar metrics and config locally; launch the dashboard separately.

    Trackio uses TRACKIO_DIR (or its standard user cache) for SQLite storage.
    A stable run name and resume='allow' keep resumed sessions on one curve.
    """

    def __init__(self, project, name, resume='allow'):
        super().__init__()
        self._project = project
        self._name = name
        self._resume = resume
        self._experiment = None
        self._config = {}

    @property
    def name(self):
        return self._project

    @property
    def version(self):
        return self._name

    @property
    def experiment(self):
        if self._experiment is None:
            # These environment variables otherwise override space_id=None.
            if any(
                os.environ.get(key)
                for key in (
                    'TRACKIO_SPACE_ID',
                    'TRACKIO_SERVER_URL',
                )
            ):
                raise ValueError(
                    'Local Trackio requires TRACKIO_SPACE_ID and '
                    'TRACKIO_SERVER_URL to be unset.'
                )
            import trackio

            self._experiment = trackio.init(
                project=self._project,
                name=self._name,
                resume=self._resume,
                config=self._config,
                space_id=None,
                server_url=None,
                embed=False,
            )
        return self._experiment

    @rank_zero_only
    def log_hyperparams(self, params):
        if isinstance(params, Namespace):
            params = vars(params)
        self._config.update(dict(params))
        if self._experiment is not None:
            self._experiment.config.update(self._config)

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        values = {
            key: value.item() if hasattr(value, 'item') else value
            for key, value in metrics.items()
        }
        self.experiment.log(values, step=step)

    @rank_zero_only
    def finalize(self, status):
        if self._experiment is not None:
            import trackio

            trackio.finish()
            self._experiment = None
