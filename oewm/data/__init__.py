from .collector import ExplorationCollector

__all__ = ["ExplorationCollector", "TrajectoryDataset", "split_files"]


def __getattr__(name):  # lazy: dataset needs torch, the collector does not
    if name in ("TrajectoryDataset", "split_files"):
        from . import dataset

        return getattr(dataset, name)
    raise AttributeError(name)
