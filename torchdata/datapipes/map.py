from torch.utils.data.datapipes.datapipe import MapDataPipe as _MapDataPipe


def _map_to_iter_datapipe(self):
    from torchdata.datapipes.iter import IterableWrapper
    return IterableWrapper(self)


class MapDataPipe(_MapDataPipe):
    def to_iter_datapipe(self):
        from torchdata.datapipes.iter import IterableWrapper
        return IterableWrapper(self)
