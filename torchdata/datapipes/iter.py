from typing import Iterator
from torch.utils.data.datapipes.datapipe import IterDataPipe as _IterDataPipe


class IterDataPipe(_IterDataPipe):
    def zip(self, *datapipes):
        """Zip with other datapipes, stopping at shortest (Zipper behavior)."""
        return Zipper(self, *datapipes)


class Concater(IterDataPipe):
    """Concatenate multiple iterable datapipes in order."""

    def __init__(self, *datapipes: IterDataPipe):
        super().__init__()
        self.datapipes = datapipes

    def __iter__(self) -> Iterator:
        for datapipe in self.datapipes:
            yield from datapipe


class Zipper(IterDataPipe):
    """Zip multiple datapipes, stopping when the shortest one is exhausted."""

    def __init__(self, *datapipes: IterDataPipe):
        super().__init__()
        self.datapipes = datapipes

    def __iter__(self) -> Iterator[tuple]:
        iterators = [iter(dp) for dp in self.datapipes]
        while True:
            batch = []
            try:
                for iterator in iterators:
                    batch.append(next(iterator))
            except StopIteration:
                return
            yield tuple(batch)


class ZipperLongest(IterDataPipe):
    """Zip multiple datapipes, filling shorter ones with fill_value until all are exhausted."""

    def __init__(self, *datapipes: IterDataPipe, fill_value=None):
        super().__init__()
        self.datapipes = datapipes
        self.fill_value = fill_value

    def __iter__(self) -> Iterator[tuple]:
        iterators = [iter(dp) for dp in self.datapipes]
        sentinel = object()
        while True:
            result = []
            exhausted_count = 0
            for it in iterators:
                val = next(it, sentinel)
                if val is sentinel:
                    exhausted_count += 1
                    result.append(self.fill_value)
                else:
                    result.append(val)
            if exhausted_count == len(iterators):
                return
            yield tuple(result)


class IterableWrapper(IterDataPipe):
    """Wraps an iterable or indexable (MapDataPipe) as an IterDataPipe."""

    def __init__(self, dataset, deepcopy: bool = False):
        super().__init__()
        self.dataset = dataset
        self._deepcopy = deepcopy

    def _get_data_iterator(self):
        data = self.dataset
        if self._deepcopy:
            import copy
            try:
                data = copy.deepcopy(self.dataset)
            except TypeError:
                pass
        # MapDataPipe/Dataset: has __getitem__ + __len__, iterate by index
        if hasattr(data, '__getitem__') and hasattr(data, '__len__'):
            for i in range(len(data)):
                yield data[i]
        else:
            yield from data

    def __iter__(self):
        yield from self._get_data_iterator()

    def cycle(self, count=None):
        """Cycle through the data count times (or infinitely if count is None)."""
        if count is None:
            return _CycleIterDataPipe(self)
        else:
            return _CycleIterDataPipe(self, count=count)


class _CycleIterDataPipe(IterDataPipe):
    def __init__(self, source_dp: IterDataPipe, count: int = None):
        super().__init__()
        self.source_dp = source_dp
        self.count = count

    def __iter__(self):
        if self.count is None:
            while True:
                yield from self.source_dp
        else:
            for _ in range(self.count):
                yield from self.source_dp
