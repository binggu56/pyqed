import numpy as np
import pytest
import weakref

from pyqed.mps.nonabelian.sparse_boundary import SparseBoundary


def test_sparse_boundary_does_not_retain_itself_through_metadata():
    from pyqed.mps.su2 import SpinChargeSector, SU2Irrep
    q = SpinChargeSector(0, SU2Irrep(0))
    boundary = SparseBoundary({(q, q, 0): np.ones((1, 2, 2))}, side='right', bond=1)
    boundary.array(0)
    assert boundary.table.stats['block_pool']['stored_bytes'] == boundary.nbytes
    reference = weakref.ref(boundary)
    del boundary
    assert reference() is None


def test_boundary_decode_writes_directly_to_final_storage(monkeypatch):
    from scipy.sparse import csr_matrix
    from pyqed.mps.su2 import SpinChargeSector, SU2Irrep
    q = SpinChargeSector(0, SU2Irrep(0))
    parts = [np.eye(4, dtype=np.float32), 2*np.eye(4, dtype=np.float64)]
    boundary = SparseBoundary({(q, q, 0): parts}, side='right', bond=1,
                              decode_bytes=0)
    original = csr_matrix.toarray
    outputs = []

    def direct(self, order=None, out=None):
        assert out is not None
        outputs.append(out)
        return original(self, order=order, out=out)

    monkeypatch.setattr(csr_matrix, 'toarray', direct)
    actual = boundary.array(0)
    np.testing.assert_array_equal(actual, np.stack(parts))
    assert actual.dtype == np.float64
    assert all(np.shares_memory(view, actual) for view in outputs)
    assert boundary.stats['decoded_bytes'] == 0




def test_disk_block_views_survive_later_reads_and_detect_truncation(tmp_path):
    from scipy.sparse import bsr_matrix
    from pyqed.mps.nonabelian.sparse_boundary import _DiskBlocks
    blocks = _DiskBlocks(tmp_path, 2**20)
    try:
        first = (bsr_matrix(np.eye(4), blocksize=(2, 2)),
                 bsr_matrix(np.zeros((4, 4)), blocksize=(1, 1)))
        blocks['a'] = first
        saved = blocks['a']
        blocks['b'] = (bsr_matrix(np.ones((4, 4)), blocksize=(2, 2)),)
        np.testing.assert_array_equal(blocks['b'][0].toarray(), np.ones((4, 4)))
        for actual, expected in zip(saved, first):
            np.testing.assert_array_equal(actual.toarray(), expected.toarray())
        blocks.file.truncate(blocks.disk_bytes-1)
        with pytest.raises(OSError, match='Incomplete sparse boundary'):
            blocks['b']
    finally:
        blocks.file.close()


@pytest.mark.parametrize('disk', [False, True])
def test_sparse_support_keeps_tiny_values_and_excludes_explicit_zeros(tmp_path, disk):
    from scipy.sparse import bsr_matrix
    from pyqed.mps.su2 import SpinChargeSector, SU2Irrep
    from pyqed.mps.nonabelian.sparse_boundary import _DiskBlocks
    q = SpinChargeSector(0, SU2Irrep(0))
    blocks = _DiskBlocks(tmp_path, 2**20) if disk else {}
    for channel, value in enumerate([0., 1e-200]):
        part = bsr_matrix((np.full((1, 1, 1), value), np.array([0]), np.array([0, 1])), shape=(1, 1))
        blocks[q, q, channel] = (part,)
    boundary = SparseBoundary(blocks, side='right', bond=1)
    for index, (_, _, channel) in enumerate(boundary.keys):
        assert boundary.has_nonzero(index) == bool(channel)
    assert boundary.stats['decoded_bytes'] == 0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_disk_component_descriptors_preserve_shapes_and_dtypes(dtype, tmp_path):
    from scipy.sparse import bsr_matrix
    from pyqed.mps.nonabelian.sparse_boundary import _DiskBlocks
    blocks = _DiskBlocks(tmp_path, 2**20)
    try:
        parts = [bsr_matrix(np.arange(16, dtype=dtype).reshape(4, 4), blocksize=(2, 2)),
                 bsr_matrix((4, 4), dtype=dtype, blocksize=(1, 1))]
        parts[0].indices = parts[0].indices.astype(np.int64)
        parts[0].indptr = parts[0].indptr.astype(np.int64)
        blocks['mixed'] = parts
        for actual, expected in zip(blocks['mixed'], parts):
            assert actual.data.dtype == expected.data.dtype
            assert actual.blocksize == expected.blocksize
            np.testing.assert_array_equal(actual.toarray(), expected.toarray())
    finally:
        blocks.file.close()
