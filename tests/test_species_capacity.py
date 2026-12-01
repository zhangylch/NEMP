from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import jax
import jax.numpy
import numpy as np


def _production_loader(species):
    # Only replace file reading and the unused compiled neighbor dependency.
    # All padding, dataset statistics and capacity calculations run in Dataloader.
    root = Path(__file__).resolve().parents[1]
    reader = types.ModuleType('dataloader.read_xyz')
    reader.read_xyz = lambda *args, **kwargs: (
        [np.zeros((3, len(numbers))) for numbers in species],
        [np.eye(3) for _ in species],
        [np.zeros(3, dtype=np.int32) for _ in species],
        species,
        [len(numbers) for numbers in species],
        np.zeros(len(species)),
        None,
        None,
    )
    loader_package = types.ModuleType('dataloader')
    loader_package.__path__ = [str(root / 'dataloader')]
    loader_package.read_xyz = reader
    neighbor = types.ModuleType('fortran.getneigh')
    fortran_package = types.ModuleType('fortran')
    fortran_package.__path__ = []
    fortran_package.getneigh = neighbor
    spec = importlib.util.spec_from_file_location(
        '_nemp_loader_capacity_test', root / 'dataloader' / 'dataloader.py',
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        'dataloader': loader_package,
        'dataloader.read_xyz': reader,
        'fortran': fortran_package,
        'fortran.getneigh': neighbor,
        spec.name: module,
    }):
        spec.loader.exec_module(module)
    return module.Dataloader


class SpeciesCapacityTests(unittest.TestCase):
    def test_real_species_batch_capacity_and_global_limit(self):
        # Five elements overall, at most two in any structure. The first
        # (training) structure has only C; validation must also fit the capacity.
        species = [np.array(numbers) for numbers in (
            [6, 6, 6], [8], [14, 16], [20, 20],
        )]
        loader_class = _production_loader(species)
        for batchsize, eval_mode, expected in ((1, False, 2), (2, False, 4), (3, False, 5), (2, True, 4)):
            with self.subTest(batchsize=batchsize, eval_mode=eval_mode):
                with redirect_stdout(io.StringIO()):
                    loader = loader_class(
                        maxneigh_per_node=1, batchsize=batchsize,
                        local_size=3, ncyc=4, force_table=False,
                        stress_table=False, ene_shift=False, ntrain=1,
                        Fshuffle=False, eval_mode=eval_mode,
                        node_cap=2.0, edge_cap=0.5,
                    )
                self.assertEqual(loader.species_capacity, expected)
                self.assertIsInstance(loader.species_capacity, int)
                self.assertEqual(loader.nspec, 5)
                self.assertEqual(loader.nval, 3)
                np.testing.assert_array_equal(loader.reduce_spec, [6, 8, 14, 16, 20])
                # O has one real atom; its padded row must not add an element,
                # including the array's initial fill value of atomic number 1.
                self.assertEqual(loader.numatoms[1], 1)
                np.testing.assert_array_equal(loader.species[1], [8, 8, 8])
                self.assertNotIn(1, loader.reduce_spec)


if __name__ == '__main__':
    unittest.main()
