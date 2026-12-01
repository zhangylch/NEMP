import importlib.util
import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import types
import unittest

import ase.calculators
from ase import Atoms
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from ASE.nemp.MPNN import MPNN
from ASE.nemp.data_config import ModelConfig
from src.save_checkpoint import save_checkpoint


@contextmanager
def _calculator_module():
    # Load the repository's deployment layout without modifying installed ASE.
    root = Path(__file__).resolve().parents[1]
    prefix = 'ase.calculators.nemp'
    module_name = '_nemp_species_test_calculator'
    saved_modules = {
        name: module for name, module in sys.modules.copy().items()
        if name == prefix or name.startswith(prefix + '.') or name == module_name
    }
    missing = object()
    saved_package = getattr(ase.calculators, 'nemp', missing)
    try:
        for name in saved_modules:
            sys.modules.pop(name)
        package = types.ModuleType(prefix)
        package.__package__ = prefix
        package.__path__ = [str(root / 'ASE' / 'nemp')]
        sys.modules[prefix] = package
        ase.calculators.nemp = package
        spec = importlib.util.spec_from_file_location(module_name, root / 'ASE' / 'NEMP.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        for name in list(sys.modules):
            if name == prefix or name.startswith(prefix + '.') or name == module_name:
                sys.modules.pop(name)
        sys.modules.update(saved_modules)
        if saved_package is missing:
            delattr(ase.calculators, 'nemp')
        else:
            ase.calculators.nemp = saved_package


class _TwoAtomNeighbors:
    def __init__(self):
        self.calls = 0

    def init_neigh(self, cutoff, skin_cutoff, cell, pbc, capacity):
        pass

    def get_neigh(self, cart, capacity):
        self.calls += 1
        assert cart.shape == (3, 2)
        neighbors = np.ones((2, int(capacity)), dtype=np.int32)
        neighbors[:, :2] = [[0, 1], [1, 0]]
        shifts = np.zeros((3, int(capacity)), dtype=np.float32)
        return cart.copy(), neighbors, shifts, 2


class ASESpeciesTests(unittest.TestCase):
    def test_checkpoint_species_change_and_reordering(self):
        dtype = jnp.float32
        config = ModelConfig(
            nspec=1,
            emb_nl=[0, 4, 1, False],
            MP_nl=[0, 4, 1, True],
            radial_nl=[0, 4, 1, True],
            out_nl=[0, 4, 1, True],
            reduce_spec=jnp.array([1], dtype=dtype),
            com_spec=jnp.array([[1, 1]], dtype=dtype),
            initbias_neigh=jnp.array([0.5, 1.5], dtype=dtype),
            cutoff=4.0, cst=1.0, nwave=2, nemb=2, nradial=2,
            rmaxl=2, prmaxl=2, MP_loop=1, pn=2,
            coeff_conv_kernel_size=2, coeff_conv_layers=1,
        )
        params = nnx.state(MPNN(config, [1, 1], rngs=nnx.Rngs(7)), nnx.Param)
        ema_params = nnx.state(MPNN(config, [1, 1], rngs=nnx.Rngs(11)), nnx.Param)
        atoms = Atoms(
            numbers=[1, 1], positions=[[0, 0, 0], [1.2, 0.1, -0.2]],
            cell=np.eye(3) * 8.0, pbc=False,
        )

        def direct_energy():
            model = MPNN(ModelConfig(**asdict(config)), atoms.numbers)
            return model.apply(
                ema_params,
                jnp.asarray(atoms.positions, dtype=dtype),
                jnp.asarray(atoms.cell.array, dtype=dtype),
                jnp.zeros((3, 3), dtype=dtype),
                jnp.array([[0, 1], [1, 0]], dtype=jnp.int32),
                jnp.zeros((2, 3), dtype=dtype),
                jnp.ones(2, dtype=dtype),
            )

        with tempfile.TemporaryDirectory() as directory, _calculator_module() as module:
            ckpath = str(Path(directory) / 'checkpoints')
            save_checkpoint(3, params, ema_params, (), config, ckpath)
            config_path = Path(directory) / 'full_config.json'
            config_path.write_text(json.dumps({
                'ckpath': ckpath, 'jnp_dtype': 'float32', 'cutoff': 4.0,
                'maxneigh_per_node': 2, 'initpot': 0.0,
                'coeff_conv_kernel_size': 2, 'coeff_conv_layers': 1,
            }))
            neighbors = _TwoAtomNeighbors()
            calculator = module.NEMP(
                getneigh=neighbors, initatoms=atoms, fconfig=str(config_path),
                skin_neigh=2, properties=['energy'],
            )
            atoms.calc = calculator
            loaded_params = calculator.params
            saved_leaves = [np.array(x, copy=True) for x in jax.tree.leaves(loaded_params)]
            for actual, expected in zip(saved_leaves, jax.tree.leaves(ema_params)):
                np.testing.assert_array_equal(actual, expected)

            initial_pes = calculator.pes
            for numbers in ([1, 1], [1, 8], [8, 1]):
                with self.subTest(numbers=numbers):
                    previous_pes = calculator.pes
                    previous_neighbor_calls = neighbors.calls
                    atoms.set_atomic_numbers(numbers)
                    energy = atoms.get_potential_energy()
                    self.assertTrue(np.isfinite(energy))
                    np.testing.assert_allclose(energy, direct_energy(), atol=2e-7, rtol=2e-5)
                    self.assertIs(calculator.params, loaded_params)
                    np.testing.assert_array_equal(calculator.species, numbers)
                    np.testing.assert_array_equal(calculator.config.reduce_spec, np.unique(numbers))
                    np.testing.assert_array_equal(calculator.config.spec_indices, np.unique(numbers, return_inverse=True)[1])
                    self.assertEqual(calculator.config.nspec, len(set(numbers)))
                    if numbers == [1, 8]:
                        self.assertIsNot(calculator.pes, initial_pes)
                    if numbers != [1, 1]:
                        self.assertEqual(neighbors.calls, previous_neighbor_calls)
                    if numbers == [8, 1]:
                        self.assertIsNot(calculator.pes, previous_pes)

            for actual, expected in zip(jax.tree.leaves(calculator.params), saved_leaves):
                np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
