import unittest
import tempfile
from dataclasses import asdict, replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from src.data_config import ModelConfig, checkpoint_config
from src.save_checkpoint import save_checkpoint, restore_checkpoint
from train_model.MPNN import MPNN


def _config(kernel_size=3, layers=2, nwave=2, rmaxl=2, prmaxl=1, loops=1):
    config = ModelConfig(
        nspec=1, emb_nl=[0, 4, 1, False], MP_nl=[0, 4, 1, True],
        radial_nl=[0, 4, 1, True], out_nl=[0, 4, 1, True],
        reduce_spec=jnp.array([1.0]), com_spec=jnp.array([[1.0, 1.0]]),
        initbias_neigh=jnp.array([0.5, 1.5], dtype=jnp.float32),
        nwave=nwave, nemb=2, nradial=2, rmaxl=rmaxl, prmaxl=prmaxl,
        MP_loop=loops, pn=2, cst=1.0, use_norm=True,
        coeff_conv_kernel_size=kernel_size, coeff_conv_layers=layers,
    )
    return config.with_species([1, 8])


def _inputs():
    cart = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.2, -0.1]], dtype=jnp.float32)
    cell = jnp.eye(3, dtype=jnp.float32)[None] * 8.0
    return (
        cart, cell, jnp.zeros_like(cell),
        jnp.array([[0, 1], [1, 0]], dtype=jnp.int32),
        jnp.zeros(2, dtype=jnp.int32), jnp.zeros((3, 2), dtype=jnp.float32),
        jnp.ones(2, dtype=jnp.float32), jnp.array([1, 8], dtype=jnp.int32),
    )


def _numpy_valid_convolution(base, filters):
    # Independent scalar cross-correlations; no grouped-convolution layout.
    filters = np.asarray(filters)
    outputs = []
    layers, size = filters.shape[-3:-1]
    for sequence in filters.reshape(-1, layers, size, size):
        current = np.asarray(base)
        for layer, kernel in enumerate(sequence):
            kernel = kernel / size
            height, width = current.shape
            result = np.zeros((height-size+1, width-size+1), dtype=current.dtype)
            for i in range(size):
                for j in range(size):
                    result += current[i:i+height-size+1, j:j+width-size+1] * kernel[i, j]
            current = result if layer == layers-1 else result * np.exp(-np.logaddexp(0.0, -result))
        outputs.append(current)
    return np.stack(outputs).reshape(filters.shape[:2] + outputs[0].shape)


def _assert_nonzero_finite(tree):
    leaves = jax.tree.leaves(tree)
    assert leaves
    for value in leaves:
        assert bool(jnp.all(jnp.isfinite(value)))
    assert sum(float(jnp.sum(jnp.abs(value))) for value in leaves) > 0.0


class ConditionalCoefficientTests(unittest.TestCase):
    def tearDown(self):
        jax.clear_caches()

    def test_kernel_validation_and_checkpoint_mismatch(self):
        config = _config()
        for name in ('coeff_conv_kernel_size', 'coeff_conv_layers'):
            for value in (0, -1, True, 2.5, None):
                with self.subTest(field=name, value=value):
                    with self.assertRaises(ValueError):
                        replace(config, **{name: value})
        for value in (0, -1, True, 2.5):
            with self.subTest(species_capacity=value):
                with self.assertRaises(ValueError):
                    replace(config, species_capacity=value)
        saved = asdict(config)
        for kernel_size, layers in ((2, 2), (3, 3)):
            with self.subTest(kernel_size=kernel_size, layers=layers):
                with self.assertRaises(ValueError):
                    checkpoint_config(saved, SimpleNamespace(coeff_conv_kernel_size=kernel_size, coeff_conv_layers=layers))
        compatible = checkpoint_config(saved, SimpleNamespace(coeff_conv_kernel_size=3, coeff_conv_layers=2))
        loaded = ModelConfig(**compatible)
        self.assertEqual((loaded.coeff_conv_kernel_size, loaded.coeff_conv_layers), (3, 2))

    def test_independent_kernel_network(self):
        config = replace(_config(), Conv_nl=[2, 7, 1, False])
        model = MPNN(config, rngs=nnx.Rngs(11))
        self.assertEqual(len(model.coeff_kernel_nn.blocks), 2)
        self.assertEqual(model.coeff_kernel_nn.features, 7)
        self.assertEqual(model.scale_nn.features, config.emb_nl[1])
        self.assertEqual(ModelConfig(**asdict(config)).Conv_nl, config.Conv_nl)
        linear = replace(config, Conv_nl=[0, 7, 0, True])
        self.assertTrue(MPNN(linear, rngs=nnx.Rngs(11)).coeff_kernel_nn.use_linear)
        with self.assertRaisesRegex(ValueError, "Conv_nl"):
            checkpoint_config(asdict(config), linear)

    def test_species_conditioning_and_state_reuse(self):
        config = _config()
        model = MPNN(config, rngs=nnx.Rngs(11))
        _, params = nnx.split(model, nnx.Param)
        with tempfile.TemporaryDirectory() as directory:
            save_checkpoint(3, params, params, None, config, directory)
            restored = restore_checkpoint(directory, jax.local_devices())
        params, config = restored[1], ModelConfig(**restored[4])
        # Rebuild the original (Zi, Zj) pair table without changing weights.
        other_config = config.with_species([8, 6, 1, 8])
        np.testing.assert_array_equal(other_config.reduce_spec, [1, 6, 8])
        np.testing.assert_array_equal(other_config.spec_indices, [2, 1, 0, 2])
        self.assertEqual(other_config.species_capacity, 3)
        np.testing.assert_array_equal(other_config.com_spec, [
            [zi, zj] for zi in (1, 6, 8) for zj in (1, 6, 8)
        ])
        other = MPNN(other_config, rngs=nnx.Rngs(12))
        graphdef, other_params = nnx.split(other, nnx.Param)
        self.assertEqual(jax.tree.structure(params), jax.tree.structure(other_params))
        self.assertEqual([x.shape for x in jax.tree.leaves(params)], [x.shape for x in jax.tree.leaves(other_params)])
        other = nnx.merge(graphdef, params)
        original_coeff = model.generate_coefficients(config.reduce_spec)
        other_coeff = other.generate_coefficients(other_config.reduce_spec)
        self.assertFalse(np.allclose(original_coeff['spec_coeff'][0], original_coeff['spec_coeff'][1], atol=0.0, rtol=1e-5))
        for name, value in original_coeff.items():
            species_axis = 0 if name in ('scale', 'spec_coeff') else 2
            np.testing.assert_allclose(
                jnp.take(other_coeff[name], jnp.array([0, 2]), axis=species_axis),
                value, atol=2e-5, rtol=2e-5,
            )
        args = _inputs()
        np.testing.assert_allclose(other(*args)[0], model(*args)[0], atol=2e-4, rtol=2e-4)
        old_force = jax.grad(lambda cart: model(cart, *args[1:])[0])(args[0])
        new_force = jax.grad(lambda cart: other(cart, *args[1:])[0])(args[0])
        np.testing.assert_allclose(new_force, old_force, atol=3e-4, rtol=3e-4)
        new_args = args[:-1] + (jnp.array([6, 8], dtype=jnp.int32),)
        self.assertTrue(bool(jnp.isfinite(other(*new_args)[0])))

    def test_fixed_species_capacity_for_mixed_graphs_and_padding(self):
        from inference_model.MPNN import MPNN as InferenceMPNN

        config = _config(kernel_size=2, layers=1)
        self.assertEqual(config.species_capacity, 2)
        model = MPNN(config, rngs=nnx.Rngs(17))
        _, params = nnx.split(model, nnx.Param)
        cart = jnp.array([
            [0.0, 0.0, 0.0], [1.0, 0.2, -0.1],
            [0.0, 0.0, 0.0], [1.1, -0.1, 0.2], [0.0, 0.0, 0.0],
        ], dtype=jnp.float32)
        cell = jnp.tile(jnp.eye(3, dtype=jnp.float32)[None] * 8.0, (2, 1, 1))
        inputs = (
            cart, cell, jnp.zeros_like(cell),
            jnp.array([[0, 1, 2, 3, 4], [1, 0, 3, 2, 4]], dtype=jnp.int32),
            jnp.array([0, 0, 1, 1, 1], dtype=jnp.int32),
            jnp.zeros((3, 5), dtype=jnp.float32),
            jnp.array([1, 1, 1, 1, 0], dtype=jnp.float32),
        )
        predict = jax.jit(lambda *args: model.apply(params, *args))
        # Each graph has one element, while their union needs two slots. The
        # padding element would displace Z=8 if it participated in unique().
        for numbers in ([1, 1, 8, 8, 6], [6, 6, 8, 8, 1]):
            with self.subTest(species=numbers):
                species = jnp.array(numbers, dtype=jnp.int32)
                total, graph_energy = predict(*inputs, species)
                expected = []
                for graph in range(2):
                    node_slice = slice(2*graph, 2*graph+2)
                    reference = InferenceMPNN(config, species[node_slice])
                    np.testing.assert_array_equal(
                        reference.config.reduce_spec[reference.config.spec_indices],
                        species[node_slice],
                    )
                    expected.append(reference.apply(
                        params, cart[node_slice], cell[graph], jnp.zeros((3, 3), dtype=jnp.float32),
                        jnp.array([[0, 1], [1, 0]], dtype=jnp.int32),
                        jnp.zeros((2, 3), dtype=jnp.float32), jnp.ones(2, dtype=jnp.float32),
                    ))
                expected = jnp.stack(expected)
                np.testing.assert_allclose(graph_energy, expected, atol=2e-6, rtol=3e-5)
                np.testing.assert_allclose(total, jnp.sum(expected), atol=2e-6, rtol=3e-5)
                _, changed_padding = predict(*inputs, species.at[-1].set(118))
                np.testing.assert_array_equal(changed_padding, graph_energy)
        # Reuse the same compiled shapes for a completely unused batch.
        empty_inputs = (
            jnp.zeros_like(cart), cell, jnp.zeros_like(cell),
            jnp.full((2, 5), 4, dtype=jnp.int32),
            jnp.ones(5, dtype=jnp.int32), inputs[5], jnp.zeros(5, dtype=jnp.float32),
            jnp.array([118, 6, 8, 1, 0], dtype=jnp.int32),
        )
        total, graph_energy = predict(*empty_inputs)
        np.testing.assert_array_equal(total, 0.0)
        np.testing.assert_array_equal(graph_energy, np.zeros(2))

    def test_shared_base_convolution_and_independent_filters(self):
        for kernel_size, layers in ((3, 2), (2, 3), (2, 1)):
            with self.subTest(kernel_size=kernel_size, layers=layers):
                config = _config(kernel_size=kernel_size, layers=layers, loops=2)
                model = MPNN(config, rngs=nnx.Rngs(1))
                size = config.nwave + layers * (kernel_size-1)
                self.assertEqual(model.coeff_base.shape, (size, size))
                ncoeff = 1 + config.MP_loop * (2 + config.num_cg)
                self.assertEqual(model.coeff_emb.shape, (ncoeff, config.nemb))
                inputs = jnp.zeros((2, ncoeff, 2 * config.nemb))
                self.assertEqual(model.coeff_kernel_nn(inputs).shape, (2, ncoeff, layers * kernel_size**2))
                base = jax.random.normal(jax.random.key(2), (size, size)) * 0.2
                filters = jax.random.normal(jax.random.key(3), (2, 3, layers, kernel_size, kernel_size)) * 0.3
                actual = model.convolve_coefficients(base, filters)
                expected = _numpy_valid_convolution(base, filters)
                self.assertEqual(actual.shape, (2, 3, config.nwave, config.nwave))
                np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
                self.assertLess(float(jnp.min(actual)), 0.0)
                # One species/parameter filter must never affect other groups.
                perturbed = model.convolve_coefficients(base, filters.at[1, 2].add(0.4))
                mask = np.ones((2, 3), dtype=bool)
                mask[1, 2] = False
                np.testing.assert_array_equal(perturbed[mask], actual[mask])
                self.assertGreater(float(jnp.max(jnp.abs(perturbed[1, 2] - actual[1, 2]))), 0.0)
                grads = jax.grad(lambda f: jnp.sum(model.convolve_coefficients(base, f)[1, 2]**2))(filters)
                np.testing.assert_array_equal(grads[mask], np.zeros_like(grads[mask]))
                _assert_nonzero_finite(grads[1, 2])

    def test_kernel_output_size_and_coefficient_slot_order(self):
        small = MPNN(_config(), rngs=nnx.Rngs(4))
        wide = MPNN(_config(nwave=4), rngs=nnx.Rngs(4))
        self.assertEqual(
            [x.shape for x in jax.tree.leaves(nnx.state(small.coeff_kernel_nn, nnx.Param))],
            [x.shape for x in jax.tree.leaves(nnx.state(wide.coeff_kernel_nn, nnx.Param))],
        )
        model = MPNN(_config(nwave=3, rmaxl=3, prmaxl=2, loops=2), rngs=nnx.Rngs(4))
        config = model.config
        ncoeff = 1 + config.MP_loop * (2 + config.num_cg)
        self.assertNotEqual(small.coeff_emb.shape[0], ncoeff)
        # MP/CG slots grow the embedding table, never the shared filter network.
        self.assertEqual(
            [x.shape for x in jax.tree.leaves(nnx.state(small.coeff_kernel_nn, nnx.Param))],
            [x.shape for x in jax.tree.leaves(nnx.state(model.coeff_kernel_nn, nnx.Param))],
        )
        self.assertEqual(model.coeff_emb.shape, (ncoeff, config.nemb))
        kernel_size, layers = config.coeff_conv_kernel_size, config.coeff_conv_layers
        nkernel = layers * kernel_size**2
        embedding = model.speccoeffnn(config.reduce_spec[:, None])
        kernel_inputs = jnp.concatenate((
            jnp.broadcast_to(model.coeff_emb[None], (2, ncoeff, config.nemb)),
            jnp.broadcast_to(embedding[:, None], (2, ncoeff, config.nemb)),
        ), axis=-1)
        flat_filters = model.coeff_kernel_nn(kernel_inputs)
        self.assertEqual(flat_filters.shape, (2, ncoeff, nkernel))
        filters = flat_filters.reshape(2, ncoeff, layers, kernel_size, kernel_size)
        expected = _numpy_valid_convolution(model.coeff_base[...], filters)
        coeff = model.generate_coefficients(config.reduce_spec)
        self.assertEqual(set(coeff), {'scale', 'spec_coeff', 'contract_coeff', 'l_coeff'})
        self.assertEqual(coeff['scale'].shape, (2, 2))
        self.assertEqual(coeff['spec_coeff'].shape, (2, 3, 3))
        self.assertEqual(coeff['contract_coeff'].shape, (2, 2, 2, 3, 3))
        self.assertEqual(coeff['l_coeff'].shape, (2, config.num_cg, 2, 3, 3))
        np.testing.assert_allclose(coeff['spec_coeff'], expected[:, 0], atol=2e-5, rtol=2e-5)
        for loop in range(config.MP_loop):
            for kind in range(2):
                np.testing.assert_allclose(coeff['contract_coeff'][loop, kind], expected[:, 1 + 2*loop + kind], atol=2e-5, rtol=2e-5)
            for path in range(config.num_cg):
                slot = 1 + 2*config.MP_loop + loop*config.num_cg + path
                np.testing.assert_allclose(coeff['l_coeff'][loop, path], expected[:, slot], atol=2e-5, rtol=2e-5)
        params = nnx.state(model, nnx.Param)
        self.assertEqual(nnx.to_pure_dict(params)['coeff_base'].shape, (7, 7))
        self.assertNotIn('spec_coeff', params)
        self.assertNotIn('contract_coeff', params)
        self.assertNotIn('l_coeff', params)
        # Every matrix slot has a differentiable kernel, including all MP/CG paths.
        grads = jax.grad(lambda f: jnp.sum(model.convolve_coefficients(model.coeff_base[...], f)**2))(filters)
        self.assertTrue(bool(jnp.all(jnp.sum(jnp.abs(grads), axis=(-3, -2, -1)) > 0)))
        # A target embedding belongs to one MP/CG slot and is shared by elements.
        loop, path = 1, config.num_cg - 1
        slot = 1 + 2*config.MP_loop + loop*config.num_cg + path
        model.coeff_emb = nnx.Param(model.coeff_emb[...].at[slot].add(jnp.array([0.7, -0.4])))
        changed = model.generate_coefficients(config.reduce_spec)
        for name in ('scale', 'spec_coeff', 'contract_coeff'):
            np.testing.assert_array_equal(changed[name], coeff[name])
        mask = np.ones(coeff['l_coeff'].shape[:3], dtype=bool)
        mask[loop, path] = False
        np.testing.assert_array_equal(changed['l_coeff'][mask], coeff['l_coeff'][mask])
        for species in range(config.nspec):
            difference = changed['l_coeff'][loop, path, species] - coeff['l_coeff'][loop, path, species]
            self.assertGreater(float(jnp.max(jnp.abs(difference))), 0.0)

    def test_gradients_reach_shared_base_and_conditioning_networks(self):
        model = MPNN(_config(), rngs=nnx.Rngs(9))
        graphdef, params = nnx.split(model, nnx.Param)

        def loss(p):
            coefficients = nnx.merge(graphdef, p).generate_coefficients(model.config.reduce_spec)
            return sum(jnp.mean(value*value) for value in coefficients.values())

        grads = jax.grad(loss)(params)
        for name in ('coeff_base', 'coeff_emb', 'speccoeffnn', 'scale_nn', 'coeff_kernel_nn'):
            with self.subTest(parameter=name):
                _assert_nonzero_finite(grads[name])
        embedding_grads = nnx.to_pure_dict(grads)['coeff_emb']
        self.assertEqual(embedding_grads.shape, model.coeff_emb.shape)
        self.assertTrue(bool(jnp.all(jnp.sum(jnp.abs(embedding_grads), axis=-1) > 0)))

    def test_force_training_second_derivatives_and_stress(self):
        model = MPNN(_config(kernel_size=2, layers=2), rngs=nnx.Rngs(7))
        _, params = nnx.split(model, nnx.Param)
        args = _inputs()

        def force_loss(p):
            force = -jax.grad(lambda cart: model.apply(p, cart, *args[1:])[0])(args[0])
            target = jnp.array([[0.1, -0.2, 0.05], [-0.1, 0.2, -0.05]])
            return jnp.mean(jnp.square(force-target))

        value, grads = jax.jit(jax.value_and_grad(force_loss))(params)
        self.assertTrue(bool(jnp.isfinite(value)))
        for leaf in jax.tree.leaves(grads):
            self.assertTrue(bool(jnp.all(jnp.isfinite(leaf))))
        _assert_nonzero_finite(grads['coeff_base'])
        _assert_nonzero_finite(grads['coeff_emb'])
        _assert_nonzero_finite(grads['coeff_kernel_nn'])
        stress_grad = jax.grad(lambda strain: model.apply(params, args[0], args[1], strain, *args[3:])[0])(args[2])
        self.assertEqual(stress_grad.shape, args[2].shape)
        self.assertTrue(bool(jnp.all(jnp.isfinite(stress_grad))))


if __name__ == '__main__':
    unittest.main()
