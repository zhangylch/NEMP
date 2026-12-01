import jax
import jax.numpy as jnp
import optax
import numpy as np
import unittest
import tempfile
from dataclasses import asdict
from flax import nnx

from train_model.MPNN import MPNN
from src.data_config import ModelConfig
from src.save_checkpoint import save_checkpoint, restore_checkpoint


def _minimal_config(MP_loop=1):
    dtype = jnp.float32
    return ModelConfig(
        nspec=1,
        emb_nl=[0, 4, 1, False],
        MP_nl=[0, 4, 1, True],
        radial_nl=[0, 4, 1, True],
        out_nl=[0, 4, 1, True],
        reduce_spec=jnp.array([1], dtype=dtype),
        com_spec=jnp.array([[1.0, 1.0]], dtype=dtype),
        initbias_neigh=jnp.array([0.5, 1.5], dtype=dtype),
        use_norm=False,
        use_bias=False,
        cutoff=4.0,
        cst=1.0,
        std=1.0,
        nwave=2,
        nemb=2,
        nradial=2,
        rmaxl=2,
        prmaxl=1,
        MP_loop=MP_loop,
        pn=2,
    )


def _check_nnx_mpnn_init_apply_and_grad():
    config = _minimal_config()
    model = MPNN(config, rngs=nnx.Rngs(0))

    cart = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float32)
    cell = jnp.eye(3, dtype=jnp.float32)[None, :, :] * 8.0
    disp_cell = jnp.zeros_like(cell)
    neighlist = jnp.array([[0, 1], [1, 0]])
    celllist = jnp.array([0, 0])
    shiftimage = jnp.zeros((3, 2), dtype=jnp.float32)
    center_factor = jnp.ones((2,), dtype=jnp.float32)
    species = jnp.array([1, 1])

    params = model.init(nnx.Rngs(0))
    total_energy, graph_energy = model.apply(
        params,
        cart,
        cell,
        disp_cell,
        neighlist,
        celllist,
        shiftimage,
        center_factor,
        species,
    )

    assert total_energy.shape == ()
    assert graph_energy.shape == (1,)
    assert jnp.isfinite(total_energy)

    grad_cart = jax.grad(lambda x: model.apply(
        params,
        x,
        cell,
        disp_cell,
        neighlist,
        celllist,
        shiftimage,
        center_factor,
        species,
    )[0])(cart)
    assert grad_cart.shape == cart.shape
    assert jnp.all(jnp.isfinite(grad_cart))

    def loss_fn(model_params):
        return model.apply(
            model_params,
            cart,
            cell,
            disp_cell,
            neighlist,
            celllist,
            shiftimage,
            center_factor,
            species,
        )[0]

    _, grads = jax.value_and_grad(loss_fn)(params)
    optimizer = optax.sgd(1e-3)
    opt_state = optimizer.init(params)
    updates, _ = optimizer.update(grads, opt_state, params)
    updated_params = optax.apply_updates(params, updates)
    assert type(updated_params) is type(params)
    for leaf in jax.tree.leaves(grads):
        assert jnp.all(jnp.isfinite(leaf))

    with tempfile.TemporaryDirectory() as directory:
        save_checkpoint(7, params, params, opt_state, config, directory)
        restored = restore_checkpoint(directory, jax.local_devices())
    step, loaded_params, loaded_ema, loaded_opt_state, loaded_config = restored
    assert step == 7
    assert jax.tree.structure(loaded_opt_state) == jax.tree.structure(opt_state)
    for actual, expected in zip(jax.tree.leaves(loaded_ema), jax.tree.leaves(params)):
        np.testing.assert_array_equal(actual, expected)
    loaded_model = MPNN(ModelConfig(**loaded_config), rngs=nnx.Rngs(0))
    loaded_energy = loaded_model.apply(
        loaded_params, cart, cell, disp_cell, neighlist, celllist,
        shiftimage, center_factor, species,
    )[0]
    np.testing.assert_allclose(loaded_energy, total_energy, atol=1e-6, rtol=1e-6)


def _check_nnx_mpnn_rotation_invariance():
    dtype = jnp.float32
    config = ModelConfig(
        nspec=1,
        emb_nl=[0, 4, 1, False],
        MP_nl=[0, 4, 1, True],
        radial_nl=[0, 4, 1, True],
        out_nl=[0, 4, 1, True],
        reduce_spec=jnp.array([1], dtype=dtype),
        com_spec=jnp.array([[1.0, 1.0]], dtype=dtype),
        initbias_neigh=jnp.array([0.5, 1.5], dtype=dtype),
        use_norm=False,
        use_bias=False,
        cutoff=6.0,
        cst=1.0,
        std=1.0,
        nwave=2,
        nemb=2,
        nradial=2,
        rmaxl=3,
        prmaxl=3,
        MP_loop=1,
        pn=2,
    )
    model = MPNN(config, rngs=nnx.Rngs(0))

    cart = jnp.array(
        [
            [-0.4, 0.1, 0.0],
            [0.8, -0.2, 0.3],
            [0.2, 0.9, -0.5],
        ],
        dtype=dtype,
    )
    cell = jnp.eye(3, dtype=dtype)[None, :, :] * 100.0
    disp_cell = jnp.zeros_like(cell)
    neighlist = jnp.array(
        [
            [0, 0, 1, 1, 2, 2],
            [1, 2, 0, 2, 0, 1],
        ],
        dtype=jnp.int32,
    )
    celllist = jnp.zeros((cart.shape[0],), dtype=jnp.int32)
    shiftimage = jnp.zeros((3, neighlist.shape[1]), dtype=dtype)
    center_factor = jnp.ones((cart.shape[0],), dtype=dtype)
    species = jnp.ones((cart.shape[0],), dtype=jnp.int32)

    angle = jnp.array(0.73, dtype=dtype)
    axis = jnp.array([0.2, -0.3, 0.7], dtype=dtype)
    axis = axis / jnp.linalg.norm(axis)
    kx = jnp.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=dtype,
    )
    rot = jnp.eye(3, dtype=dtype) + jnp.sin(angle) * kx + (1.0 - jnp.cos(angle)) * (kx @ kx)
    rotated_cart = cart @ rot.T

    params = model.init(nnx.Rngs(1))

    def energy_fn(x):
        return model.apply(
            params,
            x,
            cell,
            disp_cell,
            neighlist,
            celllist,
            shiftimage,
            center_factor,
            species,
        )[0]

    energy = energy_fn(cart)
    rotated_energy = energy_fn(rotated_cart)
    grad_cart = jax.grad(energy_fn)(cart)
    grad_rotated = jax.grad(energy_fn)(rotated_cart)

    assert jnp.allclose(energy, rotated_energy, atol=5e-5, rtol=5e-5)
    assert jnp.allclose(grad_rotated, grad_cart @ rot.T, atol=1e-3, rtol=1e-3)


def _check_training_inference_and_ase_agree():
    from inference_model.MPNN import MPNN as InferenceMPNN
    from ASE.nemp.MPNN import MPNN as ASEMPNN
    from ASE.nemp.data_config import ModelConfig as ASEModelConfig

    config_dict = asdict(_minimal_config())
    for name in ('index_i1', 'index_i2', 'ens_cg', 'index_den', 'index_add',
                 'index_squ', 'index_l', 'count_l', 'num_cg'):
        config_dict.pop(name)
    config_dict.update(rmaxl=3, prmaxl=3, MP_loop=2, use_norm=True, species_capacity=2)
    config = ModelConfig(**config_dict)
    training = MPNN(config, rngs=nnx.Rngs(0))
    species = jnp.array([8, 1, 8], dtype=jnp.int32)
    inference = InferenceMPNN(config, species, rngs=nnx.Rngs(0))
    ase_model = ASEMPNN(ASEModelConfig(**config_dict), species, rngs=nnx.Rngs(0))
    params = training.init(nnx.Rngs(12))

    cart = jnp.array([[-0.4, 0.1, 0.0], [0.8, -0.2, 0.3], [0.2, 0.9, -0.5]], dtype=jnp.float32)
    cell = jnp.eye(3, dtype=jnp.float32) * 100.0
    disp_cell = jnp.zeros_like(cell)
    neighlist = jnp.array([[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]], dtype=jnp.int32)
    celllist = jnp.zeros(3, dtype=jnp.int32)
    shiftimage = jnp.zeros((3, 6), dtype=jnp.float32)
    center_factor = jnp.ones(3, dtype=jnp.float32)

    def training_energy(x):
        return training.apply(
            params, x, cell[None], disp_cell[None], neighlist, celllist,
            shiftimage, center_factor, species,
        )[0]

    expected_energy, expected_grad = jax.value_and_grad(training_energy)(cart)
    for model in (inference, ase_model):
        np.testing.assert_array_equal(model.config.reduce_spec, [1, 8])
        np.testing.assert_array_equal(model.config.spec_indices, [1, 0, 1])
        def energy(x):
            return model.apply(
                params, x, cell, disp_cell, neighlist, shiftimage.T,
                center_factor,
            )
        actual_energy, actual_grad = jax.value_and_grad(energy)(cart)
        # Training and inference use the same numerical regularization.
        np.testing.assert_allclose(actual_energy, expected_energy, atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(actual_grad, expected_grad, atol=5e-5, rtol=5e-5)


def _small_inputs():
    cart = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.2, -0.1]], dtype=jnp.float32)
    cell = jnp.eye(3, dtype=jnp.float32)[None] * 8.0
    return (
        cart, cell, jnp.zeros_like(cell),
        jnp.array([[0, 1], [1, 0]], dtype=jnp.int32),
        jnp.zeros(2, dtype=jnp.int32), jnp.zeros((3, 2), dtype=jnp.float32),
        jnp.ones(2, dtype=jnp.float32), jnp.ones(2, dtype=jnp.int32),
    )


def _check_native_nnx_split_merge_and_jit(mp_loop):
    model = MPNN(_minimal_config(MP_loop=mp_loop), rngs=nnx.Rngs(3))
    assert isinstance(model, nnx.Module)
    args = _small_inputs()
    expected = model(*args)[0]
    graphdef, params = nnx.split(model, nnx.Param)
    merged = nnx.merge(graphdef, params)
    np.testing.assert_allclose(merged(*args)[0], expected, atol=1e-6, rtol=1e-6)

    @nnx.jit
    def energy(m, inputs):
        return m(*inputs)[0]

    np.testing.assert_allclose(energy(merged, args), expected, atol=2e-5, rtol=2e-5)
    assert jnp.isfinite(expected)
    coefficients = model.generate_coefficients(model.config.reduce_spec)
    assert coefficients['l_coeff'].shape[0] == mp_loop


class NNXModelTests(unittest.TestCase):
    def test_init_apply_grad_optimizer_and_checkpoint(self):
        _check_nnx_mpnn_init_apply_and_grad()

    def test_rotation_invariant_energy_and_equivariant_force(self):
        _check_nnx_mpnn_rotation_invariance()

    def test_training_inference_and_ase_agree(self):
        _check_training_inference_and_ase_agree()

    def test_native_nnx_split_merge_and_jit(self):
        for mp_loop in (0, 1):
            with self.subTest(MP_loop=mp_loop):
                _check_native_nnx_split_merge_and_jit(mp_loop)


if __name__ == '__main__':
    unittest.main()
