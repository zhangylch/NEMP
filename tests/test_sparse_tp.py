import jax
import jax.numpy as jnp
import numpy as np
import unittest
from flax import nnx

from low_level import cg_cal
from src.data_config import ModelConfig
from train_model.MPNN import MPNN


def _paths(rmaxl, prmaxl):
    return [
        (li1, li2, lf)
        for lf in range(prmaxl)
        for li1 in range(rmaxl)
        for li2 in range(prmaxl)
        if abs(li1 - li2) <= lf <= li1 + li2 and (li1 + li2 + lf) % 2 == 0
    ]


def _check_precomputed_cg_arrays(rmaxl, prmaxl):
    params = cg_cal.contract_sph(rmaxl, prmaxl, jnp.float32)
    paths = _paths(rmaxl, prmaxl)
    assert params['num_cg'] == len(paths)
    np.testing.assert_array_equal(
        params['count_l'], [sum(lf == l for _, _, lf in paths) for l in range(prmaxl)]
    )
    dense = np.zeros((len(paths), rmaxl**2, prmaxl**2, prmaxl**2))
    groups = np.asarray(params['index_den'])
    path_index = np.asarray(params['index_squ'])[groups]
    out_index = np.asarray(params['index_add'])
    np.add.at(dense, (path_index, params['index_i1'], params['index_i2'], out_index), params['ens_cg'])
    for p, (li1, li2, lf) in enumerate(paths):
        expected = np.zeros_like(dense[p])
        expected[li1**2:(li1+1)**2, li2**2:(li2+1)**2, lf**2:(lf+1)**2] = cg_cal.clebsch_gordan(li1, li2, lf)
        np.testing.assert_allclose(dense[p], expected, atol=1e-7, rtol=1e-6)


def _config():
    return ModelConfig(
        nspec=2,
        emb_nl=[0, 4, 1, False],
        MP_nl=[0, 4, 1, True],
        radial_nl=[0, 4, 1, True],
        out_nl=[0, 4, 1, True],
        reduce_spec=jnp.array([1, 8]),
        com_spec=jnp.ones((4, 2), dtype=jnp.float32),
        initbias_neigh=jnp.array([0.5, 1.5], dtype=jnp.float32),
        nwave=2, nemb=2, nradial=2, rmaxl=3, prmaxl=2, MP_loop=1,
    )


def _dense_tp(init_orb, iter_orb, weights, config):
    paths = _paths(config.rmaxl, config.prmaxl)
    output = jnp.zeros((init_orb.shape[0], config.prmaxl**2, config.nwave), dtype=init_orb.dtype)
    for p, (li1, li2, lf) in enumerate(paths):
        cg = jnp.asarray(cg_cal.clebsch_gordan(li1, li2, lf), dtype=init_orb.dtype)
        a = init_orb[:, li1**2:(li1+1)**2]
        b = iter_orb[:, li2**2:(li2+1)**2]
        value = jnp.einsum('nuv,nau,nbv,abm->nmv', weights[:, p], a, b, cg) / jnp.sqrt(config.nwave)
        count = sum(out_l == lf for _, _, out_l in paths)
        output = output.at[:, lf**2:(lf+1)**2].add(value / jnp.sqrt(count))
    return output


def _check_interaction_output_and_gradients():
    config = _config()
    model = MPNN(config, rngs=nnx.Rngs(0))
    coefficients = model.generate_coefficients(config.reduce_spec)
    center = jax.random.normal(jax.random.key(3), (2, config.prmaxl**2, config.nwave))
    orb_coeff = jax.random.normal(jax.random.key(4), (2, config.prmaxl + config.rmaxl, config.nwave))
    sph = jax.random.normal(jax.random.key(6), (config.rmaxl**2, 2))
    spec = jnp.array([1, 0], dtype=jnp.int32)
    contract = coefficients['contract_coeff'][0, :, spec] / jnp.sqrt(config.nwave)
    l_coeff = coefficients['l_coeff'][0, :, spec]
    neighlist = jnp.array([[0, 1], [1, 0]], dtype=jnp.int32)
    inv_ave = jnp.array([[0.3], [0.7]], dtype=jnp.float32)
    pindex_l = config.index_l[:config.prmaxl**2]

    def actual(center, orb_coeff):
        return model.sum_interaction(
            2, config.prmaxl, center, contract, l_coeff, orb_coeff,
            neighlist, inv_ave, pindex_l, sph, jnp.array(2.0),
        )

    def expected(center, orb_coeff):
        # One edge per central atom: the neighbor normalization uses the
        # neighbor's average, while the initial orbital uses the center's.
        init_orb = orb_coeff[:, config.prmaxl + config.index_l] * sph.T[:, :, None] * inv_ave[:, None]
        iter_orb = (center * inv_ave[:, None])[jnp.array([1, 0])] * orb_coeff[:, pindex_l]
        interaction = _dense_tp(init_orb, iter_orb, l_coeff, config)
        interaction = jnp.einsum('nmu,nuv->nmv', interaction, contract[:, 0])
        residual = jnp.einsum('nmu,nuv->nmv', center, contract[:, 1])
        return (interaction + residual) / jnp.sqrt(2.0)

    np.testing.assert_allclose(actual(center, orb_coeff), expected(center, orb_coeff), atol=2e-5, rtol=2e-5)
    probe = jax.random.normal(jax.random.key(7), center.shape)
    actual_grad = jax.grad(lambda c, o: jnp.sum(actual(c, o) * probe), argnums=(0, 1))(center, orb_coeff)
    expected_grad = jax.grad(lambda c, o: jnp.sum(expected(c, o) * probe), argnums=(0, 1))(center, orb_coeff)
    for a, b in zip(actual_grad, expected_grad):
        np.testing.assert_allclose(a, b, atol=3e-5, rtol=3e-5)


class TensorProductTests(unittest.TestCase):
    def test_precomputed_cg_arrays_reconstruct_dense_coefficients(self):
        for rmaxl, prmaxl in [(3, 2), (4, 4)]:
            with self.subTest(rmaxl=rmaxl, prmaxl=prmaxl):
                _check_precomputed_cg_arrays(rmaxl, prmaxl)

    def test_interaction_matches_dense_cg_output_and_gradients(self):
        _check_interaction_output_and_gradients()


if __name__ == '__main__':
    unittest.main()
