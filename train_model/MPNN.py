import jax
import jax.numpy as jnp
from flax import nnx
from jax.ops import segment_sum
from low_level import sph_cal
from src.data_config import ModelConfig
from low_level import MLP


class MPNN(nnx.Module):
    """
    NNX implementation of the equivariant message passing neural network.
    """

    def __init__(self, config: ModelConfig, *, rngs=None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        elif not isinstance(rngs, nnx.Rngs):
            raise TypeError("rngs must be an nnx.Rngs instance.")
        self.config = config
        dtype = config.initbias_neigh.dtype

        # All coefficient matrices share one two-dimensional trainable base.
        k = config.coeff_conv_kernel_size
        nconv = config.coeff_conv_layers
        matrix_size = config.nwave + nconv * (k - 1)
        nkernel = nconv * k * k
        ncoeff = 1 + config.MP_loop * (2 + config.num_cg)
        self.coeff_base = nnx.Param(nnx.initializers.normal(1.0)(rngs.params(), (matrix_size, matrix_size), dtype))
        self.coeff_emb = nnx.Param(nnx.initializers.normal(1.0)(rngs.params(), (ncoeff, config.nemb), dtype))
        self.sph_cal = nnx.static(sph_cal.SPH_CAL(max_l=config.rmaxl - 1))

        self.speccoeffnn = MLP.MLP(
            in_features=1,
            num_output=config.nemb,
            num_blocks=config.emb_nl[0],
            features=config.emb_nl[1],
            layers_per_block=config.emb_nl[2],
            use_bias=True,
            bias_init_value=jnp.ones(config.nemb, dtype=dtype),
            cst=config.cst,
            dtype=dtype,
            rngs=rngs,
        )
        coeff_kwargs = dict(
            num_blocks=config.emb_nl[0],
            features=config.emb_nl[1],
            layers_per_block=config.emb_nl[2],
            cst=config.cst,
            dtype=dtype,
            rngs=rngs,
        )
        self.scale_nn = MLP.MLP(in_features=config.nemb, num_output=2, use_bias=True, bias_init_value=jnp.array([1.0, 0.0], dtype=dtype), **coeff_kwargs)
        self.coeff_kernel_nn = MLP.MLP(
            in_features=2 * config.nemb, num_output=nkernel,
            num_blocks=config.Conv_nl[0], features=config.Conv_nl[1],
            layers_per_block=config.Conv_nl[2], use_linear=config.Conv_nl[3],
            use_bias=True, cst=config.cst, dtype=dtype, rngs=rngs,
        )

        self.neighcoeffnn = MLP.MLP(
            in_features=2,
            num_output=config.nemb,
            num_blocks=config.emb_nl[0],
            features=config.emb_nl[1],
            layers_per_block=config.emb_nl[2],
            use_bias=True,
            bias_init_value=jnp.ones(config.nemb),
            cst=config.cst,
            dtype=dtype,
            rngs=rngs,
        )
        self.neighnn = MLP.MLP(
            in_features=config.nemb,
            num_output=config.nradial,
            num_blocks=config.emb_nl[0],
            features=config.emb_nl[1],
            layers_per_block=config.emb_nl[2],
            use_bias=True,
            bias_init_value=config.initbias_neigh,
            cst=config.cst,
            dtype=dtype,
            rngs=rngs,
        )
        self.rweightnn = MLP.MLP(
            in_features=config.nemb,
            num_output=config.nradial + config.nwave,
            num_blocks=config.emb_nl[0],
            features=config.emb_nl[1],
            layers_per_block=config.emb_nl[2],
            use_bias=False,
            bias_init_value=None,
            cst=config.cst,
            dtype=dtype,
            rngs=rngs,
        )
        self.radialnn = MLP.MLP(
            in_features=2 * config.nradial,
            num_output=(config.prmaxl + 2) * config.nwave,
            num_blocks=config.radial_nl[0],
            features=config.radial_nl[1],
            layers_per_block=config.radial_nl[2],
            use_linear=config.radial_nl[3],
            use_bias=False,
            bias_init_value=None,
            cst=config.cst,
            dtype=dtype,
            rngs=rngs,
        )
        self.MPNN_list = nnx.List([
            MLP.MLP(
                in_features=(3 + iMP_loop) * config.nwave,
                num_output=(config.prmaxl + config.rmaxl) * config.nwave,
                num_blocks=config.MP_nl[0],
                features=config.MP_nl[1],
                layers_per_block=config.MP_nl[2],
                use_linear=config.MP_nl[3],
                use_bias=False,
                bias_init_value=None,
                cst=config.cst,
                dtype=dtype,
                rngs=rngs,
            )
            for iMP_loop in range(config.MP_loop)
        ])
        self.ead_mp_list = nnx.List([
            MLP.MLP(
                in_features=(2 + iMP_loop) * config.nwave,
                num_output=2 * config.prmaxl * config.nwave,
                num_blocks=config.MP_nl[0],
                features=config.MP_nl[1],
                layers_per_block=config.MP_nl[2],
                use_linear=config.MP_nl[3],
                use_bias=False,
                bias_init_value=None,
                cst=config.cst,
                dtype=dtype,
                rngs=rngs,
            )
            for iMP_loop in range(config.MP_loop)
        ])
        self.ead_density_list = nnx.List([
            MLP.MLP(
                in_features=(3 + iMP_loop) * config.nwave,
                num_output=config.prmaxl * config.nwave,
                num_blocks=config.MP_nl[0],
                features=config.MP_nl[1],
                layers_per_block=config.MP_nl[2],
                use_linear=config.MP_nl[3],
                use_bias=False,
                bias_init_value=None,
                cst=config.cst,
                dtype=dtype,
                rngs=rngs,
            )
            for iMP_loop in range(-1, config.MP_loop)
        ])
        self.outnn = MLP.MLP(
            in_features=(config.MP_loop + 2) * config.nwave,
            num_output=1,
            num_blocks=config.out_nl[0],
            features=config.out_nl[1],
            layers_per_block=config.out_nl[2],
            use_linear=config.out_nl[3],
            use_bias=config.use_bias,
            bias_init_value=None,
            cst=config.cst,
            dtype=dtype,
            rngs=rngs,
        )

    def convolve_coefficients(self, base, kernels):
        """Generate all element/target matrices together, with one conv per layer."""
        ncoeff, nspec, nconv, k, _ = kernels.shape
        nchannels = nspec * ncoeff
        kernel_values = kernels.reshape(nchannels, nconv, k, k)
        matrices = base[None, None, :, :]
        for layer in range(nconv):
            kernel = kernel_values[:, layer, None, :, :]
            kernel = kernel / jnp.array(k, dtype=base.dtype)
            # First layer reads the shared base; later groups keep targets separate.
            matrices = jax.lax.conv_general_dilated(
                matrices, kernel, window_strides=(1, 1), padding="VALID",
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
                feature_group_count=1 if layer == 0 else nchannels,
            )
            if layer + 1 < nconv:
                matrices = jax.nn.silu(matrices)
        return matrices.reshape(ncoeff, nspec, self.config.nwave, self.config.nwave)

    def generate_coefficients(self, reduce_spec):
        """Generate the species, MP and CG matrices once, then split their views."""
        config = self.config
        dtype = config.initbias_neigh.dtype
        node_spec = self.speccoeffnn(jnp.asarray(reduce_spec, dtype=dtype).reshape(-1, 1))
        nspec = node_spec.shape[0]
        ncoeff = 1 + config.MP_loop * (2 + config.num_cg)
        k = config.coeff_conv_kernel_size
        coeff_emb = jnp.broadcast_to(self.coeff_emb[:, None], (ncoeff, nspec, config.nemb))
        node_spec_all = jnp.broadcast_to(node_spec[None], coeff_emb.shape)
        kernel_input = jnp.concatenate((coeff_emb, node_spec_all), axis=-1)
        kernels = self.coeff_kernel_nn(kernel_input).reshape(ncoeff, nspec, config.coeff_conv_layers, k, k)
        matrices = self.convolve_coefficients(self.coeff_base[...], kernels)
        contract_end = 1 + 2 * config.MP_loop
        return {
            "scale": self.scale_nn(node_spec),
            "spec_coeff": matrices[0],
            "contract_coeff": matrices[1:contract_end].reshape(config.MP_loop, 2, nspec, config.nwave, config.nwave),
            "l_coeff": matrices[contract_end:].reshape(config.MP_loop, config.num_cg, nspec, config.nwave, config.nwave),
        }

    def __call__(
        self,
        cart,
        cell,
        disp_cell,
        neighlist,
        celllist,
        shiftimage,
        center_factor,
        species,
    ):
        dtype = self.config.initbias_neigh.dtype
        assert cart.dtype == dtype, f"Input cart dtype {cart.dtype} must match config dtype {dtype}"
        # Padding repeats a real element so it never consumes a species slot.
        real_nodes = center_factor > 0.5
        fill_species = jnp.where(jnp.any(real_nodes), species[jnp.argmax(real_nodes)], jnp.array(1, dtype=species.dtype))
        batch_species = jnp.where(real_nodes, species, fill_species)
        reduce_spec, spec_indices = jnp.unique(
            batch_species, return_inverse=True,
            size=self.config.species_capacity, fill_value=fill_species,
        )
        nspec = reduce_spec.shape[0]
        coefficients = self.generate_coefficients(reduce_spec)

        rmaxl_i, prmaxl_i = self.config.rmaxl, self.config.prmaxl
        pnorb_i = prmaxl_i**2
        nwave_i = self.config.nwave

        prmaxl_f = jnp.array(prmaxl_i, dtype=dtype)
        nwave_f = jnp.array(nwave_i, dtype=dtype)
        cutoff_f = jnp.array(self.config.cutoff, dtype=dtype)
        pn_f = jnp.array(self.config.pn, dtype=dtype)
        dtype_1 = jnp.array(1.0, dtype=dtype)
        dtype_2 = jnp.array(2.0, dtype=dtype)
        dtype_3 = jnp.array(3.0, dtype=dtype)
        dtype_4 = jnp.array(4.0, dtype=dtype)
        eps = jnp.array(1e-6, dtype=dtype)

        nnode = cart.shape[0]
        ngraph = cell.shape[0]
        symm_cell = (disp_cell + disp_cell.transpose(0, 2, 1)) / dtype_2
        cell = cell + jnp.einsum("ijk, ikm -> ijm", cell, symm_cell)
        symm_cell = symm_cell[celllist]
        cart = cart + jnp.einsum("ij, ijk -> ik", cart, symm_cell)
        indexlist = celllist[neighlist[0]]
        expand_cell = cell[indexlist]
        shiftimage = jnp.einsum("ji, ijk -> ik", shiftimage, expand_cell)

        expand_cart = cart[neighlist]
        distvec = expand_cart[1] - expand_cart[0] + shiftimage
        distsq = jnp.sum(jnp.square(distvec), axis=1)
        judge = distsq > eps
        neigh_factor = judge.astype(dtype)
        distances = jnp.sqrt(distsq + eps)
        sph = self.sph_cal(distvec.T / distances)
        sph = sph * jnp.sqrt(dtype_4 * jnp.pi)

        norm_dist = distances / cutoff_f
        dist_pow = jnp.power(norm_dist, pn_f)
        poly_env = dtype_1 - dist_pow * ((pn_f + dtype_1) * (pn_f + dtype_2) / dtype_2 - pn_f * (pn_f + dtype_2) * norm_dist + pn_f * (pn_f + dtype_1) / dtype_2 * norm_dist * norm_dist)
        cut_func = poly_env * poly_env * neigh_factor

        ave_neigh = segment_sum(cut_func, neighlist[0], num_segments=nnode, indices_are_sorted=True)
        ave_neigh = ave_neigh[:, None] + eps
        inv_ave_neigh = jnp.reciprocal(ave_neigh)

        cn_indices = spec_indices[neighlist]
        com_spec = jnp.stack(jnp.meshgrid(reduce_spec, reduce_spec, indexing="ij"), axis=-1).reshape(-1, 2)
        pair_spec = self.neighcoeffnn(com_spec.astype(dtype))

        emb_coeff = self.neighnn(pair_spec).reshape(nspec, nspec, -1)[cn_indices[0], cn_indices[1]]
        init_ead = self.rweightnn(pair_spec).reshape(nspec, nspec, -1)[cn_indices[0], cn_indices[1]]
        smooth_ead = init_ead * cut_func[:, None]
        radial_func = jnp.sinc(norm_dist[:, None] * emb_coeff) * cut_func[:, None]
        radial_func = jnp.concatenate((smooth_ead[:, nwave_i:], radial_func), axis=1)

        wradial = self.radialnn(radial_func).reshape(-1, prmaxl_i + 2, nwave_i)
        ead = jnp.concatenate((smooth_ead[:, :nwave_i], wradial[:, -1]), axis=1)
        density = segment_sum(wradial[:, -2], neighlist[0], num_segments=nnode, indices_are_sorted=True)

        pindex_l = self.config.index_l[:pnorb_i]
        worbital = jnp.einsum("ijk, ji -> ijk", wradial[:, pindex_l], sph[:pnorb_i])
        center_orbital = segment_sum(worbital, neighlist[0], num_segments=nnode, indices_are_sorted=True)
        center_orbital = jnp.einsum("ikm, ijk ->ijm", (coefficients["spec_coeff"] / jnp.sqrt(nwave_f))[spec_indices], center_orbital / ave_neigh[:, None])

        for iter_loop in range(self.config.MP_loop):
            mp_radial = self.ead_mp_list[iter_loop](ead).reshape(-1, 2, prmaxl_i, nwave_i)
            density_radial = self.ead_density_list[iter_loop](ead).reshape(-1, prmaxl_i, nwave_i)
            add_orb = mp_radial[:, 0, pindex_l] * center_orbital[neighlist[0]] + mp_radial[:, 1, pindex_l] * center_orbital[neighlist[1]]
            norm_ead = jnp.einsum("ji, ijk -> ik", sph[:pnorb_i], add_orb) / (jnp.sqrt(dtype_2) * prmaxl_f)
            ead = jnp.concatenate((ead, norm_ead), axis=1)

            orbital = jnp.einsum("ijk, ji -> ijk", density_radial[:, pindex_l], sph[:pnorb_i])
            sum_orb = segment_sum(orbital, neighlist[0], num_segments=nnode, indices_are_sorted=True)
            density1 = jnp.sum(sum_orb * center_orbital, axis=1)
            density = jnp.concatenate((density, density1 / prmaxl_f), axis=1)

            orb_coeff = self.MPNN_list[iter_loop](ead).reshape(-1, prmaxl_i + rmaxl_i, self.config.nwave)
            contract_coeff_iter = coefficients["contract_coeff"][iter_loop, :, spec_indices] / jnp.sqrt(nwave_f)
            l_coeff_iter = coefficients["l_coeff"][iter_loop, :, spec_indices]


            center_orbital = self.sum_interaction(
                nnode=nnode,
                prmaxl_i=prmaxl_i,
                center_orbital=center_orbital,
                contract_coeff=contract_coeff_iter,
                l_coeff=l_coeff_iter,
                orb_coeff=orb_coeff,
                neighlist=neighlist,
                inv_ave_neigh=inv_ave_neigh,
                pindex_l=pindex_l,
                sph=sph,
                dtype_2=dtype_2,
            )

            if self.config.use_norm:
                norm_factor = jnp.einsum("ijk, ijk -> i", center_orbital, center_orbital) * jnp.reciprocal(prmaxl_f * nwave_f)
                center_orbital = center_orbital * jnp.reciprocal(jnp.sqrt(norm_factor + eps))[:, None, None]

        density_radial = self.ead_density_list[self.config.MP_loop](ead).reshape(-1, prmaxl_i, nwave_i)
        orbital = jnp.einsum("ijk, ji -> ijk", density_radial[:, pindex_l], sph[:pnorb_i])
        sum_orb = segment_sum(orbital, neighlist[0], num_segments=nnode, indices_are_sorted=True)
        density1 = jnp.sum(sum_orb * center_orbital, axis=1)
        density = jnp.concatenate((density, density1 / prmaxl_f), axis=1)

        scale = coefficients["scale"][spec_indices]
        atomic_ene = self.outnn(density * inv_ave_neigh).reshape(-1)
        atomic_ene = (atomic_ene * scale[:, 0] + scale[:, 1]) * center_factor
        graph_ene = segment_sum(atomic_ene, celllist, num_segments=ngraph, indices_are_sorted=True) * jnp.array(self.config.std, dtype=dtype)

        return jnp.sum(graph_ene), graph_ene

    def sum_interaction(self, nnode, prmaxl_i, center_orbital, contract_coeff, l_coeff, orb_coeff, neighlist, inv_ave_neigh, pindex_l, sph, dtype_2):
        norm_center_orbital = center_orbital * inv_ave_neigh[:, None]
        iter_orb = segment_sum(norm_center_orbital[neighlist[1]] * orb_coeff[:, pindex_l], neighlist[0], num_segments=nnode, indices_are_sorted=True)

        worbital = jnp.einsum("ijk, ji -> ijk", orb_coeff[:, prmaxl_i + self.config.index_l], sph)
        init_orb = segment_sum(worbital, neighlist[0], num_segments=nnode, indices_are_sorted=True)
        init_orb = init_orb * inv_ave_neigh[:, None]


        index_path = self.config.index_squ[self.config.index_den]
        init_terms = init_orb[:, self.config.index_i1]
        iter_terms = iter_orb[:, self.config.index_i2]
        inter_orbital = jnp.einsum("ntuv,ntu,ntv,t -> tnv", l_coeff[:, index_path], init_terms, iter_terms, self.config.ens_cg)
        inter_orbital = inter_orbital / jnp.sqrt(jnp.array(self.config.nwave, dtype=init_orb.dtype))

        iter_orb = segment_sum(inter_orbital, self.config.index_add, num_segments=prmaxl_i * prmaxl_i)
        norm = jnp.sqrt(jnp.asarray(self.config.count_l, dtype=init_orb.dtype)[pindex_l])
        iter_orb = iter_orb / norm[:, None, None]
        iter_orb = jnp.einsum("jik, ikn -> ijn", iter_orb, contract_coeff[:, 0])

        center_orbital = jnp.einsum("ijk, ikm -> ijm", center_orbital, contract_coeff[:, 1])
        center_orbital = (center_orbital + iter_orb) / jnp.sqrt(dtype_2)

        return center_orbital


    def init(self, rngs: nnx.Rngs, *args, **kwargs):
        if not isinstance(rngs, nnx.Rngs):
            raise TypeError("rngs must be an nnx.Rngs instance.")
        return nnx.state(type(self)(self.config, rngs=rngs), nnx.Param)

    def apply(self, params, *args, **kwargs):
        graphdef, state = nnx.split(self, nnx.Param)
        if isinstance(params, nnx.State):
            state = params
        else:
            nnx.replace_by_pure_dict(state, params)
        model = nnx.merge(graphdef, state)
        return model(*args, **kwargs)
