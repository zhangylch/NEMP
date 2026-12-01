from jax import vmap, jit
from typing import Sequence, List, Union, Any, Optional
from dataclasses import field, dataclass, replace
from jax import Array
import jax.numpy as jnp
import numpy as np
from low_level import cg_cal


def checkpoint_config(model_config, full_config):
    for name in ('coeff_conv_kernel_size', 'coeff_conv_layers'):
        if model_config[name] != getattr(full_config, name):
            raise ValueError(f"Checkpoint {name} does not match full_config.")
    requested = getattr(full_config, 'Conv_nl', None)
    saved = model_config.get('Conv_nl') or [*model_config['emb_nl'][:3], False]
    if requested is not None and list(requested) != list(saved):
        raise ValueError("Checkpoint Conv_nl does not match full_config.")
    return model_config


#save the arguement for inference 
@dataclass
class ModelConfig:
    nspec: int
    emb_nl: Sequence[Union[int, bool]] # nblock, feature, nlayer
    MP_nl: Sequence[Union[int, bool]] # nblock, feature, nlayer
    radial_nl: Sequence[Union[int, bool]] # nblock, feature, nlayer
    out_nl: Sequence[Union[int, bool]]
    reduce_spec: Any = field(default=None, metadata={'pytree': True})
    com_spec: Any = field(default=None, metadata={'pytree': True})
    spec_indices: Any = field(default=None, metadata={'pytree': True})
    species_capacity: Optional[int] = None
    index_l: Any = field(default=None, metadata={'pytree': True})
    index_i1: Any = field(default=None, metadata={'pytree': True})
    index_i2: Any = field(default=None, metadata={'pytree': True})
    ens_cg: Any = field(default=None, metadata={'pytree': True})
    index_den: Any = field(default=None, metadata={'pytree': True})
    index_add: Any = field(default=None, metadata={'pytree': True})
    index_squ: Any = field(default=None, metadata={'pytree': True})
    count_l: Any = field(default=None, metadata={'pytree': True})
    num_cg: int = 0
    initbias_neigh: Any = field(default=None, metadata={'pytree': True})
    use_norm: bool=False
    use_bias: bool=False
    cutoff: float = 4.0
    cst: float = 1.67462
    std: float = 1.0
    nwave: int = 16
    nemb: int = 32
    nradial: int = 8
    rmaxl: int = 3
    prmaxl: int = 2
    MP_loop: int = 2
    pn: int = 6
    coeff_conv_kernel_size: int = 3
    coeff_conv_layers: int = 2

    Conv_nl: Optional[Sequence[Union[int, bool]]] = None

    def __post_init__(self):
        if self.Conv_nl is None:
            self.Conv_nl = [*self.emb_nl[:3], False]
        if len(self.Conv_nl) != 4:
            raise ValueError("Conv_nl expects [num_blocks, features, layers_per_block, use_linear].")
        if self.species_capacity is None:
            self.species_capacity = self.nspec
        for name in ('coeff_conv_kernel_size', 'coeff_conv_layers', 'species_capacity'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
            setattr(self, name, int(value))
        # Prepare fixed CG arrays when constructing a config directly.
        cg_fields = ('index_i1', 'index_i2', 'ens_cg', 'index_den',
                     'index_add', 'index_squ', 'index_l', 'count_l')
        if not self.num_cg or any(getattr(self, name) is None for name in cg_fields):
            dtype = getattr(self.initbias_neigh, 'dtype', None)
            for name, value in cg_cal.contract_sph(self.rmaxl, self.prmaxl, dtype).items():
                setattr(self, name, value)
        elif self.index_add.shape != self.index_den.shape:
            # Older checkpoints store one output index per intermediate group.
            self.index_add = self.index_add[self.index_den]

    def with_species(self, species):
        # Build the element tables before JIT; learned parameter shapes stay fixed.
        species = np.asarray(species)
        if species.ndim != 1:
            raise ValueError('species must contain one atomic number per atom.')
        numbers, spec_indices = np.unique(species, return_inverse=True)
        if not numbers.size or not np.all(np.isfinite(numbers) & (numbers >= 1) & (numbers == np.floor(numbers))):
            raise ValueError("species must contain positive integer atomic numbers.")
        reduce_spec = jnp.asarray(numbers, dtype=self.initbias_neigh.dtype)
        center, neighbor = jnp.meshgrid(reduce_spec, reduce_spec, indexing='ij')
        com_spec = jnp.stack((center.ravel(), neighbor.ravel()), axis=1)
        return replace(self, nspec=numbers.size, species_capacity=numbers.size,
                       reduce_spec=reduce_spec, com_spec=com_spec,
                       spec_indices=jnp.asarray(spec_indices, dtype=jnp.int32))
