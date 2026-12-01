# NEMP
## Introduction:
This repository provides an implementation of Node-Equivariant Message Passing Neural Networks (NEMP) for representing potential energy surfaces, built on the JAX framework. NEMP achieves the accuracy of state-of-the-art equivariant message-passing (MP) models while retaining the efficiency of local descriptor-based approaches by reformulating equivariant message passing along the node space rather than the edge space.

Molecular dynamics (MD) simulations can be performed using the JAX-MD package to fully leverage GPU acceleration and achieve optimal performance. For more details about the methodology and benchmarks, please refer to the associated paper.
## Requirements:
* jax+flax
* optax
* ASE
* JAX-MD

## Examples:
Training can be performed by running the following command:
```
python3 $path "train"
```
where $path is the directory where the code is located. This command executes the train.py script inside the train folder.

All training parameters are specified in the config.json file, and the accepted input data format is extended XYZ. Examples of config.json are provided in the examples folder.

## Tensor products (NNX)
The model uses Flax NNX and the local JAX full tensor product with channel
mixing. There is no tensor-product mode or backend selection setting, and
no external tensor-product library dependency.

`src/params.py` prepares the CG coefficients and sparse indices using
`low_level/cg_cal.py`, then passes them through `ModelConfig`, as in `main`.
The models call `low_level/sph_cal.py` directly and perform their CG
contractions in `sum_interaction` with `einsum` and `segment_sum`.
The ASE copy contains the same calculations and supports installation under
`ase.calculators.nemp`.

Each model file contains one `MPNN(nnx.Module)` class, with the shared
trainable base defined directly in `__init__`. Initialization takes
`nnx.Rngs(key)`; `init` and `apply` remain methods on this same class.

Element-dependent coefficients are generated from atomic numbers. A species
FNN encodes `Z`, while the pair FNN encodes the ordered pair
`(Z_center, Z_neighbor)`. The JSON field `nemb` sets the embedding width
for both node and edge encoders. Vector coefficients use FNN outputs directly.
All matrix coefficients use one shared two-dimensional trainable base and
species-dependent convolution filters:

```text
Z -> species FNN -> node_spec --+
                              +-> concatenate -> shared filter FNN -> kernels
coefficient embedding --------+                                      |
one shared base -> batched convolution -> SiLU -> convolution -> all coefficients
```

Set one square kernel size and the total number of convolution layers in `config.json`:

```json
"coeff_conv_kernel_size": 3,
"coeff_conv_layers": 2
```

Every layer uses the same kernel size. Stride is always 1, padding is
`VALID`, and only intermediate layers apply SiLU. The layer count includes
the final linear convolution. The extra base width is
`m = coeff_conv_layers * (coeff_conv_kernel_size - 1)`.
For size 3 and 2 layers, a base of width `nwave + 4` produces width `nwave`.
`self.coeff_base` has shape `(nwave+m, nwave+m)` and is shared by all
elements, coefficient types, MP steps, and CG paths. Different matrices
have different generated kernels, including different MP steps and CG
paths. Every matrix uses the same convolution size and layer count from the JSON
configuration.

There are `ncoeff = 1 + MP_loop * (2 + num_cg)` target matrices per element.
The trainable `self.coeff_emb` has shape `(ncoeff, nemb)`: each row
identifies a coefficient type, MP step, and CG path where applicable.
It is shared across elements. During the forward pass, it and
`node_spec` of shape `(nspec, nemb)` are broadcast and concatenated
to shape `(nspec, ncoeff, 2*nemb)`.
The shared filter FNN outputs `nkernel = coeff_conv_layers * coeff_conv_kernel_size**2`
values for each element/target pair, giving shape `(nspec, ncoeff, nkernel)`.
Its parameter shapes do not depend on `ncoeff`, `nwave`, or the number of elements.
One batched convolution call per layer generates all target matrices. Later layers
keep each element/target channel separate. At the start of the forward
pass, the result is sliced into:

* `spec_coeff`: `(nspec, nwave, nwave)`;
* `contract_coeff`: `(MP_loop, nspec, 2, nwave, nwave)`;
* `l_coeff`: `(MP_loop, nspec, num_cg, nwave, nwave)`.

The rest of message passing only indexes these generated coefficients.

Generated coefficients are computed once per element per forward pass, then
indexed for each atom. Learned parameter shapes do not depend on `nspec`.
The training loader sets `species_capacity` to the smaller of the dataset's
element count and `batchsize` times the maximum element count per structure.
The training model obtains the batch element table and atom indices together
with a fixed-size `jnp.unique`. The inference model takes the atomic numbers
in atom order: `model = MPNN(config, species)`. It prepares these indices once
for the trajectory. Construct a new inference model if that sequence changes
and reuse the same parameters. The ASE calculator handles this automatically.
This enables reuse of the same parameters across element sets; accuracy on
elements absent from training still requires validation.

The local spherical harmonics are scaled by `sqrt(4*pi)` in training,
inference, and ASE.

Checkpoints save and restore the current parameter structure directly.
Training restart, optimizer reset,
and the separate message-passing and density radial networks remain available.

## References
If you use this package, please cite these works.
1. NEMP model: Yaolong Zhang and Hua Guo. [abs/2508.16086](https://arxiv.org/abs/2508.16086)
