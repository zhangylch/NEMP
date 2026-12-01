import os
import jax
import jax.numpy as jnp
from ase import Atoms
from ase.stress import full_3x3_to_voigt_6_stress
from ase.calculators.calculator import Calculator
import numpy as np
import ase.calculators.nemp.MPNN as MPNN
from ase.calculators.nemp.convert_type import convert_dtype
from ase.calculators.nemp.data_config import ModelConfig, checkpoint_config
from ase.calculators.nemp.read_json import load_config
from ase.calculators.nemp.save_checkpoint import restore_checkpoint
from ase.calculators.calculator import (Calculator, all_changes,
                                        PropertyNotImplementedError)

def stop_grad(variables, dtype):
    variables = jax.tree.map(lambda v: jax.lax.stop_gradient(v), variables)
    return jax.tree.map(lambda v: v.astype(dtype) if hasattr(v, "astype") else v, variables)


class NEMP(Calculator):
    
    implemented_properties = ['energy', 'forces', 'stress']
    
    def __init__(self, skin=1.0, pbc=[0, 0, 0], skin_neigh=20, getneigh=None, fconfig='full_config.json', initatoms=None, properties=['energy', 'forces'], **kwargs):

        Calculator.__init__(self, **kwargs)

        full_config = load_config(fconfig)
        self.atomic_energy = full_config.initpot

        if "32" in full_config.jnp_dtype:
            self.int_dtype = np.int32
            self.np_dtype = np.float32
            self.jnp_dtype = jnp.float32
            if full_config.jnp_dtype=="float32":
                jax.config.update("jax_default_matmul_precision", "highest")
        else:
            self.int_dtype = np.int64
            self.np_dtype = np.float64
            self.jnp_dtype = jnp.float64
            jax.config.update("jax_enable_x64", True)

        ckpath = full_config.ckpath

        #=======================================================
        self.cutoff = full_config.cutoff
        self.skin = skin
        self.getneigh = getneigh
        self.shifts = None
        self.neighlist = None
        self.species = initatoms.get_atomic_numbers().astype(self.int_dtype)
        self.disp_cell = jnp.zeros((3,3))
        self.pbc = np.array(pbc, dtype=self.int_dtype)
        self.old_positions = initatoms.get_positions()
        self.properties = properties
        self.cut_neigh = self._cut_neigh()
        self.maxneigh_per_node = full_config.maxneigh_per_node
        self.skin_neigh = skin_neigh
        self.maxneigh = int(self.maxneigh_per_node * self.old_positions.shape[0])
        self.ghostneigh = self.skin_neigh + self.maxneigh

        # load params 
        devices = jax.local_devices()
        checkpoint_data = restore_checkpoint(ckpath, devices)
        restored_step, params, ema_params, opt_state, model_config = checkpoint_data
        model_config = convert_dtype(model_config, jnp_dtype=full_config.jnp_dtype)
        model_config = checkpoint_config(model_config, full_config)
        config = ModelConfig(**model_config)
        self.params = stop_grad(ema_params, self.jnp_dtype)

        #initialize the model
        cart = self.initialize_system(initatoms)
        self.center_factor = jnp.ones(self.species.shape[0], dtype=self.jnp_dtype)
        self.cell=jnp.array(np.array(initatoms.get_cell().astype(self.np_dtype)))
        self.inv_cell = jnp.linalg.inv(self.cell)
        positions = initatoms.get_positions()
        positions = jnp.array(positions.astype(self.np_dtype))
        positions, distvec,  skin_judge, neighlist, shifts = self.cut_neigh(positions, self.cell, self.neighlist, self.shifts, jnp.zeros((self.ghostneigh, 3)))
        self.skin_judge = skin_judge
        self.old_distvec = distvec
        self._set_model(config, self.species)

    def _set_model(self, config, species):
        model = MPNN.MPNN(config, species)
        self.config = model.config
        self.species = np.array(species, dtype=self.int_dtype, copy=True)
        if 'forces' in self.properties and 'stress' not in self.properties:
            def get_e_f(params, coor, cell, disp_cell, neighlist, shiftimage, center_factor):
                ene, force = jax.value_and_grad(model.apply, argnums=1)(params, coor, cell, disp_cell, neighlist, shiftimage, center_factor)
                return ene, -force
            self.pes = jax.jit(get_e_f)
        elif 'stress' in self.properties:
            def get_e_f_s(params, coor, cell, disp_cell, neighlist, shiftimage, center_factor):
                ene, (force, stress) = jax.value_and_grad(model.apply, argnums=[1, 3])(params, coor, cell, disp_cell, neighlist, shiftimage, center_factor)
                return ene, -force, stress
            self.pes = jax.jit(get_e_f_s)
        else:
            def get_energy(params, coor, cell, disp_cell, neighlist, shiftimage, center_factor):
                return model.apply(params, coor, cell, disp_cell, neighlist, shiftimage, center_factor),
            self.pes = jax.jit(get_energy)

        
    def initialize_system(self, atoms, system_changes=["cell"]):
        positions = atoms.get_positions()
        if "cell" in system_changes:
            cell = atoms.get_cell()
            self.getneigh.init_neigh(self.cutoff+self.skin, self.cutoff+self.skin, cell.T, self.pbc, 1.5)
            self.cell = jax.device_put(cell.astype(self.np_dtype))

        cart, neighlist, shifts, scutnum = self.getneigh.get_neigh(positions.T, np.int32(self.ghostneigh))

        self.neighlist= jax.device_put(neighlist.astype(self.int_dtype))
        self.shifts = jax.device_put(shifts.T.astype(self.np_dtype))
        return cart.T
        
    def _cut_neigh(self):
        def __cut_neigh(positions, cell, neighlist, shifts, old_distvec):    

            expand_cart = positions[neighlist]
            distvec = expand_cart[1] - expand_cart[0] + jnp.matmul(shifts, cell)
            distances = jnp.linalg.norm(distvec, axis=1)
            index_list = jnp.nonzero(jnp.logical_and(jnp.less(distances, self.cutoff), jnp.greater(distances, jnp.array(1e-3))), size=self.maxneigh, fill_value=self.ghostneigh-1)[0]
            skin_judge = jnp.greater(jnp.max(jnp.abs(distvec - old_distvec)), self.skin/2.0)
            return positions, distvec, skin_judge, neighlist[:, index_list], shifts[index_list]
        return jax.jit(__cut_neigh)


    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
            
        Calculator.calculate(self, atoms, properties, system_changes)
        if atoms is None:
            atoms = self.atoms
        if "numbers" in system_changes:
            numbers = atoms.get_atomic_numbers()
            if not np.array_equal(numbers, self.species):
                size_changed = numbers.size != self.species.size
                self._set_model(self.config, numbers)
                if size_changed:
                    self.center_factor = jnp.ones(numbers.size, dtype=self.jnp_dtype)
                    self.maxneigh = int(self.maxneigh_per_node * numbers.size)
                    self.ghostneigh = self.skin_neigh + self.maxneigh
                    self.cut_neigh = self._cut_neigh()
                    self.old_distvec = jnp.zeros((self.ghostneigh, 3), dtype=self.jnp_dtype)
                    self.skin_judge = True

        if "cell" in system_changes:
            self.inv_cell = jnp.linalg.inv(self.cell)

        if self.skin_judge:
            cart = self.initialize_system(atoms, system_changes)
            atoms.set_positions(cart)

        positions = atoms.get_positions()
        positions = jax.device_put(positions.astype(self.np_dtype))

        positions, distvec, skin_judge, neighlist, shifts = self.cut_neigh(positions, self.cell, self.neighlist, self.shifts, self.old_distvec)
        self.skin_judge = skin_judge
        if self.skin_judge:
            self.old_distvec = distvec

        results = self.pes(self.params, positions, self.cell, self.disp_cell, neighlist, shifts, self.center_factor)
        results = jax.device_get(jax.lax.stop_gradient(results))
        

        for name, iprop in zip(self.properties, results):
            if "stress" in name:
                virial = iprop
                stress = virial/atoms.get_volume()
                iprop = full_3x3_to_voigt_6_stress(stress)
            if "energy" in name:
                #print("eeee",iprop)
                iprop = iprop + positions.shape[0] * self.atomic_energy
            self.results[name] = iprop
