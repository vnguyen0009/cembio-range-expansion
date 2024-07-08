'''
@File    :   sim_react_diffuse.py
@Time    :   2024/03/27 18:02:26
@Author  :   Vy Nguyen 
@Desc    :   None
'''
''
import numpy as np
import pde
from skimage.draw import disk
import random
from pde.tools.numba import jit

def init_density(ymax, xmax, radius, p1 = 0.5):
    mask1 = np.zeros(shape=(ymax,xmax))
    mask2 = np.zeros(shape=(ymax,xmax))
    
    rr2, cc2 = disk((ymax//2, xmax//2), radius)
    
    for r, c in zip(rr2,cc2):
        rv = random.random()
        if rv < p1:
            mask1[r, c] = 1
        else:
            mask2[r,c] = 1
    
    return(mask1, mask2)

class ReactDiffusePDE(pde.PDEBase):
    def __init__(self, params):
        # Parameters for reaction-diffusion of bacteria
        self.D01 = params.get('D01')
        self.D02 = params.get('D02')

        self.g1 = params.get('g1')
        self.g2 = params.get('g2')

        self.e1 = params.get('e1')
        self.e2 = params.get('e2')

        self.a1 = params.get('a1')
        self.a2 = params.get('a2')
        
        self.bc_x = params.get('bc_x')
        self.bc_y = params.get('bc_y')
        
        self.bc = [self.bc_x, self.bc_y]
            
    def evolution_rate(self, state, t=0):
        # get current states
        c1, c2 = state
        rhs = state.copy()
        
        # Get radius of current colony state
        
        D1 = self.D01*(1-c1-c2)**self.a1
        D2 = self.D02*(1-c1-c2)**self.a2*(1-c1-c2)
                
        for i in range(D1.data.size):
            if c1.data.flat[i] + c2.data.flat[i] >= 1:
                D1.data.flat[i] = 0
                D2.data.flat[i] = 0
        
        diff_1 = D1*c1.gradient(bc = self.bc)
        diff_2 = D2*c2.gradient(bc = self.bc) 
        
        rhs[0] = diff_1.divergence(bc=self.bc) + self.g1*c1*(1-c1-c2) + self.e1*c1*c2
        rhs[1] = diff_2.divergence(bc=self.bc) + self.g2*c2*(1-c1-c2) + self.e2*c1*c2
        return rhs
        
    def _make_pde_rhs_numba(self, state):
        """ the numba-accelerated evolution equation """
        # make attributes locally available
        D01 = self.D01
        D02 = self.D02
        
        a1 = self.a1
        a2 = self.a2
        
        g1 = self.g1
        g2 = self.g2
        
        e1 = self.e1
        e2 = self.e2
                        
        # create operators
        divergence_u = state.grid.make_operator("divergence", bc=self.bc)
        gradient_u = state.grid.make_operator("gradient", bc=self.bc)

        @jit
        def pde_rhs(state_data, t=0):
            """ compiled helper function evaluating right hand side """
            c1, c2 = state_data
            rhs = np.empty_like(state_data)
            
            D1 = D01*(1-c1-c2)**a1
            D2 = D02*(1-c1-c2)**a2*(1-c1-c2)
            
            for i in range(D1.size):
                if c1.flat[i] + c2.flat[i] >= 1:
                    D1.flat[i] = 0
                    D2.flat[i] = 0
            
            rhs[0] = divergence_u(D1*gradient_u(c1)) + g1*c1*(1-c1-c2) + e1*c1*c2
            rhs[1] = divergence_u(D2*gradient_u(c2)) + g2*c2*(1-c1-c2) + e2*c1*c2
            return (rhs)
        return pde_rhs
    
class SingleStrainPDE(pde.PDEBase):
    def __init__(self, params):
        # Parameters for reaction-diffusion of bacteria
        self.D01 = params.get('D01')

        self.g1 = params.get('g1')

        self.a1 = params.get('a1')
        
        self.bc_x = params.get('bc_x')
        self.bc_y = params.get('bc_y')
        
        self.bc = [self.bc_x, self.bc_y]
            
    def evolution_rate(self, state, t=0):
        # get current states
        c1 = state
        rhs = state.copy()
        
        D1 = self.D01*(1-c1)**self.a1
                
        for i in range(D1.data.size):
            if c1.data.flat[i] >= 1:
                D1.data.flat[i] = 0
        
        diff_1 = D1*c1.gradient(bc = self.bc)
        
        rhs = diff_1.divergence(bc=self.bc) + self.g1*c1*(1-c1)
        return rhs
        
    def _make_pde_rhs_numba(self, state):
        """ the numba-accelerated evolution equation """
        # make attributes locally available
        D01 = self.D01
        
        a1 = self.a1
        
        g1 = self.g1
                        
        # create operators
        divergence_u = state.grid.make_operator("divergence", bc=self.bc)
        gradient_u = state.grid.make_operator("gradient", bc=self.bc)

        @jit
        def pde_rhs(state_data, t=0):
            """ compiled helper function evaluating right hand side """
            c1 = state_data
            rhs = np.empty_like(state_data)
            
            D1 = D01*(1-c1)**a1            
            for i in range(D1.size):
                if c1.flat[i] >= 1:
                    D1.flat[i] = 0
            
            rhs = divergence_u(D1*gradient_u(c1)) + g1*c1*(1-c1)
            return (rhs)
        return pde_rhs