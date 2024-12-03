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
'''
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
'''

def init_density(ymax, xmax, radius, p1=0.5):
    # Initialize masks
    mask1 = np.zeros((ymax, xmax), dtype=int)
    mask2 = np.zeros((ymax, xmax), dtype=int)
    
    # Get disk coordinates and create random values for the disk area
    rr2, cc2 = disk((ymax // 2, xmax // 2), radius)
    random_values = np.random.rand(len(rr2))
    
    # Assign values based on probability p1
    mask1[rr2, cc2] = random_values < p1
    mask2[rr2, cc2] = random_values >= p1
    
    return mask1, mask2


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
    

class TwoStrainPDE(pde.PDEBase):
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
        
        total_pop = c1 + c2
        c12 = c1*c2
        
        # Calculate diffusion
        D1 = self.D01*(1-total_pop)**self.a1
        D2 = self.D02*(1-total_pop)**self.a2
        
        # heaviside function   
        for i in range(D1.data.size):
            if c1.data.flat[i] + c2.data.flat[i] >= 1:
                D1.data.flat[i] = 0
                D2.data.flat[i] = 0
        
        diff_1 = D1*c1.gradient(bc = self.bc)
        diff_2 = D2*c2.gradient(bc = self.bc) 
        
        rhs[0] = diff_1.divergence(bc=self.bc) + self.g1*c1*(1-total_pop) + self.e1*c12
        rhs[1] = diff_2.divergence(bc=self.bc) + self.g2*c2*(1-total_pop) + self.e2*c12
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
            
            total_pop = c1 + c2
            c12 = c1*c2
            
            D1 = D01*(1-total_pop)**a1
            D2 = D02*(1-total_pop)**a2
            
            for i in range(D1.size):
                if c1.flat[i] + c2.flat[i] >= 1:
                    D1.flat[i] = 0
                    D2.flat[i] = 0
            
            rhs[0] = divergence_u(D1*gradient_u(c1)) + g1*c1*(1-total_pop) + e1*c12
            rhs[1] = divergence_u(D2*gradient_u(c2)) + g2*c2*(1-total_pop) + e2*c12
            return (rhs)
        return pde_rhs
    

class ThreeStrainPDE(pde.PDEBase):
    def __init__(self, params):
        # Parameters for reaction-diffusion of bacteria
        self.D01 = params.get('D01')
        self.D02 = params.get('D02')
        self.D03 = params.get('D03')

        self.g1 = params.get('g1')
        self.g2 = params.get('g2')
        self.g3 = params.get('g3')

        self.e12 = params.get('e12')
        self.e13 = params.get('e13')
        self.e21 = params.get('e21')
        self.e23 = params.get('e23')
        self.e31 = params.get('e31')
        self.e32 = params.get('e32')

        self.a1 = params.get('a1')
        self.a2 = params.get('a2')
        self.a3 = params.get('a3')
        
        self.bc_x = params.get('bc_x')
        self.bc_y = params.get('bc_y')
        
        self.bc = [self.bc_x, self.bc_y]
            
    def evolution_rate(self, state, t=0):
        # get current states
        c1, c2, c3 = state
        rhs = state.copy()
        
        c12 = c1*c2
        c23 = c2*c3
        c31 = c3*c1
        
        total_pop = c1+c2+c3
        
        # Calculate diffusion
        D1 = self.D01*(1-total_pop)**self.a1
        D2 = self.D02*(1-total_pop)**self.a2
        D3 = self.D03*(1-total_pop)**self.a2
        
        # heaviside function   
        for i in range(D1.data.size):
            if total_pop.data.flat[i] >= 1:
                D1.data.flat[i] = 0
                D2.data.flat[i] = 0
                D3.data.flat[i] = 0
        '''
        diff_1 = D1*c1.gradient(bc = self.bc)
        diff_2 = D2*c2.gradient(bc = self.bc) 
        diff_3 = D3*c3.gradient(bc = self.bc)
        
        rhs[0] = diff_1.divergence(bc=self.bc) + self.g1*c1*(1-total_pop) + self.e12*c12 + self.e13*c31
        rhs[1] = diff_2.divergence(bc=self.bc) + self.g2*c2*(1-total_pop) + self.e21*c12+ self.e23*c23
        rhs[2] = diff_3.divergence(bc=self.bc) + self.g3*c3*(1-total_pop) + self.e31*c31 + self.e32*c23
        '''
        div_1 = D1*c1.laplace(bc = self.bc) + c1.gradient(bc=self.bc) @ D1.gradient(bc=self.bc)
        div_2 = D2*c2.laplace(bc = self.bc) + c2.gradient(bc=self.bc) @ D2.gradient(bc=self.bc)
        div_3 = D3*c3.laplace(bc = self.bc) + c3.gradient(bc=self.bc) @ D3.gradient(bc=self.bc)
        
        rhs[0] = div_1 + self.g1*c1*(1-total_pop) + self.e12*c12 + self.e13*c31
        rhs[1] = div_2 + self.g2*c2*(1-total_pop) + self.e21*c12+ self.e23*c23
        rhs[2] = div_3 + self.g3*c3*(1-total_pop) + self.e31*c31 + self.e32*c23
        return rhs
        
    def _make_pde_rhs_numba(self, state):
        """ the numba-accelerated evolution equation """
        # make attributes locally available
        D01 = self.D01
        D02 = self.D02
        D03 = self.D03
        
        a1 = self.a1
        a2 = self.a2
        a3 = self.a3
        
        g1 = self.g1
        g2 = self.g2
        g3 = self.g3
        
        e12 = self.e12
        e13 = self.e13
        e21 = self.e21
        e23 = self.e23
        e31 = self.e31
        e32 = self.e32
                        
        # create operators
        #divergence_u = state.grid.make_operator("divergence", bc=self.bc)
        gradient_u = state.grid.make_operator("gradient", bc=self.bc)
        laplace_u = state.grid.make_operator("laplace", bc=self.bc)
        dot_u = pde.VectorField(state.grid).make_dot_operator()
        
        @jit
        def pde_rhs(state_data, t=0):
            """ compiled helper function evaluating right hand side """
            # get current states
            c1, c2, c3 = state_data
            rhs = np.empty_like(state_data)
            
            c12 = c1*c2
            c23 = c2*c3
            c31 = c3*c1
            
            total_pop = c1+c2+c3
            
            # Calculate diffusion
            D1 = D01*(1-total_pop)**a1
            D2 = D02*(1-total_pop)**a2
            D3 = D03*(1-total_pop)**a3
            
            # heaviside function
            for i in range(D1.size):
                if total_pop.flat[i] >= 1:
                    D1.flat[i] = 0
                    D2.flat[i] = 0
                    D3.flat[i] = 0
            '''
            rhs[0] = divergence_u(D1*gradient_u(c1)) + g1*c1*(1-total_pop) + e12*c12 + e13*c31
            rhs[1] = divergence_u(D2*gradient_u(c2)) + g2*c2*(1-total_pop) + e21*c12+ e23*c23
            rhs[2] = divergence_u(D3*gradient_u(c3)) + g3*c3*(1-total_pop) + e31*c31 + e32*c23
            '''
            div_1 = D1*laplace_u(c1) + dot_u(gradient_u(c1), gradient_u(D1))
            div_2 = D2*laplace_u(c2) + dot_u(gradient_u(c2), gradient_u(D2))
            div_3 = D3*laplace_u(c3) + dot_u(gradient_u(c3), gradient_u(D3))
            
            rhs[0] = div_1 + g1*c1*(1-total_pop) + e12*c12 + e13*c31
            rhs[1] = div_2 + g2*c2*(1-total_pop) + e21*c12+ e23*c23
            rhs[2] = div_3 + g3*c3*(1-total_pop) + e31*c31 + e32*c23
            return (rhs)
        return pde_rhs