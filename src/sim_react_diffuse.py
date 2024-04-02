'''
@File    :   Untitled-1
@Time    :   2024/03/27 18:02:26
@Author  :   Vy Nguyen 
@Desc    :   None
'''
''
import pde
import numpy as np
from skimage.draw import disk
import random
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
from microfilm import microplot


class ReactDiffusePDE(pde.PDEBase):
    def __init__(self, params):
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
        c1, c2 = state
        
        rhs = state.copy()
        
        D1 = self.D01*(1-c1-c2)**self.a1
        D2 = self.D02*(1-c1-c2)**self.a2*(1-c1-c2)
                
        D1.data[np.where(c1.data + c2.data >= 1)] = 0
        D2.data[np.where(c1.data + c2.data >= 1)] = 0
        
        #diff_1 = D1*c1.laplace(bc=self.bc) + D1.gradient(bc=self.bc).dot(c1.gradient(bc=self.bc))
        #diff_2 = D2*c2.laplace(bc=self.bc) + D2.gradient(bc=self.bc).dot(c2.gradient(bc=self.bc))

        diff_1 = D1*c1.gradient(bc = self.bc)
        diff_2 = D2*c2.gradient(bc = self.bc) 
        
        rhs[0] = diff_1.divergence(bc=self.bc) + self.g1*c1*(1-c1-c2) + self.e1*c1*c2
        rhs[1] = diff_2.divergence(bc=self.bc) + self.g2*c2*(1-c1-c2) + self.e2*c1*c2
        return rhs

def init_density(ymax, xmax, radius, dx, p1 = 0.5):
    """Function to generate initial state for range expansion with two species.
    This function outputs 2 arrays with a circle in the center of each array.
    Entries in the circle will be assigned as 1 in the first array with probability p1 or 1 in the second array with probability (1-p1)
    A fine mesh is then applied to the arrays with descritization dx
    
    Parameters
    ----------
    ymax : int
        Length of array in the y direction
    xmax : int
        Length of array in the x direction
    radius : int
        Radius of circle
    dx : float
        Change in spatial directions to create mesh
    p1 : float, optional
        Probability that pixel in circle will be assigned to first array, by default 0.5
    """    ''''''
    mask1 = np.zeros(shape=(ymax,xmax))
    mask2 = np.zeros(shape=(ymax,xmax))
    
    rr2, cc2 = disk((ymax//2, xmax//2), radius)
    
    for r, c in zip(rr2,cc2):
        rv = random.random()
        if rv < p1:
            mask1[r, c] = 1
        else:
            mask2[r,c] = 1
    
    grid_x, grid_y = np.meshgrid(np.linspace(0, ymax, int(ymax/dx)), np.linspace(0, xmax, int(xmax/dx)), indexing='ij')

    interp1 = map_coordinates(mask1, [grid_x, grid_y], mode='nearest', order=0)
    interp2 = map_coordinates(mask2, [grid_x, grid_y], mode='nearest', order=0)
    return(interp1, interp2)

# Parameters
xmax = 100
ymax = 100

p1 = 0.5 # proportion of strain 1 compared to strain 2
dx = 0.01
radius = 20

t_range = 10
dt = 1e-3


params = {'D01': 0.001,\
          'D02' : 0.001,\
          'g1': 10,\
          'g2': 10,\
          'e1': 0,\
          'e2': 0,\
          'a1': 1,\
          'a2': 1,\
          'bc_x' : "value",\
          'bc_y' : "value"\
          }

print('Generating initial conditions...')
# Initial conditions
c1, c2 = init_density(ymax, xmax, radius, dx=dx, p1=p1)

print('Generating grid and fields...')
grid = pde.CartesianGrid([[0, ymax], [0, xmax]], [ymax/dx, xmax/dx])
field1 = pde.ScalarField(grid,data=c1)
field2 = pde.ScalarField(grid,data=c2)
state = pde.FieldCollection([field1, field2])

# Simulate PDE
print('Defining pde...')
eq = ReactDiffusePDE(params)

#storage = pde.MemoryStorage()
print('Solving...')
result = eq.solve(state,t_range=t_range,dt=dt, solver='explicit_mpi', adaptive=True)

if result is not None:  # restrict the output to the main node
    fig, ax = plt.subplots()
    composite = microplot.microshow(images = [result.data[0], result.data[1]],
                                    cmaps=['pure_green', 'pure_red'],
                                    dpi=600,
                                    ax=ax
                                    )
    plt.show()
   #result.plot()