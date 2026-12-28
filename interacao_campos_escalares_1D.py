import scipy
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt


dt = 1e-3                   # time step
dt2=dt**2                   #time step square
dt_2 = dt/2                # half the time step
T0 = 0                      # initial time
TF = 10                     # final time
T = np.arange(T0,TF,dt)     # time's list


dx = 2*1e-2                  # spatial step
dx2 = dx**2                 # spatial step square
dx_2 = dx/2                  # half spatial step
X0 = -20                    # initial position
XF = 20                     # final position
X = np.arange(X0,XF,dx)  # position's list

M_1 = 0.0        # coefficient of the field 1 term, related to the shape of the graph

M_2 = 0.0          # coefficient of the field 2 term, related to the shape of the graph

C_1 = 1     # coefficient of the second derivative with respect to x, related to the velocity of the field one

C_2 = 1    # coefficient of the second derivative with respect to x, related to the velocity of the field two

# Coupling coefficients

LAMBDA_1 = 0.5

LAMBDA_2 = 0.5      

LAMBDA_3 = 1       # coupling constant number three


x_inicial = 0

x_final = 0

# Defining the gaussian corresponding to the field in the initial instant 

#field one

MU_1 = 0.0                # mean of the gaussian

STD_DEV_1 = 0.1          # standard deviation of the gaussian

# field two

MU_2 = 10.0                # mean of the gaussian

STD_DEV_2 = 0.1          # standard deviation of the gaussian


INITIAL_T_DERIVATIVE_field_one = 2        # initial conditions of the time derivative of phi. If it's equal to one, the initial time derivative is zero for all points. If its two, the initial time derivative is the same as of a wave propagating right 

INITIAL_T_DERIVATIVE_field_two = 3        # initial conditions of the time derivative of phi. If it's equal to one, the initial time derivative is zero for all points. If its two, the initial time derivative is the same as of a wave propagating right 



def potential(field_1,field_2):

    potential_1 = []

    potential_2 = []

    for phi_1,phi_2 in zip(field_1,field_2):

        pot_1 = (LAMBDA_1/6)*phi_1**3 + (LAMBDA_3/12)*phi_1*(phi_2**2)

        pot_2 = (LAMBDA_2/6)*phi_2**3 + (LAMBDA_3/12)*phi_2*(phi_1**2)  

        potential_1.append(pot_1)

        potential_2.append(pot_2)

    return potential_1,potential_2

def initial_condition_time_derivative(phi_1,phi_2):

    p_t_list_1 = []

    p_t_list_2 = []

    mu = MU_1

    std_dev = STD_DEV_1

    if INITIAL_T_DERIVATIVE_field_one == 1:

        p_t_list_1=np.zeros(len(phi_1))   # time derivative of phi is zero for all points x

    if INITIAL_T_DERIVATIVE_field_one == 2:

        for i,phi in enumerate(phi_1):

            c = np.sqrt(C_1)
            
            p_t  = c*phi* (X[i]- mu)/(std_dev**2)          # wave propagating to the right (positive value) 

            p_t_list_1.append(p_t)

    # Condition for the second field

    mu = MU_2

    std_dev = STD_DEV_2

    if INITIAL_T_DERIVATIVE_field_two == 1:

            p_t_list_2 = np.zeros(len(phi_2))   # time derivative of phi is zero for all points x

    if INITIAL_T_DERIVATIVE_field_two == 2:

            for i,phi in enumerate(phi_2):

                c = np.sqrt(C_2)
            
                p_t  = c* phi*(X[i]- mu)/(std_dev**2)         # wave propagating to the right (positive value) 

                p_t_list_2.append(p_t)

    if INITIAL_T_DERIVATIVE_field_two == 3: 

            for i,phi in enumerate(phi_2):

                c = np.sqrt(C_2)
            
                p_t  = -c*phi* (X[i]- mu)/(std_dev**2)          # wave propagating to the left (negative value) 

                p_t_list_2.append(p_t)

    return p_t_list_1,p_t_list_2


def inital_field():  
    
    phi_1 = []                   # gives the value of the field 1 in each position x

    phi_2 = []

    for x in X:
       
        phi_1.append(scipy.stats.norm.pdf(x,loc = MU_1, scale = STD_DEV_1 ))         # the initial field phi(x,0) is a gaussian with MU mean and STD_DEV standard deviation

        phi_2.append(scipy.stats.norm.pdf(x,loc = MU_2, scale = STD_DEV_2 ))         # the initial field phi(x,0) is a gaussian with MU mean and STD_DEV standard deviation

    return phi_1,phi_2
    

def second_derivative_x(phi,i):

    # dx2 is dx**2 which means (dx)^2 

    if i ==0:
        
        d_2_phi_x = (-2*phi[i]+phi[i+1])/dx2 

    elif i == (len(phi)-1):
        
        d_2_phi_x= (-2*phi[i]+ phi[i-1])/dx2

    else:
       
        d_2_phi_x=(phi[i-1]-2*phi[i]+phi[i+1])/dx2

    return d_2_phi_x

def second_derivative_t(phi_1,phi_2):

    d_t_2_phi_1_values= []

    d_t_2_phi_2_values= []

    pot_1, pot_2 = potential(phi_1,phi_2)

    for i,phi_1_x in enumerate(phi_1):

        d_x_2_phi = second_derivative_x(phi_1,i)

        d_t_2_phi= C_1*d_x_2_phi -(M_1**2)* phi_1_x - pot_1[i] # EDP obtained 

        d_t_2_phi_1_values.append(d_t_2_phi)

    for i,phi_2_x in enumerate(phi_2):
    
        d_x_2_phi = second_derivative_x(phi_2,i)
    
        d_t_2_phi= C_2*d_x_2_phi - (M_2**2)*phi_2_x - pot_2[i] # EDP obtained 
    
        d_t_2_phi_2_values.append(d_t_2_phi)


    return np.array(d_t_2_phi_1_values), np.array(d_t_2_phi_2_values)

def leapfrog(phi_1,p_t_initial_f1,phi_2,p_t_initial_f2):             # leapfrog method applied to the time diferential

    d_t_2_f1,d_t_2_f2 = second_derivative_t(phi_1,phi_2)

        
    p_t_half_f1 = p_t_initial_f1 + dt_2* (d_t_2_f1)

    p_t_half_f2 = p_t_initial_f2 + dt_2* (d_t_2_f2)


    phi_next_f1 = phi_1 + dt*p_t_half_f1

    phi_next_f2 = phi_2 + dt*p_t_half_f2

    phi_next_f1[-1], phi_next_f1[0], phi_next_f2[-1], phi_next_f2[0] = 0,0,0,0          # boundary  conditions


    d_t_2_f1,d_t_2_f2 = second_derivative_t(phi_next_f1,phi_next_f2)

    d_t_2_f1 = np.array(d_t_2_f1)

    d_t_2_f2 = np.array(d_t_2_f2)

    
    p_t_f1 = p_t_half_f1 + dt_2 * (d_t_2_f1)
    
    p_t_f2 = p_t_half_f2 + dt_2 * (d_t_2_f2)

    p_t_f1[-1], p_t_f1[0],p_t_f2[-1], p_t_f2[0] = 0,0,0,0

    return phi_next_f1, p_t_f1,phi_next_f2, p_t_f2


    
def main():

    phi_1,phi_2 = inital_field()      # field at the initial instant 

    phi_1= np.array(phi_1)

    phi_2= np.array(phi_2)

    p_t_f1,p_t_f2 = initial_condition_time_derivative(phi_1,phi_2)     # p_t is the first time derivative of the field

    field_1= [phi_1]        # list with the field one at each instant

    field_2= [phi_2]        # list with the field at each instant

    for t in T:

        phi_1,p_t_f1,phi_2,p_t_f2 = leapfrog(phi_1, p_t_f1,phi_2,p_t_f2)

        field_1.append(phi_1)

        field_2.append(phi_2) 

    for i,t in enumerate(T[::-1000]):

        fig,(ax1,ax2) = plt.subplots(2,1,figsize=(8,6),sharex=True)
        fig.suptitle(f"Tempo {t} segundos")

        ax1.plot(X,field_1[(len(field_1) - i*1000 -1)],label = "Field 1")
        ax1.set_xlabel("Position x")
        ax1.set_ylabel("Field")
        ax1.set_title("Field one")

        ax2.plot(X,field_2[(len(field_2) - i*1000 -1)],label = "Field 2")
        ax2.set_xlabel("Position x")
        ax2.set_ylabel("Field")
        ax2.set_title("Field two")

        plt.tight_layout()

        

    plt.figure()
    plt.plot(X, field_1[0])
    plt.plot(X, field_2[0])
    plt.title("Tempo 0 segundos")
    

    plt.show()

main()


