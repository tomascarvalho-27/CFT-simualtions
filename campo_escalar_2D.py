import scipy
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
X0 = -10                    # initial position
XF = 10                     # final position
X = np.arange(X0,XF,dx)  # position's list

dy = 2*1e-2                  # spatial step
dy2 = dx**2                 # spatial step square
dy_2 = dx/2                  # half spatial step
y0 = -10                    # initial position
yF = 10                     # final position
y = np.arange(X0,XF,dx)  # position's list

M = 0.4        # coefficient of the field term, related to the shape of the graph

LAMBDA = 1     # coefficient of the second derivative with respect to x, related to the velocity

x_inicial = 0

x_final = 0

# Defining the gaussian corresponding to the field in the initial instant 

MU = 0.0                # mean of the gaussian

STD_DEV = 0.05          # standard deviation of the gaussian


INITIAL_T_DERIVATIVE = 2        # initial conditions of the time derivative pf phi - the


def initial_condition_time_derivative(initial_field):

    if INITIAL_T_DERIVATIVE == 1:

        return  np.zeros(len(X))   # time derivative of phi is zero for all points x

    if INITIAL_T_DERIVATIVE == 2:
        p_t_list = []

        for i,g in enumerate(initial_field):

            c = np.sqrt(LAMBDA)
            
            p_t  = c* (X[i]- MU)/(STD_DEV**2)*g          # gaussian derivative 

            p_t_list.append(p_t)

        return np.array(p_t_list)

def inital_field():                     # gives the value of the field in each position x

    phi= []
    for x in X:
        phi.append(scipy.stats.norm.pdf(x,loc = MU, scale = STD_DEV ))         # phi(x,0) is a gaussian with zero mean and 0.05 standard deviation

    return phi


def second_derivative_x(phi,i):

    if i ==0:
        
        d_2_phi_x = (-2*phi[i]+phi[i+1])/dx2 

    elif i == (len(phi)-1):
        
        d_2_phi_x= (-2*phi[i]+ phi[i-1])/dx2

    
    else:
       
        d_2_phi_x=(phi[i-1]-2*phi[i]+phi[i+1])/dx2

    return d_2_phi_x

def second_derivative_t(phi):

    d_t_2_phi_values= []


    for i,phi_x in enumerate(phi):

        d_x_2_phi = second_derivative_x(phi,i)

        d_t_2_phi= LAMBDA*d_x_2_phi - (M**2)*phi_x                      # EDP obtained 

        d_t_2_phi_values.append(d_t_2_phi)


    return d_t_2_phi_values

def leapfrog(phi,p_t_initial):             # leapfrog method applied to the time diferential

    d_t_2 = np.array(second_derivative_t(phi))
        
    p_t_half = p_t_initial + dt_2* (d_t_2)


    phi_next = phi + dt*p_t_half

    phi_next[-1], phi_next[0] = 0,0


    d_t_2 = second_derivative_t(phi_next)

    d_t_2 = np.array(d_t_2)

    
    p_t = p_t_half + dt_2 * (d_t_2)

    p_t[-1], p_t[0] = 0,0

    return phi_next, p_t

def field_next_instant(phi, dt_phi):      # calculates the field at an instant t + dt

# phi is the field at the an instant t
# dt_phi is time derivative of the field at the instante 

    next_phi= phi+dt_phi                  

    return next_phi 

def next_time_derivative(phi, dt_phi):        # gives the value of the time derivative at an instante t + dt

    next_dt_phi=[]
    for i,d_phi in enumerate(dt_phi):       # d_phi is the time derivative of phi at the instant t in the point x_i   =  d_t_phi(x_i,t)
        n_dt_phi = dt*((phi[i-1]+2*phi[i]+phi[i+1])/(dx**2) + d_phi)
        next_dt_phi.append(dt_phi)    

    return next_dt_phi

    
def main():

    phi_0 = inital_field()        # field at the initial instant 

    phi_0 = np.array(phi_0)

    phi = phi_0

    p_t = initial_condition_time_derivative(phi_0)     # p_t is the first time derivative of the field

    fields= [phi_0]

    for t in T:

        phi,p_t = leapfrog(phi, p_t)

        fields.append(phi) 

    for i,t in enumerate(T[::-1000]):

        plt.figure()
        plt.plot(X,fields[(len(fields) - i*1000 -1)])
        plt.title(f"Tempo {t} segundos")

    plt.figure()
    plt.plot(X, fields[0])
    plt.title("Tempo 0 segundos")
    

    plt.show()

main()


