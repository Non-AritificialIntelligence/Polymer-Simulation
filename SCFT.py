import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import pandas as pd
import sqlite3

Database_Path = r'C:\Users\clive\Desktop\GitHub\Lamellar Formation in Copolymers\Power BI data.db'

np.random.seed(20)

# Constants
Re = 1
Nx = 256        # System grid
N = 64          # Polymer grid
max_it = 10000
alpha = 0.1
Nchi = 15

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Defining functions

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def diffusion(q, q_dagger, omega_a, omega_b, k, Delta_s):
    #iterate for s < 1/2
    for m in range(1, N//2):
        # Compute the prefactor in real space for omega_a
        pot_factor = np.exp(-omega_a * Delta_s / 2)
        
        # Transform to Fourier space
        q_fft = np.fft.fft(q[:, m-1] * pot_factor)
        
        # Diffusion step
        q_fft *= np.exp(-k**2 * Delta_s / 6)
        
        # Inverse FFT
        q[:, m] = np.real(np.fft.ifft(q_fft))
        
        # again apply prefactor
        q[:, m] *= pot_factor
    
        # Repeat similar steps for q_dagger with omega_b
        pot_factor_dagger = np.exp(-omega_b * Delta_s / 2)
        q_dagger_fft = np.fft.fft(q_dagger[:, -m] * pot_factor_dagger)
        q_dagger_fft *= np.exp(-k**2 * Delta_s / 6)
        q_dagger[:, -m - 1] = np.real(np.fft.ifft(q_dagger_fft))
        q_dagger[:, -m - 1] *= pot_factor_dagger
        q_dagger[-1, m] = q_dagger[0, m]
        
    #repeat for s < 1/2
    for m in range(N//2, N):
        pot_factor = np.exp(-omega_b * Delta_s / 2)
        q_fft = np.fft.fft(q[:, m - 1] * pot_factor)
        q_fft *= np.exp(-k**2 * Delta_s / 6)
        q[:, m] = np.real(np.fft.ifft(q_fft))
        q[:, m] *= pot_factor

        pot_factor_dagger = np.exp(-omega_a * Delta_s / 2)
        q_dagger_fft = np.fft.fft(q_dagger[:, -m] * pot_factor_dagger)
        q_dagger_fft *= np.exp(-k**2 * Delta_s / 6)
        q_dagger[:, -m - 1] = np.real(np.fft.ifft(q_dagger_fft))
        q_dagger[:, -m - 1] *= pot_factor_dagger
        q_dagger[-1, m] = q_dagger[0, m]
        
    return q, q_dagger

def derive_density(q, q_dagger):
    Phi_A_values = np.sum(q[:, :N//2] * q_dagger[:, :N//2], axis=1)
    Phi_B_values = np.sum(q[:, N//2:] * q_dagger[:, N//2:], axis=1)
    
    norm = Phi_A_values + Phi_B_values
    Phi_A_values /= norm
    Phi_B_values /= norm
    
    return Phi_A_values, Phi_B_values


def mod_Picard(Phi_A_values, Phi_B_values, omega_a, omega_b, alpha, Nchi):
    omega_m_old = omega_a - omega_b
    omega_p_old = omega_a + omega_b
    
    omega_m_new = omega_m_old + alpha * (-Nchi * (Phi_A_values - Phi_B_values) - omega_m_old)
    omega_p_new = omega_p_old + alpha * (Nchi * (Phi_A_values + Phi_B_values - 1))
    
    omega_a = (omega_p_new + omega_m_new) / 2
    omega_b = (omega_p_new - omega_m_new) / 2
        
    return omega_a, omega_b, omega_m_new, omega_m_old, omega_p_new, omega_p_old

def perform_iteration(L, Nchi):
    #set grid
    Delta_x = L / Nx
    Delta_s = 1 / (N-1)
    x = np.linspace(0, L, Nx, endpoint = False)
    k = np.fft.fftfreq(Nx, d=Delta_x) * 2 * np.pi  # wave numbers
    
    # Initialize omega and q, q_dagger
    omega_a = 5 * np.cos(2 * np.pi * x / L)
    omega_b = -omega_a
    q = np.ones((Nx, N))
    q_dagger = np.ones((Nx, N))
    
    #perform Picard iteration 
    for num_it in range(max_it):
        q, q_dagger = diffusion(q, q_dagger, omega_a, omega_b, k, Delta_s)                  #derive propagators equation based on fields
        Phi_A_values, Phi_B_values = derive_density(q, q_dagger)                            #derive densities based on propagators
        omega_a, omega_b, omega_m_new, omega_m_old, omega_p_new, omega_p_old = mod_Picard(  #derive new fields based on densities and old fields
            Phi_A_values, Phi_B_values, omega_a, omega_b, alpha, Nchi
        )
        
        # convergence check
        if (np.max(np.abs(omega_m_new - omega_m_old)) < 1e-6 and
            np.max(np.abs(omega_p_new - omega_p_old)) < 1e-6):
            print(f'converged w {num_it} iterations')
            break
        
    else:
        print(f'did not converge')
    
    #calculate free energy
    V = L
    SCPF = np.sum(q[:,5] * q_dagger[:,5]) * L / Nx                                          #s=5 chosen arbitrary
    Delta_f = -np.log(SCPF/V) + 1/V * L * (Nchi * np.sum(Phi_A_values[:] * Phi_B_values[:]) 
                    - np.sum(omega_a[:] * Phi_A_values[:]) - np.sum(omega_b[:] * Phi_B_values[:])) / Nx
    
    return x, Phi_A_values, Phi_B_values, omega_a, omega_b, omega_m_new, omega_p_new, Delta_f, q, q_dagger


def quadratic_fct(L, a, b, c):

    return a * L**2 + b * L + c


def quadratic_fit(L_array, L_smooth, Delta_f_values):
    
    Delta_f_array = np.array(Delta_f_values)
    
    popt,_ = curve_fit(quadratic_fct, L_array, Delta_f_array)
    a, b, c = popt
    
    Natural_L = -b / (2*a)
    
    Delta_f_smooth = quadratic_fct(L_smooth, a, b, c)
    
    return Natural_L, Delta_f_smooth
    
    

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Run simulation for studies of the system

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# First: run simulation for various repulsion strengths and fixed system size to study probability distributions

def run_for_var_Nchi():
        
    L = 2
    Nchi_values = [20, 25]
    
    # Create a figure with two subplots
    fig1, axes1 = plt.subplots(2, 1, figsize=(8, 6))
    fig2, axes2 = plt.subplots(2, 1, figsize=(8, 6))
    
    Phi_A_global = []
    Phi_B_global = []
    p_0_global = []
    p_f_global = []
    
    for Nchi in Nchi_values:
        # Perform SCFT iteration for each Nchi value
        x, Phi_A_values, Phi_B_values, omega_a, omega_b, omega_m_new, omega_p_new, Delta_f, q, q_dagger = perform_iteration(L, Nchi)
        
        # plot probability densities 
        
        axes2[0].set_title('Equilibrated Probability Densities')
        axes2[0].plot(x, Phi_A_values, label=f'$N\chi$ = {Nchi}')
        axes2[0].set_ylabel(r'$\phi_A(x)$')
        axes2[0].grid()
        axes2[0].set_ylim(0,1)
        axes2[0].legend()
        
        axes2[1].plot(x, Phi_B_values, label=f'$N\chi$ = {Nchi}')
        axes2[1].set_ylabel(r'$\phi_B(x)$')
        axes2[1].set_xlabel(r'$x/R_e$')
        axes2[1].grid()
        axes2[1].set_ylim(0,1)
        axes2[1].legend()
        
        Phi_A_global.append(Phi_A_values)
        Phi_B_global.append(Phi_B_values)
        
        # Initialize lists to store probabilities for A-end (s=0) and junction point (s=f)
        p_0_values = []
        p_f_values = []
        
        # f is the junction point, i.e., N/2 for s = 1/2
        f_idx = N // 2
        
        # Single Chain Partition Function
        SCPF = np.sum(q[:,0] * q_dagger[:, 0]) * L / Nx
   
        # Loop over all positions in space
        for i in range(len(x)):
            # Probability for A-end (s=0) at position x[i]
            p_0 = (q[i, 0] * q_dagger[i, 0]) / SCPF
            
            # Probability for junction point (s=f) at position x[i]
            p_f = (q[i, f_idx] * q_dagger[i, f_idx] + q[i, f_idx-1] * q_dagger[i, f_idx-1] ) / (SCPF * 2)
            
            # Store probabilities
            p_0_values.append(p_0)
            p_f_values.append(p_f)
        
        
        p_0_global.append(p_0_values)
        p_f_global.append(p_f_values)

        # Plot the results for p_0 in the first subplot
        axes1[0].plot(x, p_0_values, label=f'$N\chi$ = {Nchi}')
        axes1[0].set_ylabel(r'$p_0(x)$')
        axes1[0].set_title('Probability of A-end')
        axes1[0].grid()
        axes1[0].legend()
        
        # Plot the results for p_f in the second subplot
        axes1[1].plot(x, p_f_values, label=f'$N\chi$ = {Nchi}')
        axes1[1].set_xlabel(r'$x/R_e$')
        axes1[1].set_ylabel(r'$p_f(x)$')
        axes1[1].grid()
        axes1[1].set_title('Probability of Junction Point')
        axes1[1].legend()    
        
    fig1.subplots_adjust(hspace=0.3)
    fig2.subplots_adjust(hspace=0.2)
    
    plt.show()
    
    # ----------------------------------------------------------
    # Data pipeline: from Python over SQL to Power BI
    # ----------------------------------------------------------
    
    rows = []           #flat lists
    
    for i, Nchi in enumerate(Nchi_values):
        Phi_A = Phi_A_global[i]
        Phi_B = Phi_B_global[i]
        p_0 = p_0_global[i]
        p_f = p_f_global[i]
        
        for j in range(len(x)):
            rows.append({
                'L': L,
                'Nchi': Nchi,
                'x': x[j],
                'Phi_A': Phi_A[j],
                'Phi_B': Phi_B[j],
                'p_0': p_0[j],
                'p_f': p_f[j],
            })
            
    df_pipeline = pd.DataFrame(rows)
    
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS SCFT_results (
            L REAL,
            Nchi REAL,
            x REAL,
            Phi_A REAL,
            Phi_B REAL,
            p_0 REAL,
            p_f REAL
        )
    ''')
    conn.commit()
    
    for Nchi in Nchi_values:
        cursor.execute('DELETE FROM SCFT_results WHERE Nchi = ?', (Nchi,))
    conn.commit()
    
    df_pipeline.to_sql('SCFT_results', conn, if_exists='append', index = False)
    conn.close()
    
    return x, Nchi, Phi_A_global, Phi_B_global, p_0_global, p_f_global



# Second: run simulation for various system sizes to determine natural system size dependent on minimal free energy

def determine_min_Delta_f():
    
    L_values = np.arange(1.2, 1.71, 0.1)
    L_array = np.array(L_values)
    L_smooth = np.linspace(L_array.min(), L_array.max(), 200)

    Nchi_values = [15, 20, 25]
    Delta_f_global = []
    Delta_f_smooth_global = []
    plt.figure(figsize=(8, 5))
    
    Natural_L_values = []
    
    for i, Nchi in enumerate(Nchi_values):
        
        Delta_f_values = []
        for L in L_values:
            
            x, Phi_A_values, Phi_B_values, omega_a, omega_b, omega_m_new, omega_p_new, Delta_f, q, q_dagger = perform_iteration(L, Nchi)
            Delta_f_values.append(Delta_f)

        Natural_L, Delta_f_smooth = quadratic_fit(L_array, L_smooth, Delta_f_values)
        
        color = f'C{i}'
        
        plt.plot(L_values, Delta_f_values, label = f'$N\chi$ = {Nchi} simulation', marker = 'x', linestyle = 'none', color = color)
        plt.plot(L_smooth, Delta_f_smooth, label = f'$N\chi$ = {Nchi} fit')
        plt.axvline(x=Natural_L, color=color, linestyle='--', alpha=0.6)
        
        Delta_f_global.append(Delta_f_values)
        Delta_f_smooth_global.append(Delta_f_smooth)
        
        print(f'for $N\chi$ = {Nchi}: natural system size = {Natural_L}')
        
        Natural_L_values.append(Natural_L)
        
    plt.grid()
    plt.xlabel('System Size $L$')
    plt.ylabel(r'Free Energy $\Delta f$')
    plt.title('Free Energy for Different Incompatibilites')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
    plt.subplots_adjust(right=0.75, left=0.1, top=0.9, bottom=0.12)
    plt.show()
    
    # ----------------------------------------------------------
    # Unified Data Pipeline: Merging Simulation & Fit Data cleanly for Power BI
    # ----------------------------------------------------------
    combined_rows = []
    
    for i, Nchi in enumerate(Nchi_values):
        Delta_f_sim = Delta_f_global[i]
        Delta_f_smooth = Delta_f_smooth_global[i]
        
        # 1. Add the coarse simulation data points
        for j in range(len(L_values)):
            combined_rows.append({
                'L': L_values[j],
                'Nchi': Nchi,
                'Delta_f': Delta_f_sim[j],
                'Delta_f_smooth': None,
                'Natural_L': Natural_L_values[i]
            })
            
        # 2. Add the 200 smooth fit line points
        for k in range(len(L_smooth)):
            combined_rows.append({
                'L': L_smooth[k],
                'Nchi': Nchi,
                'Delta_f': None,
                'Delta_f_smooth': Delta_f_smooth[k],
                'Natural_L': Natural_L_values[i]
            })
            
    df_pipeline = pd.DataFrame(combined_rows)
    
    cursor = conn.cursor()
    
    cursor.execute('DROP TABLE IF EXISTS Delta_f_combined_results')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Delta_f_combined_results (
            L REAL,
            Nchi REAL,
            Delta_f REAL,
            Delta_f_smooth REAL,
            Natural_L REAL
        )
    ''')
    conn.commit()
    
    df_pipeline.to_sql('Delta_f_combined_results', conn, if_exists='append', index=False)
    conn.close()
    
    return L_values, Delta_f_values, Delta_f_smooth, Natural_L_values


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# run code

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


if __name__ == '__main__':
    
    conn = sqlite3.connect(Database_Path)
    x, Nchi, Phi_A_global, Phi_B_global, p_0_global, p_f_global = run_for_var_Nchi()
    
    conn = sqlite3.connect(Database_Path)
    L_values, Delta_f_values, Delta_f_smooth, Natural_L_values = determine_min_Delta_f()


