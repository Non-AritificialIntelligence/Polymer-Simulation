# Numerical Simulation Lamellar Formation in Diblock Copolymer Melt via two Different Techniques

## Overview

This project uses two different numerical approaches for the simulation of the same system. Interestingly, both procedures yield different insights into the system and complement each other. 

## Numerical Techniques

* **Self Consistent Field Theory (SCFT)**: commonly used in engineering and material science
* **Pseudospectral Method**: solves our partial differential equation that has a similar structure as the Black-Scholes equation, used in financial mathematics
* **Markov Chain Monte-Carlo (MCMC)**: solves high-dimensional problems and satisfies detailed balance

## Features 

Corresponding to our both used procedures, the work is divided into two part. The first part using SCFT is completed and minimizes the free energy to determine the natural length of a lamellar period. The second part is still in progress and uses MCMC to study the diffusion of a single chain. This will reveal insights into the diffusion in different dimensions.

## Run Code

* Part 1: Ensure "numpy", "matplotlib.pyplot" and "scipy" are installed. "run_for_var_Nchi()" yields probability distributions for various repulsion strengths. "determine_min_Delta_f()" prints the natural system size.