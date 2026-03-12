
# Pricing, Congestion, and Patient Routing in a Two-Hospital Service System

This project develops a stochastic simulation model of a healthcare service system with endogenous patient routing. The model integrates queueing dynamics, patient choice behavior, and pricing policies to study how congestion and pricing jointly shape demand allocation across hospitals.

The goal of the project is to understand how pricing differences and capacity constraints influence patient routing, waiting times, system utilization, and access outcomes in decentralized healthcare systems.

The framework combines tools from **operations research**, **queueing theory**, and **discrete choice modeling** to analyze efficiency–equity tradeoffs in healthcare service systems.

---

# Research Motivation

Healthcare systems frequently operate under significant capacity constraints while patients retain some freedom to choose among providers. These choices depend on multiple factors:

- treatment quality
- financial cost
- expected waiting time

Because waiting times depend on congestion, patient routing decisions and system congestion interact dynamically.

Understanding this interaction is important for both:

* operational efficiency
* equitable access to care

This project studies how **hospital pricing and congestion jointly determine patient routing behavior and system performance**.

---

# Model Overview

The system consists of **two hospitals** competing for arriving patients.

Patients arrive according to a **Poisson process** with rate

λ

Each hospital has:

- service rate μ_k
- capacity K_k
- quality parameter q_k
- price p_k

Service times are exponentially distributed, so the system evolves as a **continuous-time Markov chain (CTMC)** over the state space

(i, j)

where

- i = number of patients at hospital 1
- j = number of patients at hospital 2

---

# Patient Choice Model

Patients evaluate hospitals using a utility function

U_k = q_k − p_k − β W_k

where

- q_k = treatment quality
- p_k = price
- W_k = expected waiting time
- β = waiting-time sensitivity

Expected waiting time is approximated by

W_k = n_k / μ_k

Patients choose hospitals according to a **logit choice model**

P(k) = exp(U_k) / (exp(U_1) + exp(U_2))

This allows routing to depend probabilistically on both price and congestion.

---

# Key Features of the Model

### CTMC healthcare queue

The hospital system is modeled as a continuous-time Markov chain with stochastic arrivals and service completions.

### Endogenous patient routing

Patients choose hospitals based on utility that depends on price and congestion.

### Heterogeneous patients

Two patient classes are included:

- **Class A:** lower waiting-time sensitivity
- **Class B:** higher waiting-time sensitivity

### Congestion pricing

The model allows hospital prices to increase with occupancy:

p_k^eff = p_k + α_k n_k

### Fairness metrics

The simulation tracks class-specific outcomes including

- waiting time
- admission rates
- access gaps between patient classes

---

# Repository Structure

project/

src/
complete_two_hospital_ctmc.py

figures/
price_vs_share.png
arrival_vs_occupancy.png
pricing_heatmap.png
policy_comparison.png
fairness_comparison.png
routing_phase_diagram.png

outputs/
price_sweep.csv
arrival_sweep.csv
policy_comparison.csv
fairness_comparison.csv

paper/
main.tex
refs.bib

---

# Main Simulation Results

The simulation results highlight several patterns.

### Pricing strongly affects patient routing

Small price differences can generate large shifts in patient demand between hospitals.

### Higher demand increases congestion

As arrival rates increase, average occupancy rises and waiting times become a major component of patient utility.

### Congestion pricing can improve efficiency

Congestion-responsive pricing can redistribute demand across hospitals and reduce waiting times.

### Efficiency–equity tradeoff

Policies that improve overall efficiency may also generate differences in waiting times and admission rates across patient classes.

---

# Academic Context

This project connects several strands of literature:

- queueing theory
- strategic customer behavior in service systems
- healthcare operations research
- discrete choice modeling

---

# Project Status

This project represents a **solid undergraduate operations research simulation study**.

It includes:

- CTMC healthcare queue
- endogenous routing
- heterogeneous patients
- congestion pricing
- fairness metrics

---

# Possible Extensions

Future work could extend the model by:

- routing equilibrium analysis
- explicit social welfare functions
- efficiency–equity frontier analysis
- larger hospital networks
- empirical calibration using healthcare data

---

# Author

Jiayi Liu  
Rice University  
Mathematics / Operations Research
