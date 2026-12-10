# ALCF-4 nekRS Benchmark

This is the ALCF-4 benchmark for nekRS, a simulation-only benchmark using the nekRS. This document describes obtaining and running the nekRS benchmark on heterogeneous systems for ALCF-4. The general ALCF-4 benchmark run rules apply except where explicitly modified in this document and should be reviewed before running this benchmark.

## nekRS Overview

nekRS is a GPU-capable and highly scalable code for thermal-fluids simulations based on the spectral element method (SEM). For portability, the code is based on the open concurrent compute abstraction ([OCCA](https://github.com/libocca/occa)) with CUDA, HIP and SYCL backends. The code is written in C++/OCCA and leverages advances from [libParanumal](https://github.com/paranumal/libparanumal), a library of high-performance kernels for high-order discretizations, and its precursor [Nek5000](https://github.com/Nek5000/Nek5000). nekRS was a finalist for the 2023 ACM Gordon Bell Prize when coupled with a Monte Carlo neutron transport code. More details on nekRS can be found in Fischer et al., [arXiv:2104.05829](https://arxiv.org/abs/2104.05829) and the corresponding [journal reference](https://www.sciencedirect.com/science/article/pii/S0167819122000710).

nekRS solves the incompressible Navier–Stokes and energy equations for thermal transport in complex domains. The spatial discretization uses high-order spectral elements, in which the solution is represented as locally structured $N$-th order tensor-product polynomials on a set of globally unstructured curvilinear hexahedral elements, using Gauss–Lobatto–Legendre (GLL) quadrature points, which yield a diagonal mass matrix and well-conditioned operators. For smooth solutions, the high-order polynomial expansions give exponential convergence, reducing the number of unknowns ($n \approx E N^3$) needed to reach engineering tolerances. The locally structured form enables tensor-product sum factorization, resulting in $O(n)$ storage and $O(nN)$ work, with the leading-order $O(nN)$ terms cast as dense matrix-matrix products (tensor contractions) with high computational intensity.

Time advancement uses a $k$-th order backward difference (BDF) discretization (typically BDF3) with extrapolation of the advective terms (EXT3, usually at Courant number CFL≈0.5), decoupled through a fractional step method into independent substeps: hyperbolic substeps for advection, a pressure-Poisson solve (the intrinsically stiffest substep, treated with multilevel PCG or GMRES), and viscous Helmholtz solves (diagonally preconditioned conjugate gradient). The discrete systems are solved matrix-free with iterative solvers. Parallel communication relies on gather-scatter and halo exchanges via gslib (the spectral element equivalent of finite-difference halos, with a unit-depth stencil), with autotuned pairwise, crystal-router, or all-reduce exchange strategies and overlap of communication with computation. The domain is partitioned across MPI ranks with parallel recursive spectral bisection (parRSB). On GPU systems, one MPI rank runs per GPU and all data resides on the device.

## Main system components targeted

Below are the system components the benchmark is designed to stress.

* Accelerator HBM bandwidth
  * Main kernels for pressure and velocity solve via iterative algorithms such as conjugate gradient are bandwidth bound
* High-speed interconnect
  * MPI communication during time step loop dominated by Isend/Irecv

See the [nekRS performance analysis slides](./material/nekRS_performance_analysis.pdf) for more details.

## Building nekRS

The source code for nekRS is available at [this link](https://github.com/argonne-lcf/nekRS-ML/tree/alcf4). **Note:** the link points to nekRS-ML, which integrates ML capabilities into nekRS, but thhis benchmark run nekRS only (no workflow or ML training/inference components).

To build nekRS, simply execute or modify one of the build scripts provided in the top directory of the nekRS-ML repo.

For example, to build on ALCF Aurora execute

```bash
./BuildMeOnAurora
```

and to build on ALCF Polaris execute

```bash
./BuildMeOnPolaris
```

The build scripts will ask for the desired path to the install directory for nekRS. By default, nekRS is installed in the user's home directory, but users can provide the desired path as an input to the scripts.

## Running the benchmark

**Warning:** Please check on the run instructions periodically as we refine the benchmark.

The ALCF-4 nekRS benchmark is located in the [alcf4](https://github.com/argonne-lcf/nekRS-ML/tree/alcf4/examples/alcf4) example within the `alcf4` branch of the [nekRS-ML](https://github.com/argonne-lcf/nekRS-ML/tree/alcf4) repo.
Instructions along with the necessary scripts and input files are provided in the benchmark directory, but are also summarized below.

After building nekRS, `gen_run_script` in the example directory can be used to generate the input mesh and the run/submit script, called `run.sh`, as follows:

```bash
./gen_run_script <system_name> </path/to/nekRS> --nodes N --sim_nodes N
```

For example, to generate a run script for Aurora to un on 1024 nodes:

```bash
./gen_run_script aurora /flare/projects/my_project/nekRS --nodes 1024 --sim_nodes 1024
```

The run script (`run.sh`) contains three key steps:

* Precompilation of nekRS kernels: run nekRS with the `--build-only` flag to JIT-compile all OCCA kernels and populate the `.cache` directory before the timed run (rebuild the cache if the mesh size changes).
* Running nekRS: run the timed nekRS simulation on the requested nodes with one MPI rank per GPU.
* Extracting and printing FOM: the `analysis.py` script parses the nekRS output logs to compute and print the FOM for the run.

Other relevant files for the benchmark are:

* `turbChannel.par`: Contains the parameters to configure nekRS
* `turbChannel.box`: Contains the templeted mesh description for the turbulent channel flow
* `turbChannel.re2`: The binary mesh file generated by `genbox` called in `gen_run_script` given the specifications in `turbChannel.box`
* `turbChannel.usr`: Fortran routine to redestribute the mesh elements in the vertical direction to cluster by the boundaries and create skewed elements
* `turbChannel.usr`: C++ user defined functions, including specification of the initial condition.

## Figure of Merit (FOM)

**Warning:** Please check on the FOM definition periodically as we refine the benchmark.

The figure of merit is the nekRS simulation throughput, defined as:

```math
FOM_{nekRS} = \frac{N_{nodes} \times N_{steps}}{t} \quad \text{[million mesh nodes / sec]}
```

where $N_{nodes}$ is the number of GLL points in the mesh, $N_{nekRS}$ is the number of nekRS time steps performed, and $t$ is the measured time for the solve. The number of mesh nodes is measured in units of millions.

## Aurora FOMs

**Warning:** Please check on the FOMs periodically as we refine the benchmark.

Below are the $FOM_{nekRS}$ values collected on the Aurora system at ALCF. In the table, one PVC tile is considered a GPU. 

| Node count | GPU count | FOM_nekRS |
| --- | --- | --- |
| 128 | 1536 | 17336.3 |
| 256 | 3072 | 33245.1 |
| 512 | 6144 | 66886.6 |
| 1024 | 12288 | 127420.0 |
| 2048 | 24576 | 247243.2 |
| 4096 | 49152 | 478437.6 |

## Rules for running the benchmark

**Warning:** Please check on the run rules periodically as we refine the benchmark.

### "As Is" FOMs
The compile scripts contained in the benchmark repository may be modified as necessary to get the benchmark to compile and to run on the Offeror ’s system. 

Allowed changes include:

* Optimizations obtained from standard compiler flags and other compiler flag hints that do not require modifications of the source code. 
* Changes in the system software, such as expected improvements to compilers, threading runtimes, and MPI implementations can be considered.

Changes not allowed:

* The contents of `turbChannel.par`, `turbChannel.udf` and other input files cannot be changed without agrement with ALCF POC.
* The input mesh must be a turbulent channel flow and generated according to the contents of `nrsrun_aurora`.

### Optimized FOMs

Allowed changes:

* ...
