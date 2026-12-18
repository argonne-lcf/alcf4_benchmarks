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

### Building on ALCF systems

The source code for nekRS is available at [this link](https://github.com/argonne-lcf/nekRS-ML/tree/alcf4). This is the `alcf4` branch of the nekRS-ML project. **Note:** while the link points to nekRS-ML, which integrates ML capabilities into nekRS, this benchmark run nekRS only (no workflow or ML training/inference components).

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

### Building on other systems

The build scripts load the modules of one system, point CMake at the compilers of that system and call `build.sh`, which runs a standard CMake configure, build and install. On a system without a build script, the same steps can be run by hand.

**Requirements**

* C99/C++17 and Fortran compilers, with MPI compiler wrappers for all three (GCC 9.1 or newer, Intel oneAPI, NVHPC and ROCm compilers are supported)
* MPI 3.1 or later
* CMake 3.21 or later, and git
* OpenMP support in the C++ compiler
* For GPU runs, the toolchain of the device backend: the CUDA toolkit (NVIDIA), ROCm (AMD) or oneAPI DPC++ (Intel)

The third-party libraries that nekRS uses (OCCA, gslib, hypre, Nek5000, parRSB and LAPACK) are included in the `3rd_party` directory of the repository and are built by CMake, so nothing else needs to be installed.

**Steps**

```bash
git clone --branch alcf4 https://github.com/argonne-lcf/nekRS-ML.git
cd nekRS-ML

# 1. Load the compiler, MPI and CMake modules for your system

# 2. Use the MPI compiler wrappers for C, C++ and Fortran
export CC=mpicc CXX=mpic++ FC=mpif77    # on Cray systems: CC=cc CXX=CC FC=ftn

# 3. Configure, build and install (5 to 10 minutes)
export NEKRS_HOME=$HOME/.local/nekrs    # install directory
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=$NEKRS_HOME -DENABLE_ADIOS=OFF
cmake --build build --parallel 8
cmake --install build
```

`NEKRS_HOME` is the path passed to `gen_run_script` in the next section. Notes on the options:

* `-DENABLE_ADIOS=OFF` skips ADIOS2, which this benchmark does not use. Leaving it on builds ADIOS2 from source, which also needs the Python development files and `mpi4py`.
* GPU backends need no option. CMake enables every device backend (CUDA, HIP, DPC++) whose toolchain it finds, and the first one found becomes the default. To force a CPU-only build, add `-DOCCA_ENABLE_CUDA=OFF -DOCCA_ENABLE_HIP=OFF -DOCCA_ENABLE_DPCPP=OFF -DENABLE_HYPRE_GPU=OFF -DNEKRS_GPU_MPI=OFF`.
* Compiler flags for the host code are set with `-DNEKRS_C_FLAGS=`, `-DNEKRS_CXX_FLAGS=` and `-DNEKRS_Fortran_FLAGS=`. Flags for the device kernels, which nekRS compiles at run time, are set with `-DOCCA_CUDA_COMPILER_FLAGS=`, `-DOCCA_HIP_COMPILER_FLAGS=` or `-DOCCA_DPCPP_COMPILER_FLAGS=`. The values used are recorded in `$NEKRS_HOME/nekrs.conf`.
* Exporting `CC`, `CXX` and `FC` is enough for CMake to find the compilers, and it finds the compiler underneath each MPI wrapper by itself. Other environment variables set in the system build scripts (`OCCA_CXX`, `OCCA_CXXFLAGS`, `SYCL_ROOT`) are not needed.

To check the installation, confirm that `$NEKRS_HOME/bin/nekrs` exists and that `ldd $NEKRS_HOME/bin/nekrs | grep "not found"` prints nothing. The first run of the benchmark also compiles the GPU kernels (the precompilation step described below).

**Mesh generation tool.** `gen_run_script` builds the Nek5000 `genbox` tool the first time it runs, by cloning the Nek5000 repository into `$NEKRS_HOME/Nek5000`. This needs git, network access and `gfortran` on the node where `gen_run_script` runs. To prepare it in advance:

```bash
cd $NEKRS_HOME
git clone https://github.com/rickybalin/Nek5000.git
cd Nek5000/tools && FC=$(which gfortran) ./maketools genbox
```

## Running the benchmark

**Warning:** Please check on the run instructions periodically as we refine the benchmark.

The ALCF-4 nekRS benchmark is located in the [alcf4](https://github.com/argonne-lcf/nekRS-ML/tree/alcf4/examples/alcf4) example within the `alcf4` branch of the [nekRS-ML](https://github.com/argonne-lcf/nekRS-ML/tree/alcf4) repo.
Instructions along with the necessary scripts and input files are provided in the benchmark directory, but are also summarized below.

The benchmark is a weak scaling test of a turbulent channel flow, where the domain of the channel is increased in the streamwise ($x$) and spanwise ($z$) directions under constant mesh element spacing. 
Thus, this is a weak scaling benchmark where the mesh size grows linearly with the number of ranks. 
The settings for nekRS are contained in the `turbChannel.par` file, which cannot be modified without discussions with ALCF.

### Benchmark set up and execution on ALCF systems

After building nekRS, `gen_run_script` in the example directory can be used to generate the input mesh and the run/submit script, called `run.sh`, as follows:

```bash
./gen_run_script <system_name> </path/to/nekRS> --nodes N --sim_nodes N
```

For example, to generate a run script for Aurora to un on 1024 nodes:

```bash
./gen_run_script aurora /flare/projects/my_project/nekRS --nodes 1024 --sim_nodes 1024
```

The input mesh is automatically sized to saturate the GPUs at the scale specified. 
Then simply submit the `run.sh` script with `qsub run.sh` (make sure the queue and project allocation are correct).

The run script contains three key steps:

* Precompilation of nekRS kernels: run nekRS with the `--build-only` flag to JIT-compile all OCCA kernels and populate the `.cache` directory before the timed run (rebuild the cache if the mesh size changes).
* Running nekRS: run the timed nekRS simulation on the requested nodes with one MPI rank per GPU.
* Extracting and printing FOM: the `analysis.py` script parses the nekRS output logs to compute and print the FOM for the run.

### Benchmark set up and execution on other systems

The first step in running the benchmark is to generate the input mesh. 
Use the `genbox` utility from Nek5000 to generate meshes of the appropriate size by modifying the number of elements (`NX` and `NZ`) and the size of the domain (`LX` and `LZ`) in the `turbChannel.box.safe` file. It is helpful to scale the channel box in both $x$ and $z$ directions and keep the domain and mesh in the $y$ direction unchanged. 

```bash
$NEKRS_HOME/Nek5000/bin/genbox turbChannel.box turbChannel
```

The next step is to update the values of `LX` and `LZ` in the `turbChannel.par.safe` file to match what was used in the mesh generation step and make a copy of the file

```bash
cp turbChannel.par.safe turbChannel.par
```

**Note:** these are the only changes allowed to the `.par` file without approval from ALCF.

Finally, the benchmark is run by following three steps

* Precompilation of nekRS kernels: run nekRS with the `--build-only <num_procs>` flag to JIT-compile all OCCA kernels and populate the `.cache` directory before the timed run (rebuild the cache if the mesh size changes). Make sure to pass the number of MPI processes that will be used in the timed run to the `--build-only` flag.
* Running nekRS: run the timed nekRS simulation.
* Extracting and printing FOM: run the `analysis.py` script to parse the nekRS output logs, compute and print the FOM for the run. Note is looks for a file called `nekrs.out` in the run directory.

### Other relevant information

The relevant files for the benchmark are:

* `turbChannel.par.safe`: Contains the parameters to configure nekRS. The 
* `turbChannel.box.safe`: Contains the templeted mesh description for the turbulent channel flow
* `turbChannel.re2`: The binary mesh file generated by `genbox` given the specifications in `turbChannel.box`
* `turbChannel.usr`: Fortran routine to redestribute the mesh elements in the vertical direction to cluster by the boundaries and create skewed elements
* `turbChannel.usr`: C++ user defined functions, including specification of the initial condition.
* `analysis.py`: Python script to parse the nekRS output log and print the FOM.

## Figure of Merit (FOM)

**Warning:** Please check on the FOM definition periodically as we refine the benchmark.

The figure of merit is a measure of the nekRS simulation throughput, defined as:

```math
FOM_{nekRS} = \frac{N_{nodes}}{t} \quad \text{[million GLL nodes / sec]}
```

where $N_{nodes}$ is the total number of GLL points in the mesh and $t$ is the measured time for the solve (fixed at 200 time steps). The number of GLL nodes is measured in units of millions. 
Note that the FOM does not include any nekRS setup/initialization or checkpointing steps; only the time step loop is measured, thus any I/O operations performed by nekRS, such as reading the input mesh, are disregarded.

## Aurora FOMs

**Warning:** Please check on the FOMs periodically as we refine the benchmark.

Below are the $FOM_{nekRS}$ values collected on the Aurora system at ALCF. In the table, one PVC tile is considered a GPU. 

| Node count | GPU count | Total GLL points ($\times 10^6$) | FOM_nekRS |
| --- | --- | --- | --- |
| 128 | 1,536 | 15,667.2 | 85.9 |
| 256 | 3,072 | 31,334.4 | 167.7 |
| 512 | 6,144 | 62,668.8 | 310.7 |
| 1,024 | 12,288 | 125,337.6 | 638.9 |
| 2,048 | 24,576 | 250,675.2 | 1,176.6	 |
| 4,096 | 49,152 | 501,350.4 | -- |


## Rules for running the benchmark

**Warning:** Please check on the run rules periodically as we refine the benchmark.

### "As Is" FOMs
The compile scripts contained in the benchmark repository may be modified as necessary to get the benchmark to compile and to run on the Offeror ’s system. 

Allowed changes include:

* Optimizations obtained from standard compiler flags and other compiler flag hints that do not require modifications of the source code. 
* Changes in the system software, such as expected improvements to compilers, threading runtimes, and MPI implementations can be considered.

Changes not allowed:

* The contents of `turbChannel.par`, `turbChannel.udf` and other input files cannot be changed without agrement with ALCF POC (except for the `LX` and `LZ` parameters). This includes the polynomial order and the number of time steps of the run.
* The input mesh must be a turbulent channel generated from `turbChannel.box.safe` using the Nek5000 utility `genbox`. 
=======
* The contents of `turbChannel.par`, `turbChannel.udf` and other input files cannot be changed without agrement with ALCF POC.
* The input mesh must be a turbulent channel flow and generated according to the contents of `nrsrun_aurora`.

