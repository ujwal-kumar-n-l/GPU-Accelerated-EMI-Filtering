\# GPU-Accelerated EMI Filtering for Automotive Telemetry



This repository contains a high-throughput, parallelized GPU processing engine designed for real-time electromagnetic interference (EMI) and mechanical anomaly detection in automotive infotainment and telemetry streams.



\## Features

\- \*\*Adaptive Frequency-Gating:\*\* A custom CUDA kernel that dynamically suppresses anomalies based on a calculated noise floor.

\- \*\*High Throughput:\*\* Optimized to process 4.19 million data points in \~4.5ms (warm state).

\- \*\*Hybrid Performance Profiling:\*\* Includes side-by-side benchmarking against industry-standard CPU libraries (FFTW3).

\- \*\*PCIe Optimization:\*\* Implements `cudaHostAlloc` (pinned memory) for faster DMA data transfers.



\## Architecture

The system transitions from a sequential CPU-based DSP model ($O(N)$ complexity) to a parallel mapped thread execution model ($O(1)$ complexity) for the filtering phase.



\## Installation \& Requirements

\- \*\*Hardware:\*\* NVIDIA GPU (Compute Capability 7.5+ recommended).

\- \*\*Software:\*\* - CUDA Toolkit (12.x+)

&#x20; - FFTW3 library (`libfftw3-dev`)

&#x20; - Python 3 (for synthetic data generation)



\## Usage

1\. \*\*Generate Test Data:\*\*

&#x20;  Run the Python script to create a corrupted signal with multiple injected faults (3.2kHz, 7.5kHz, and 10.5kHz).

&#x20;  ```bash

&#x20;  python generate\_data.py

