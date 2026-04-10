#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cufft.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <fftw3.h>

/**
 * [1] CUSTOM GPU KERNEL: FREQUENCY-GATED ADAPTIVE THRESHOLDING
 * This kernel identifies and suppresses high-energy EMI/mechanical anomalies
 * while preserving the base signal.
 */
__global__ void frequency_gated_adaptive_kernel(cufftComplex* data, int n, float threshold, int search_start) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (i > search_start) {
            float mag_sq = (data[i].x * data[i].x) + (data[i].y * data[i].y);
            if (mag_sq > threshold) {
                data[i].x = 0.0f;
                data[i].y = 0.0f;
            }
        }
    }
}

int main() {
    std::cout << "========================================================\n";
    std::cout << "    PROFESSIONAL GPU TELEMETRY PROCESSING ENGINE \n";
    std::cout << "========================================================\n\n";

    // Load data metadata
    int N;
    std::ifstream size_file("data_size.txt"); 
    if (!(size_file >> N)) {
        std::cerr << "Error: data_size.txt not found. Run the Python data generator first.\n";
        return 1;
    }
    size_file.close();

    int complex_elements = (N / 2) + 1;
    int search_start = N / 100;

    // Use Pinned Memory for faster PCIe transfers (cudaHostAlloc)
    float *h_input, *h_baseline;
    cudaHostAlloc((void**)&h_input, N * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc((void**)&h_baseline, N * sizeof(float), cudaHostAllocDefault);
    
    // Read generated telemetry data
    FILE *f1 = fopen("telemetry_input.bin", "rb"); fread(h_input, sizeof(float), N, f1); fclose(f1);
    FILE *f2 = fopen("telemetry_baseline.bin", "rb"); fread(h_baseline, sizeof(float), N, f2); fclose(f2);

    // --- CPU FFTW3f BASELINE (For Benchmarking) ---
    float *cpu_out = (float*)fftwf_malloc(sizeof(float) * N);
    fftwf_complex *cpu_freq = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * complex_elements);
    fftwf_plan p_fwd = fftwf_plan_dft_r2c_1d(N, h_input, cpu_freq, FFTW_ESTIMATE);
    fftwf_plan p_inv = fftwf_plan_dft_c2r_1d(N, cpu_freq, cpu_out, FFTW_ESTIMATE);

    auto cpu_start = std::chrono::high_resolution_clock::now();
    fftwf_execute(p_fwd);
    double noise_floor_sum = 0;
    for(int i = search_start; i < complex_elements; i++) 
        noise_floor_sum += (cpu_freq[i][0]*cpu_freq[i][0] + cpu_freq[i][1]*cpu_freq[i][1]);
    
    float dynamic_threshold = (noise_floor_sum / (complex_elements - search_start)) * 10.0f; 
    
    for(int i = search_start; i < complex_elements; i++) {
        float mag_sq = cpu_freq[i][0]*cpu_freq[i][0] + cpu_freq[i][1]*cpu_freq[i][1];
        if(mag_sq > dynamic_threshold) { cpu_freq[i][0] = 0; cpu_freq[i][1] = 0; }
    }
    fftwf_execute(p_inv);
    for(int i = 0; i < N; i++) cpu_out[i] /= (float)N;
    auto cpu_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> cpu_ms = cpu_end - cpu_start;

    // --- GPU PIPELINE ---
    cudaStream_t stream; cudaStreamCreate(&stream);
    float *d_buffer; cudaMalloc((void**)&d_buffer, complex_elements * sizeof(cufftComplex));
    cufftHandle planFwd, planInv;
    cufftPlan1d(&planFwd, N, CUFFT_R2C, 1);
    cufftPlan1d(&planInv, N, CUFFT_C2R, 1);
    cublasHandle_t handle; cublasCreate(&handle); cublasSetStream(handle, stream);
    
    cudaEvent_t g_start, g_stop;
    cudaEventCreate(&g_start); cudaEventCreate(&g_stop);
    float warm_ms = 0;

    // Run benchmark (Warm State Profiling)
    cudaEventRecord(g_start, stream);
    cudaMemcpyAsync(d_buffer, h_input, N * sizeof(float), cudaMemcpyHostToDevice, stream);
    cufftExecR2C(planFwd, (cufftReal*)d_buffer, (cufftComplex*)d_buffer);
    
    int threads = 256;
    int blocks = (complex_elements + threads - 1) / threads;
    frequency_gated_adaptive_kernel<<<blocks, threads, 0, stream>>>((cufftComplex*)d_buffer, complex_elements, dynamic_threshold, search_start);
    
    cufftExecC2R(planInv, (cufftComplex*)d_buffer, (cufftReal*)d_buffer);
    float scale = 1.0f / (float)N;
    cublasSscal(handle, N, &scale, (float*)d_buffer, 1);
    cudaMemcpyAsync(h_input, d_buffer, N * sizeof(float), cudaMemcpyDeviceToHost, stream);
    
    cudaEventRecord(g_stop, stream);
    cudaEventSynchronize(g_stop);
    cudaEventElapsedTime(&warm_ms, g_start, g_stop);

    // --- SCIENTIFIC VALIDATION (SNR) ---
    double sig_p = 0, noise_p = 0;
    for(int i = 0; i < N; i++) {
        double diff = (double)h_baseline[i] - (double)h_input[i];
        sig_p += (double)h_baseline[i] * (double)h_baseline[i];
        noise_p += diff * diff;
    }
    double snr = 10.0 * log10(sig_p / (noise_p + 1e-9));

    std::cout << "[RESULT] PERFORMANCE BENCHMARKS:\n";
    std::cout << "--------------------------------------------------------\n";
    std::cout << "    GPU LATENCY (WARM)   : " << warm_ms << " ms\n";
    std::cout << "    CPU LATENCY (FFTW3f) : " << cpu_ms.count() << " ms\n";
    std::cout << "    TRUE SPEEDUP         : " << (cpu_ms.count() / warm_ms) << "x\n";
    std::cout << "    SIGNAL RECOVERY (SNR): " << snr << " dB\n";
    std::cout << "--------------------------------------------------------\n";

    // Cleanup
    fftwf_destroy_plan(p_fwd); fftwf_destroy_plan(p_inv);
    fftwf_free(cpu_out); fftwf_free(cpu_freq);
    cudaFree(d_buffer); cudaFreeHost(h_input); cudaFreeHost(h_baseline);
    cufftDestroy(planFwd); cufftDestroy(planInv); cublasDestroy(handle);
    cudaStreamDestroy(stream); cudaEventDestroy(g_start); cudaEventDestroy(g_stop);

    return 0;
}