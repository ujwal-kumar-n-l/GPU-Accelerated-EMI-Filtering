nvcc main.cu -o engine -lcufft -lfftw3f -lcublas -arch=sm_75
./engine