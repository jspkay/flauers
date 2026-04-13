// TODO: include stdlib.h to provide explicit definitions of int32_t and others

extern "C" __device__ int multiplier(float *output, float a, float b) {

  *output = a * b;

  return 0;
}
