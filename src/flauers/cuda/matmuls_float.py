import numba
from numba import cuda
import os

inject_float32 = cuda.declare_device("inject_float32", "float32(float32, int32, int8)")
basedir = os.path.dirname(os.path.abspath(__file__))
c_injects_file = os.path.join(basedir, "injects.cu")


# Ugly hack. To have a custom multiplier, we are going to declare statically a 
# file called `multiplier.cu` that contains a single function. Such function 
# just multiplies two values in float32. And that's it :shrug: 
multiplier = cuda.declare_device("multiplier", "float32(float32, float32)")
#nevertheless, if the file doesn't exist, we use a placeholder file right here
multiplier_file = os.path.join(os.getcwd(), "multiplier.cu")
print(f"Searching for custom multilpier file in {multiplier_file}")
if not os.path.isfile(multiplier_file):
    multiplier_file = os.path.join( basedir, "multiplier.cu")
    print(f"Custom multiplier file not found. Using {multiplier_file}")

@cuda.jit(
    "void(float32[:,:], float32[:,:], float32[:,:],"
            "int32[:,:,:], int32[:,:,:], int32[:,:,:],"
            "int8, boolean )",
    link=[c_injects_file, multiplier_file], 
    inline=True)
def injected_matmul_old_float32(
        A, B, C, 
        inject_A, inject_B, inject_C,
        injection_type, additive
):
    start = cuda.grid(2)
    stride = cuda.gridsize(2)

    # thread_id_y = cuda.threadIdx.y + cuda.blockIdx.y * cuda.blockDim.y
    # thread_id_x = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x

    n1 = A.shape[0]
    n2 = B.shape[1]
    krange = A.shape[1]

    for i in range(start[0], n1, stride[0]):
        for j in range(start[1], n2, stride[1]):
            c_tmp = 0
            for k in range(krange):
                        
                a_value = inject_float32( A[i, k], inject_A[i, j, k], injection_type )
                b_value = inject_float32( B[k, j], inject_B[i, j, k], injection_type )

                c_tmp += multiplier(a_value, b_value)
                # print( "(", thread_id_x, ", ", thread_id_y, "):", a_value, b_value, c_tmp)

                c_tmp = inject_float32(c_tmp, inject_C[i, j, k], injection_type)
            if additive:
                # print( "last_add -> (", thread_id_x, ", ", thread_id_y, "):", C[i, j], c_tmp, C[i, j] + c_tmp)
                C[i, j] += c_tmp
            else:
                C[i, j]  = c_tmp


@cuda.jit(link=[c_injects_file], inline=True)
def injected_matmul_old_float64(
        A, B, C, 
        inject_A, inject_B, inject_C,
        injection_type, additive
):
    start = cuda.grid(2)
    stride = cuda.gridsize(2)

    n1 = A.shape[0]
    n2 = B.shape[1]
    krange = A.shape[1]

    for i in range(start[0], n1, stride[0]):
        for j in range(start[1], n2, stride[1]):
            c_tmp = 0
            for k in range(krange):

                a_value = inject_float64( A[i, k], inject_A[i, j, k], injection_type )
                b_value = inject_float64( B[k, j], inject_B[i, j, k], injection_type )

                c_tmp += a_value*b_value

                c_tmp = inject_float64(c_tmp, inject_C[i, j, k], injection_type)
            if additive:
                C[i, j] += c_tmp
            else:
                C[i, j]  = c_tmp
