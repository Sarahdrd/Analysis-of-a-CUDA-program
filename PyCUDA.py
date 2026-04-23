import numpy as np
from PIL import Image
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

# Load image and convert to grayscale
img = Image.open("input_image.jpg").convert("L")
img_array = np.array(img).astype(np.uint8)

# Flatten image into 1D array
img_flat = img_array.flatten()
n = img_flat.size

# Prepare output array
out_flat = np.empty_like(img_flat)

# CUDA kernel
mod = SourceModule("""
__global__ void invert_image(unsigned char *img, unsigned char *out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        out[i] = 255 - img[i];
    }
}
""")

invert_image = mod.get_function("invert_image")

# Define block and grid sizes
block_size = 256
grid_size = (n + block_size - 1) // block_size

# Allocate GPU memory
img_gpu = cuda.mem_alloc(img_flat.nbytes)
out_gpu = cuda.mem_alloc(out_flat.nbytes)

# Copy input data to GPU
cuda.memcpy_htod(img_gpu, img_flat)

# Launch kernel
invert_image(
    img_gpu,
    out_gpu,
    np.int32(n),
    block=(block_size, 1, 1),
    grid=(grid_size, 1)
)

# Copy result back to CPU
cuda.memcpy_dtoh(out_flat, out_gpu)

# Reshape output to original image dimensions
out_array = out_flat.reshape(img_array.shape)

# Save output image
out_img = Image.fromarray(out_array)
out_img.save("output_image.jpg")

print("Image inversion successful.")