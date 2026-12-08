Files:

The cnn.py uses CuPy, meaning it will use GPU power to parallelize computation, making it super fast.

The neuralnetwork.py uses NumPy, and it does not use GPU, only the CPU.

The model.npz is the trained weights, and it need not be necessarily used.  You can train the model yourself with your own data.

Change the directory paths inside the files to correctly identify the images, and other than that, it should work.
