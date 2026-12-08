import cupy as cp
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from pathlib import Path
import random
from collections import Counter, defaultdict


class NeuralNetwork:

    def __init__(self, hidden_size, outputs):

        self.image = None
        self.il_size = None
        self.hl_size = hidden_size
        self.output_size = outputs

        self.lr = 0.01
        self.dropout_rate = 0.5
        self.weights_between_input = None

        self.weights_between_hl = cp.random.randn(
            self.hl_size, self.hl_size
        ) * cp.sqrt(2.0 / self.hl_size)

        self.weights_between_output = cp.random.randn(
            self.hl_size, self.output_size
        ) * cp.sqrt(1.0 / self.hl_size)

        # Dense layer biases
        self.bias_hidden1 = cp.zeros((1, self.hl_size))
        self.bias_hidden2 = cp.zeros((1, self.hl_size))
        self.output_bias = cp.zeros((1, self.output_size))

        # Convolution kernels: (output_channels, icput_channels, height, width)
        self.kernels1 = cp.random.randn(8, 1, 3, 3) * cp.sqrt(2.0 / 9)
        self.kernels2 = cp.random.randn(16, 8, 3, 3) * cp.sqrt(2.0 / (8 * 9))
        self.kernels3 = cp.random.randn(32, 16, 3, 3) * cp.sqrt(2.0 / (8 * 9))

        # Convolution biases
        self.conv_bias1 = cp.zeros((8, 1, 1))
        self.conv_bias2 = cp.zeros((16, 1, 1))
        self.conv_bias3 = cp.zeros((32, 1, 1))

        # Pooling configuration
        self.pool_size = 2

        # Dropout masks
        self.dropout_mask1 = None
        self.dropout_mask2 = None

        # Cached values required for backpropagation
        self.conv_z1 = None
        self.conv_z2 = None
        self.conv_z3 = None

        self.conv_a1 = None
        self.conv_a2 = None
        self.conv_a3 = None

        self.pool1 = None
        self.pool2 = None
        self.pool3 = None

        self.pool_indices1 = None
        self.pool_indices2 = None
        self.pool_indices3 = None

        self.flattened = None

        self.hidden1_sum = None
        self.hidden2_sum = None

        self.hidden1_activations = None
        self.hidden2_activations = None

        self.y1_values = None
        self.y2_values = None
        self.out_values = None

    def relu(self, x):
        return cp.maximum(0.01 * x, x)

    def relu_derivative(self, x):
        return cp.where(x > 0,1,0.01)

    def softmax(self, x):
        exp_values = cp.exp(x - cp.max(x))
        return exp_values / cp.sum(exp_values)

    def dropout(self, activations):

        mask = (
            cp.random.rand(*activations.shape) >= self.dropout_rate
        ).astype(float)
        dropped = activations * mask / (1.0 - self.dropout_rate)

        return dropped, mask

    def convolution(self, image, kernels):
        kh, kw = kernels.shape[-2:]
        windows = sliding_window_view(
            image,
            (kh, kw),
            axis=(1, 2)
        )

        feature_maps = cp.einsum(
            'ihwab,oiab->ohw',
            windows,
            kernels,
            optimize=True
        )

        return feature_maps

    def convolution_backward(self, image, kernels, delta):
        kh, kw = kernels.shape[-2:]

        windows = sliding_window_view(
            image,
            (kh, kw),
            axis=(1, 2)
        )
        kernel_grad = cp.einsum(
            'ihwab,ohw->oiab',
            windows,
            delta,
            optimize=True
        )
        input_grad = cp.zeros_like(image, dtype=float)

        out_h, out_w = delta.shape[-2:]

        for a in range(kh):
            for b in range(kw):

                input_grad[:, a:a + out_h, b:b + out_w] += cp.einsum(
                    'oi,ohw->ihw',
                    kernels[:, :, a, b],
                    delta,
                    optimize=True
                )

        return input_grad, kernel_grad


    def max_pool(self, feature_maps):

        n, height, width = feature_maps.shape
        p = self.pool_size

        out_h = height // p
        out_w = width // p
        cropped = feature_maps[:, :out_h * p, :out_w * p]

        windows = cropped.reshape(
            n, out_h, p, out_w, p
        ).transpose(
            0, 1, 3, 2, 4
        ).reshape(
            n, out_h, out_w, p * p
        )

        indices = cp.argmax(windows, axis=-1)
        pooled = cp.max(windows, axis=-1)

        return pooled, indices

    def max_pool_backward(self, pooled_delta, input_shape, indices):

        n, height, width = input_shape
        p = self.pool_size
        out_h, out_w = pooled_delta.shape[1:]

        grad = cp.zeros(input_shape, dtype=pooled_delta.dtype)
        for a in range(p):
            for b in range(p):

                index = a * p + b
                mask = (indices == index)

                grad[:, a:out_h * p:p, b:out_w * p:p] = (
                    pooled_delta * mask
                )

        return grad

    def feedForward(self, image, training=False):

        # Input must be a 2D grayscale image.
        self.image = cp.asarray(image, dtype=float) / 255.0

        # Add the input-channel dimension: (1, height, width).
        x = self.image[cp.newaxis, :, :]

        # -------- Convolution layer 1 --------
        self.conv_z1 = (
            self.convolution(x, self.kernels1) + self.conv_bias1
        )
        self.conv_a1 = self.relu(self.conv_z1)

        self.pool1, self.pool_indices1 = self.max_pool(self.conv_a1)

        # -------- Convolution layer 2 --------
        self.conv_z2 = (
            self.convolution(self.pool1, self.kernels2) + self.conv_bias2
        )
        self.conv_a2 = self.relu(self.conv_z2)

        self.pool2, self.pool_indices2 = self.max_pool(self.conv_a2)

        # -------- Convolution layer 3 --------
        self.conv_z3 = (
            self.convolution(self.pool2, self.kernels3) + self.conv_bias3
        )
        self.conv_a3 = self.relu(self.conv_z3)

        self.pool3, self.pool_indices3 = self.max_pool(self.conv_a3)
        self.flattened = self.pool3.flatten()

        if(self.il_size == None):
            self.il_size = len(self.flattened)
            self.weights_between_input = cp.random.randn(self.il_size,self.hl_size) * (cp.sqrt(2/self.il_size))
        self.hidden1_sum = (
            cp.dot(self.flattened, self.weights_between_input)
            + self.bias_hidden1[0]
        )

        self.hidden1_activations = self.relu(self.hidden1_sum)

        if training:
            self.y1_values, self.dropout_mask1 = self.dropout(
                self.hidden1_activations
            )
        else:
            self.y1_values = self.hidden1_activations.copy()
            self.dropout_mask1 = None

        # -------- Dense hidden layer 2 --------
        self.hidden2_sum = (
            cp.dot(self.y1_values, self.weights_between_hl)
            + self.bias_hidden2[0]
        )

        self.hidden2_activations = self.relu(self.hidden2_sum)

        if training:
            self.y2_values, self.dropout_mask2 = self.dropout(
                self.hidden2_activations
            )
        else:
            self.y2_values = self.hidden2_activations.copy()
            self.dropout_mask2 = None
        output_sum = (
            cp.dot(self.y2_values, self.weights_between_output)
            + self.output_bias[0]
        )
        self.out_values = self.softmax(output_sum)

    def backPropagation(self, actual):

        actual = cp.asarray(actual, dtype=float).reshape(-1)
        del_out = actual - self.out_values

        hidden_error2 = cp.dot(
            self.weights_between_output,
            del_out
        )

        hidden_delta2 = (
            hidden_error2 * self.relu_derivative(self.hidden2_sum)
        )
        if self.dropout_mask2 is not None:
            hidden_delta2 *= (
                self.dropout_mask2 / (1.0 - self.dropout_rate)
            )
        hidden_error1 = cp.dot(
            self.weights_between_hl,
            hidden_delta2
        )

        hidden_delta1 = (
            hidden_error1 * self.relu_derivative(self.hidden1_sum)
        )

        if self.dropout_mask1 is not None:
            hidden_delta1 *= (
                self.dropout_mask1 / (1.0 - self.dropout_rate)
            )

        flat_error = cp.dot(
            self.weights_between_input,
            hidden_delta1
        )

        grad_weights_output = cp.outer(self.y2_values, del_out)
        grad_weights_hl = cp.outer(self.y1_values, hidden_delta2)
        grad_weights_input = cp.outer(self.flattened, hidden_delta1)

        grad_output_bias = del_out.reshape(1, -1)
        grad_bias_hidden2 = hidden_delta2.reshape(1, -1)
        grad_bias_hidden1 = hidden_delta1.reshape(1, -1)

    
        spatial_size = self.pool3.shape[1] * self.pool3.shape[2]

        pool3_delta = flat_error.reshape(self.pool3.shape)

        pool3_delta = cp.broadcast_to(
            pool3_delta,
            self.pool3.shape
        ).copy()

        conv_a3_delta = self.max_pool_backward(
            pool3_delta,
            self.conv_a3.shape,
            self.pool_indices3
        )

        conv_z3_delta = (
            conv_a3_delta * self.relu_derivative(self.conv_z3)
        )

        pool2_delta, kernel_grad3 = self.convolution_backward(
            self.pool2,
            self.kernels3,
            conv_z3_delta
        )

        conv_bias_grad3 = cp.sum(
            conv_z3_delta,
            axis=(1, 2),
            keepdims=True
        )

        conv_a2_delta = self.max_pool_backward(
            pool2_delta,
            self.conv_a2.shape,
            self.pool_indices2
        )

        conv_z2_delta = (
            conv_a2_delta * self.relu_derivative(self.conv_z2)
        )

        pool1_delta, kernel_grad2 = self.convolution_backward(
            self.pool1,
            self.kernels2,
            conv_z2_delta
        )

        conv_bias_grad2 = cp.sum(
            conv_z2_delta,
            axis=(1, 2),
            keepdims=True
        )

        conv_a1_delta = self.max_pool_backward(
            pool1_delta,
            self.conv_a1.shape,
            self.pool_indices1
        )

        conv_z1_delta = (
            conv_a1_delta * self.relu_derivative(self.conv_z1)
        )

        input_delta, kernel_grad1 = self.convolution_backward(
            self.image[cp.newaxis, :, :],
            self.kernels1,
            conv_z1_delta
        )

        conv_bias_grad1 = cp.sum(conv_z1_delta,axis=(1, 2),keepdims=True)
        # Dense weights
        self.weights_between_output += (self.lr * grad_weights_output)
        self.weights_between_hl += (self.lr * grad_weights_hl)
        self.weights_between_input += (self.lr * grad_weights_input)

        # Dense biases
        self.output_bias += self.lr * grad_output_bias
        self.bias_hidden2 += self.lr * grad_bias_hidden2
        self.bias_hidden1 += self.lr * grad_bias_hidden1

        # Convolution kernels
        self.kernels3 += self.lr * kernel_grad3
        self.kernels2 += self.lr * kernel_grad2
        self.kernels1 += self.lr * kernel_grad1

        # Convolution biases
        self.conv_bias3 += self.lr * conv_bias_grad3
        self.conv_bias2 += self.lr * conv_bias_grad2
        self.conv_bias1 += self.lr * conv_bias_grad1

    def _normalize_map(self, feature_map):
        feature_map = feature_map.astype(float)
        feature_map -= feature_map.min()

        maximum = feature_map.max()

        if maximum > 0:
            feature_map /= maximum

        return (feature_map * 255).astype(cp.uint8)


    
    def visualize(self, filename="dense_input.png"):
        maps = self.pool3

        combined = cp.mean(maps, axis=0)
        combined = combined - combined.min()
        if combined.max() > 0:
            combined = combined / combined.max()

        combined = (combined * 255).astype(cp.uint8)

        image = Image.fromarray(combined).resize(
            (256, 256),
            Image.Resampling.NEAREST
        )

        image.save(filename)
        image.show()

        return combined


    def save(self, fileName):
        np.savez(
            fileName,
            k1 = cp.asnumpy(self.kernels1),
            k2 = cp.asnumpy(self.kernels2),
            k3 = cp.asnumpy(self.kernels3),
            c1 = cp.asnumpy(self.conv_bias1),
            c2 = cp.asnumpy(self.conv_bias2),
            c3 = cp.asnumpy(self.conv_bias3),
            w1 = cp.asnumpy(self.weights_between_input),
            w2 = cp.asnumpy(self.weights_between_hl),
            w3 = cp.asnumpy(self.weights_between_output),
            b1 = cp.asnumpy(self.bias_hidden1),
            b2 = cp.asnumpy(self.bias_hidden2),
            b3 = cp.asnumpy(self.output_bias)
        )

    def load(self,fileName):

        data = np.load(fileName)
        self.kernels1 = data["k1"]
        self.kernels2 = data["k2"]
        self.kernels3 = data["k3"]
        self.conv_bias1 = data["c1"]
        self.conv_bias2 = data["c2"]
        self.conv_bias3 = data["c3"]
        self.weights_between_input = data["w1"]
        self.weights_between_hl = data["w2"]
        self.weights_between_output = data["w3"]
        self.bias_hidden1 = data["b1"]
        self.bias_hidden2 = data["b2"]
        self.output_bias = data["b3"]


nn = NeuralNetwork(256,7)

#Training Code:
autoFilePath = Path("/kaggle/input/datasets/mohamedmaher5/vehicle-classification/Vehicles/Auto Rickshaws")
bikeFilePath = Path("/kaggle/input/datasets/mohamedmaher5/vehicle-classification/Vehicles/Bikes")
carsFilePath = Path("/kaggle/input/datasets/mohamedmaher5/vehicle-classification/Vehicles/Cars")
motoFilePath = Path("/kaggle/input/datasets/mohamedmaher5/vehicle-classification/Vehicles/Motorcycles")
planeFilePath = Path("/kaggle/input/datasets/mohamedmaher5/vehicle-classification/Vehicles/Planes")
shipFilePath = Path("/kaggle/input/datasets/mohamedmaher5/vehicle-classification/Vehicles/Ships")
trainFilePath = Path("/kaggle/input/datasets/mohamedmaher5/vehicle-classification/Vehicles/Trains")

all_files = [
    list(autoFilePath.glob("*.jpg")),
    list(bikeFilePath.glob("*.jpg")),
    list(carsFilePath.glob("*.jpg")),
    list(motoFilePath.glob("*.jpg")),
    list(planeFilePath.glob("*.jpg")),
    list(shipFilePath.glob("*.jpg")),
    list(trainFilePath.glob("*.jpg"))
]

print("Pre-loading dataset into RAM (this takes a minute)...")
training_data = []
validation_data = []


labels = {"auto":[1,0,0,0,0,0,0],"bike":[0,1,0,0,0,0,0],"car":[0,0,1,0,0,0,0],"moto":[0,0,0,1,0,0,0],"plane":[0,0,0,0,1,0,0],"ship":[0,0,0,0,0,1,0],"train":[0,0,0,0,0,0,1]}
data_label = list(labels.values())
for k in range(len(all_files)):
    subset = all_files[k][0:600] 
    validation = all_files[k][600:610]
    for file_path in subset:
        img = Image.open(file_path).resize((128, 128)).convert("L")
        training_data.append((img,data_label[k]))
    for file_path in validation:
        img = Image.open(file_path).resize((128, 128)).convert("L")
        validation_data.append((img,data_label[k]))


print(f"Successfully loaded {len(training_data)} images. Starting testing...")
print(f"Successfully loaded {len(validation_data)} images for validation...")

epoch = 6
for i in range(epoch):
    training_loss = 0
    count = 0
    random.shuffle(training_data)
    for img,label in training_data:
        nn.feedForward(img,training=True)
        nn.backPropagation(label)
        training_loss += float(cp.sum(cp.abs(cp.array(label) - nn.out_values)))
        count += 1
    print(f"Epoch:{i+1},Training Loss:{training_loss/count}")
    val_loss = 0
    val_correct = 0
    for img, label in validation_data:
        nn.feedForward(img, training=False)
        prediction = cp.clip(nn.out_values, 1e-9, 1 - 1e-9)
        val_loss += float(-cp.sum(cp.array(label) * cp.log(prediction)))
        
        if cp.argmax(nn.out_values) == cp.argmax(cp.array(label)):
            val_correct += 1
            
    print(f"Epoch {i+1} | Val Loss: {val_loss/len(validation_data)} | Val Accuracy: {(val_correct/len(validation_data))*100}%")
    print("-" * 30)

nn.save("model.npz")
    
'''autoFilePath = Path("/kaggle/input/datasets/mmohaiminulislam/vehicles-image-dataset/vehicle_data/rickshaw")
bikeFilePath = Path("/kaggle/input/datasets/mmohaiminulislam/vehicles-image-dataset/vehicle_data/bicycle")
carsFilePath = Path("/kaggle/input/datasets/mmohaiminulislam/vehicles-image-dataset/vehicle_data/car")
motoFilePath = Path("/kaggle/input/datasets/mmohaiminulislam/vehicles-image-dataset/vehicle_data/motorcycle")
planeFilePath = Path("/kaggle/input/datasets/mmohaiminulislam/vehicles-image-dataset/vehicle_data/airplane")
all_files = [
    list(autoFilePath.glob("*.jpg")),
    list(bikeFilePath.glob("*.jpg")),
    list(carsFilePath.glob("*.jpg")),
    list(motoFilePath.glob("*.jpg")),
    list(planeFilePath.glob("*.jpg"))
]
test_data = []
print("Loading Test Data...")

data_label = list(labels.keys())
for k in range(len(all_files)):
    subset = all_files[k][0:20] 
    for file_path in subset:
        img = Image.open(file_path).resize((128, 128)).convert("L")
        test_data.append((img,data_label[k]))
    
print(f"Successfully loaded {len(test_data)} test images. Starting testing...")

def predict(img):

    nn.feedForward(img, training=False)
    index = int(cp.argmax(nn.out_values))
    label_map = ["auto", "bike", "car", "moto", "plane", "ship", "train"]
    return label_map[index]

correct = 0
total = 0
for img,label in test_data:
    
    prediction = predict(img)
    print(prediction,label)
    if prediction == label:
        correct += 1
        total += 1
        continue
    total += 1

print("Total:",total)
print("Correct:",correct)
print(f"Accuracy:{(correct/total)*100}%")'''
