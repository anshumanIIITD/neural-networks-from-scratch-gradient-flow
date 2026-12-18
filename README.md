# Neural Networks from Scratch: Backpropagation & Gradient Flow Analysis

An individual Deep Learning project focused on implementing neural networks from their mathematical foundations using NumPy and investigating gradient propagation in deep networks using PyTorch.

The project covers activation functions, numerical differentiation, forward propagation, manual backpropagation, gradient checking, CIFAR-10 classification, weight initialization, and batch normalization.

## Project Overview

The project explores neural network implementation and training through a sequence of experiments, progressing from individual mathematical operations to multilayer perceptrons and deep neural networks.

### 1. Activation Functions and Numerical Stability

- Implemented five activation functions: Sigmoid, Tanh, ReLU, Leaky ReLU, and Softplus.
- Derived and implemented their analytical derivatives.
- Implemented central finite-difference numerical differentiation.
- Verified analytical derivatives against numerical approximations.
- Tested numerical stability for extreme inputs ranging from -1000 to +1000.

**Result:** All activation derivatives passed numerical verification with maximum errors below 1e-6.

### 2. Manual Backpropagation

- Implemented the forward pass of a two-input, two-hidden-unit neural network.
- Used Tanh activation in the hidden layer and Sigmoid at the output.
- Applied Binary Cross-Entropy as the loss function.
- Calculated gradients using the chain rule.
- Performed a gradient-descent update and evaluated the change in loss.

**Result:** Reduced binary cross-entropy loss from 0.430388 to 0.283521 after one gradient-descent update.

### 3. Numerically Stable Softmax and Cross-Entropy

- Implemented row-wise softmax with numerical stabilization using the maximum logit.
- Implemented mean categorical cross-entropy.
- Derived the analytical gradient of the loss with respect to logits.
- Verified gradients using central finite differences.
- Tested numerical stability with extreme logits and investigated softmax shift invariance.

**Result:** Achieved a maximum gradient-checking error of 2.154e-10.

### 4. Data Pipelines: Wine and CIFAR-10

- Prepared the Wine dataset for tabular classification.
- Implemented a reproducible training/test split using the specified random seed.
- Loaded a reproducible subset of CIFAR-10.
- Selected 8,000 training images, 2,000 validation images, and 2,000 official test images.
- Applied channel-wise normalization using training-set statistics only.
- Flattened RGB images into 3,072-dimensional feature vectors.

### 5. Forward Propagation Through an MLP

Implemented a multilayer perceptron from scratch using NumPy.

**Wine MLP architecture:**

```text
Input: 13 features
       |
Hidden Layer 1: 16 neurons (ReLU)
       |
Hidden Layer 2: 8 neurons (ReLU)
       |
Output Layer: 3 logits
```

- Implemented He weight initialization and zero biases.
- Implemented vectorized forward propagation.
- Stored intermediate activations and pre-activations.
- Calculated cross-entropy loss.
- Compared ReLU, Tanh, and Sigmoid hidden activations.

**Result:** Verified the 387-parameter architecture and achieved a maximum difference of 6.661e-16 between batch and row-wise forward passes.

### 6. Backpropagation and Gradient Checking

- Implemented full backpropagation for an arbitrary number of MLP layers.
- Calculated gradients for weights, biases, and intermediate pre-activations.
- Incorporated L2 regularization.
- Implemented central finite-difference gradient checking.
- Introduced three intentional backpropagation errors to evaluate the effectiveness of numerical gradient verification.
- Performed a small-batch overfitting experiment.

**Key Results:**

| Experiment | Result |
|---|---:|
| Maximum relative gradient error | 6.341e-07 |
| Gradient-check threshold | 1e-04 |
| Updates to reach loss below 0.01 | 13 |
| Final small-batch loss | 0.009230 |

All analytical gradients passed the numerical verification threshold.

### 7. Training an MLP from Scratch on CIFAR-10

Developed and trained a fully connected neural network using NumPy.

**Network Architecture:**

```text
Input Layer: 3072
       |
Hidden Layer 1: 256 (ReLU)
       |
Hidden Layer 2: 128 (ReLU)
       |
Output Layer: 10 logits
```

**Training Configuration:**
- Parameters: 820,874
- Epochs: 15
- Batch size: 128
- Learning rate: 0.01
- Momentum: 0.9
- Weight initialization: He initialization
- Optimizer: Mini-batch gradient descent with momentum

**Results:**

| Metric | Result |
|---|---:|
| Best validation epoch | 10 |
| Best validation accuracy | 42.60% |
| Test accuracy | 41.15% |

Additional experiments:
- Visualized first-layer weight vectors as RGB images.
- Generated a 10-class confusion matrix.
- Examined per-class accuracy.
- Compared training with and without L2 regularization.

The regularized experiment achieved 42.80% validation accuracy, although the training-validation gap increased in that run.

### 8. Gradient Flow in Deep PyTorch Networks

Investigated gradient propagation through fully connected networks containing ten hidden layers of 128 neurons each.

**Experimental configurations:**
- Sigmoid with Xavier initialization.
- Sigmoid with He initialization.
- ReLU with Xavier initialization.
- ReLU with He initialization.

Experiments included:
- Measuring mean absolute weight gradients across layers.
- Comparing gradient magnitudes using logarithmic plots.
- Analysing activation output standard deviations.
- Investigating vanishing gradients in deep sigmoid networks.
- Applying Batch Normalization to evaluate improvements in gradient propagation.

**Key Result:**

The first-layer mean absolute gradient for sigmoid with Xavier initialization increased from 4.022e-09 to 1.538e-03 after introducing Batch Normalization.

ReLU with He initialization retained the strongest gradient signal in the initial experiment.

### 9. PyTorch Autograd vs. Manual Backpropagation

Compared hand-written NumPy backpropagation against PyTorch automatic differentiation using identical network parameters.

- Implemented the same MLP and loss function in both frameworks.
- Compared weight, bias, and intermediate activation gradients.
- Inspected the computational graph and backward-operation nodes.
- Investigated gradient accumulation across repeated backward calls.
- Explored `torch.no_grad()` and tensor detachment.

**Results:**

| Layer | Maximum Gradient Difference |
|---|---:|
| Layer 1 | 5.551e-17 |
| Layer 2 | 2.220e-16 |
| Layer 3 | 1.110e-16 |

The results demonstrate agreement between manual backpropagation and PyTorch autograd at floating-point precision.

## Technologies Used

- Python
- NumPy
- Matplotlib
- PyTorch
- Torchvision
- Scikit-learn
- Jupyter Notebook

## Core Concepts

- Activation functions and derivatives
- Numerical differentiation
- Softmax and cross-entropy
- Forward propagation
- Backpropagation and chain rule
- Gradient checking
- Multilayer perceptrons
- Mini-batch gradient descent
- Momentum and L2 regularization
- Xavier and He initialization
- Vanishing gradients
- Batch Normalization
- Automatic differentiation

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── neural_networks_from_scratch.ipynb
└── figures/
```

## Setup and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/neural-networks-from-scratch-gradient-flow.git
cd neural-networks-from-scratch-gradient-flow
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

```bash
jupyter notebook neural_networks_from_scratch.ipynb
```

The Wine dataset is obtained through Scikit-learn. CIFAR-10 is downloaded through Torchvision when the notebook is executed in an environment with network access.

The downloaded CIFAR-10 files are stored locally and are not included in the repository.

## Key Learning Outcomes

- Understanding neural networks through mathematical implementation rather than relying exclusively on high-level APIs.
- Deriving and implementing backpropagation using the chain rule.
- Verifying gradient correctness using numerical approximations.
- Understanding the impact of activation functions and weight initialization on gradient propagation.
- Analysing overfitting and generalisation in neural networks.
- Understanding the role of Batch Normalization in deep learning.
- Comparing automatic differentiation with manually implemented gradients.

---

**Project Type:** Individual Machine Learning Project  
**Domain:** Deep Learning, Neural Networks, Numerical Computing, Gradient Analysis
