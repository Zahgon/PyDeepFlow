import numpy as np
import sys
import time
import matplotlib.pyplot as plt
from pydeepflow.activations import activation, activation_derivative
from pydeepflow.losses import get_loss_function, get_loss_derivative
from pydeepflow.metrics import precision_score, recall_score, f1_score, confusion_matrix,mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error
from pydeepflow.device import Device
from pydeepflow.regularization import Regularization
from pydeepflow.checkpoints import ModelCheckpoint
from pydeepflow.cross_validator import CrossValidator
from pydeepflow.batch_normalization import BatchNormalization
from pydeepflow.weight_initialization import (
    get_weight_initializer, 
    initialize_weights, 
    initialize_biases,
    get_initializer_for_activation, 
    WeightInitializer
)

from pydeepflow.optimizers import Adam, RMSprop
from tqdm import tqdm
from pydeepflow.validation import ModelValidator
from pydeepflow.introspection import create_introspector, ModelSummaryFormatter
from pydeepflow.preprocessing import ImageDataGenerator # Added for data augmentation

# ====================================================================
# IM2COL / COL2IM helper functions (USER'S TESTED WORKING VERSIONS)
# ====================================================================

def get_im2col_indices(X_shape, filter_height, filter_width, padding=0, stride=1):
    """
    Creates indices to use with fancy indexing to get column matrix from a 4D tensor (N, H, W, C).
    """
    pass

def im2col_indices(X, filter_height, filter_width, padding=0, stride=1):
    """
    Transforms the input tensor X into a column matrix.
    Input X shape: (N, H, W, C) -> Output: (N * H_out * W_out, Fh * Fw * C)
    """
    N, H, W, C = X.shape
    Fh, Fw = filter_height, filter_width
    
    # Pad input
    X_padded = X
    if padding > 0:
        X_padded = np.pad(X, ((0, 0), (padding, padding), (padding, padding), (0, 0)), mode='constant')

    # Calculate output dimensions
    H_out = (H + 2 * padding - Fh) // stride + 1
    W_out = (W + 2 * padding - Fw) // stride + 1

    # Create patches using proper indexing
    X_col = np.zeros((N, H_out, W_out, Fh * Fw * C))
    
    col_idx = 0
    for y in range(Fh):
        y_max = y + stride * H_out
        for x in range(Fw):
            x_max = x + stride * W_out
            # Extract patch for all channels at position (y, x) in the filter
            # Shape of patch: (N, H_out, W_out, C)
            patch = X_padded[:, y:y_max:stride, x:x_max:stride, :]
            # Place in correct column positions for all channels
            X_col[:, :, :, col_idx * C:(col_idx + 1) * C] = patch
            col_idx += 1
    
    # Reshape to (N * H_out * W_out, Fh * Fw * C)
    X_col = X_col.reshape(N * H_out * W_out, -1)
    return X_col


def col2im_indices(cols, X_shape, filter_height, filter_width, padding=0, stride=1):
    """
    Inverse of im2col. Converts columns back to the image shape. Returns shape (N, H, W, C).
    """
    pass


# ====================================================================
# ConvLayer and Flatten (The new components)
# ====================================================================

class ConvLayer:
    """
    2D convolutional layer (channels-last) implemented via im2col.
    
    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels (filters).
    kernel_size : int
        Size of the convolutional kernel (assumes square kernel).
    stride : int, optional
        Stride for the convolution operation (default is 1).
    padding : int, optional
        Padding to add to the input (default is 0).
    device : Device, optional
        Device object for array operations (default is CPU).
    activation : str, optional
        Activation function to be used after this layer (default is 'relu').
        Used for automatic weight initialization selection.
    weight_init : str, optional
        Weight initialization strategy. Options:
        - 'auto': Automatically select based on activation function (default)
        - 'he_normal', 'he_uniform': He/Kaiming initialization
        - 'xavier_normal', 'xavier_uniform': Xavier/Glorot initialization
        - 'lecun_normal', 'lecun_uniform': LeCun initialization
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, 
                 device=None, activation='relu', weight_init='auto'):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.Fh = kernel_size
        self.Fw = kernel_size
        self.stride = stride
        self.padding = padding
        self.device = device if device is not None else Device(use_gpu=False)
        self.activation = activation

        # Initialize using WeightInitializer for proper activation-aware initialization
        initializer = WeightInitializer(
            device=self.device,
            mode='auto' if weight_init == 'auto' else 'manual',
            method=weight_init if weight_init != 'auto' else None,
            bias_init='auto'
        )
        
        # Initialize weights and biases using the new system
        W_init, b_init, metadata = initializer.initialize_conv_layer(
            kernel_h=self.Fh,
            kernel_w=self.Fw,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            activation=activation
        )
        
        # Convert to device arrays and reshape bias for broadcasting
        # Bias shape needs to be (1, 1, 1, out_channels) for proper broadcasting
        W_init = self.device.array(W_init)
        b_init = self.device.array(b_init.reshape(1, 1, 1, self.out_channels))

        # Store params in a dict for clarity
        self.params = {'W': W_init, 'b': b_init}
        self.grads = {'dW': None, 'db': None}
        self.cache = None
        
        # Store initialization metadata for introspection
        self.init_metadata = metadata

    def forward(self, X):
        """ X shape: (N, H, W, C_prev) """
        N, H, W, C = X.shape
        Fh, Fw = self.Fh, self.Fw

        # Validate input channels match expected
        if C != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {C}")

        H_out = (H + 2 * self.padding - Fh) // self.stride + 1
        W_out = (W + 2 * self.padding - Fw) // self.stride + 1

        # Validate output dimensions are positive
        if H_out <= 0 or W_out <= 0:
            raise ValueError(f"Invalid output dimensions H_out={H_out}, W_out={W_out}. "
                           f"Check filter size, stride, and padding settings.")

        # Convert input to columns
        X_col = im2col_indices(X, Fh, Fw, self.padding, self.stride) 

        # Reshape weights to (Fh*Fw*C_prev, out_channels)
        W_col = self.params['W'].reshape(-1, self.out_channels)

        # GEMM: (N*H_out*W_out, out_channels)
        out_col = self.device.dot(X_col, W_col)

        # reshape back to image format
        out = out_col.reshape(N, H_out, W_out, self.out_channels)

        # add bias (broadcasts over N, H_out, W_out)
        out = out + self.params['b']

        # cache for backward pass
        self.cache = (X.shape, X_col, self.params['W'], self.params['b'])

        return out

    def backward(self, dOut):
        """ dOut shape: (N, H_out, W_out, out_channels) """
        pass


class Flatten:
    """
    Flattens (N, H, W, C) -> (N, H*W*C)
    """
    def __init__(self):
        self.cache = None
        self.params = {}
        self.grads = {}

    def forward(self, X):
        self.cache = X.shape
        # X.shape is N (batch size), flatten the rest
        return X.reshape(X.shape[0], -1)

    def backward(self, dOut):
        pass

class MaxPooling2D:
    """A Max Pooling layer for 2D inputs."""
    def __init__(self, pool_size=(2, 2), stride=2):

        if isinstance(pool_size, int):
            self.pool_height = self.pool_width = pool_size
        elif isinstance(pool_size, (tuple, list)) and len(pool_size) == 2:
            self.pool_height, self.pool_width = pool_size
        else:
            raise ValueError(f"Invalid pool_size '{pool_size}'. Must be int or tuple/list of 2 ints.")

        self.stride = stride
        self.cache = {}
        self.params = {}
        self.grads = {}

    def forward(self, X):
        self.cache['X'] = X
        N, H, W, C = X.shape
        out_h = (H - self.pool_height) // self.stride + 1
        out_w = (W - self.pool_width) // self.stride + 1
        out = np.zeros((N, out_h, out_w, C))
        for i in range(out_h):
            for j in range(out_w):
                h_start, h_end = i * self.stride, i * self.stride + self.pool_height
                w_start, w_end = j * self.stride, j * self.stride + self.pool_width
                window = X[:, h_start:h_end, w_start:w_end, :]
                out[:, i, j, :] = np.max(window, axis=(1, 2))
        return out

    def backward(self, dOut):
        pass

class AveragePooling2D:
    """An Average Pooling layer for 2D inputs."""
    def __init__(self, pool_size=(2, 2), stride=2):

        if isinstance(pool_size, int):
            self.pool_height = self.pool_width = pool_size
        elif isinstance(pool_size, (tuple, list)) and len(pool_size) == 2:
            self.pool_height, self.pool_width = pool_size
        else:
            raise ValueError(f"Invalid pool_size '{pool_size}'. Must be int or tuple/list of 2 ints.")

        self.stride = stride
        self.cache = {}
        self.params = {}
        self.grads = {}

    def forward(self, X):
        self.cache['X_shape'] = X.shape
        N, H, W, C = X.shape
        out_h = (H - self.pool_height) // self.stride + 1
        out_w = (W - self.pool_width) // self.stride + 1
        out = np.zeros((N, out_h, out_w, C))
        for i in range(out_h):
            for j in range(out_w):
                h_start, h_end = i * self.stride, i * self.stride + self.pool_height
                w_start, w_end = j * self.stride, j * self.stride + self.pool_width
                window = X[:, h_start:h_end, w_start:w_end, :]
                out[:, i, j, :] = np.mean(window, axis=(1, 2))
        return out

    def backward(self, dOut):
        pass


# ====================================================================
# Multi_Layer_ANN (Dense-only training logic) - UNMODIFIED
# ====================================================================

class Multi_Layer_ANN:
    """
    A Multi-Layer Artificial Neural Network (ANN) for classification tasks.

    This class implements a multi-layer feedforward neural network that can be used for both
    binary and multi-class classification problems. It supports various features such as
    customizable hidden layers, activation functions, loss functions, GPU acceleration,
    L2 regularization, dropout, and batch normalization.

    Attributes:
        device (Device): An object to manage computation on either CPU or GPU.
        regularization (Regularization): An object to handle L2 and dropout regularization.
        layers (list): A list of integers defining the number of neurons in each layer,
                       including the input and output layers.
        output_activation (str): The activation function for the output layer ('sigmoid' for binary
                                 classification, 'softmax' for multi-class).
        activations (list): A list of activation functions for the hidden layers.
        weights (list): A list of weight matrices for each layer.
        biases (list): A list of bias vectors for each layer.
        loss (str): The name of the loss function.
        loss_func (function): The loss function.
        loss_derivative (function): The derivative of the loss function.
        X_train (array): The training data features.
        y_train (array): The training data labels.
        training (bool): A flag indicating whether the model is in training or inference mode.
        history (dict): A dictionary to store training and validation metrics over epochs.
        use_batch_norm (bool): A flag to enable or disable batch normalization.
        batch_norm_layers (list): A list of BatchNormalization layers.
    """
    def __init__(self, X_train, Y_train, hidden_layers, activations, loss='categorical_crossentropy',
            use_gpu=False, l2_lambda=0.0, dropout_rate=0.0, use_batch_norm=False, 
            optimizer='sgd', learning_rate=0.01, epochs=100, batch_size=32, 
            weight_init='auto', bias_init='auto'):
        """
        Initializes the Multi_Layer_ANN.

        Args:
            X_train (np.ndarray): The training input data.
            Y_train (np.ndarray): The training target data.
            hidden_layers (list): A list of integers specifying the number of neurons in each hidden layer.
            activations (list): A list of strings specifying the activation function for each hidden layer.
            loss (str, optional): The loss function to use. Defaults to 'categorical_crossentropy'.
            use_gpu (bool, optional): If True, computations will be performed on the GPU. Defaults to False.
            l2_lambda (float, optional): The L2 regularization parameter. Defaults to 0.0.
            dropout_rate (float, optional): The dropout rate for regularization. Defaults to 0.0.
            use_batch_norm (bool, optional): If True, batch normalization will be applied. Defaults to False.
            weight_init : str or list, optional
                Weight initialization strategy. Options:
                - 'auto': Automatically select based on activation functions (default)
                - 'he_normal', 'he_uniform': He/Kaiming initialization (good for ReLU)
                - 'xavier_normal', 'xavier_uniform': Xavier/Glorot initialization (good for sigmoid/tanh)
                - 'lecun_normal', 'lecun_uniform': LeCun initialization (good for SELU)
                - 'random_normal', 'random_uniform': Simple random initialization
                - list: Layer-specific initialization methods
            bias_init : str or float, optional
                Bias initialization strategy. Options:
                - 'auto': Activation-aware initialization (default)
                - 'zeros': All zeros
                - float: Custom constant value
        

        Raises:
            ValueError: If the number of activation functions does not match the number of hidden layers.
        """
        # Validate inputs before proceeding with initialization
        validator = ModelValidator(device=None)  # Device not needed for validation
        validator.validate_training_data(X_train, "X_train", max_dimensions=2)
        validator.validate_training_data(Y_train, "Y_train", max_dimensions=2)
        validator.validate_data_compatibility(X_train, Y_train)
        validator.validate_hidden_layers(hidden_layers)
        validator.validate_activations(activations, hidden_layers)
        validator.validate_loss_function(loss)
        validator.validate_regularization_params(l2_lambda, dropout_rate)
        validator.validate_optimizer(optimizer)
        
        # Validate and adjust batch_size
        self.batch_size = validator.validate_training_hyperparameters(
            learning_rate, epochs, batch_size, X_train
        )
        
        # Initialize device FIRST (needed for weight initialization)
        self.device = Device(use_gpu=use_gpu)
        self.regularization = Regularization(l2_lambda, dropout_rate)

        # Determine the network architecture based on the classification task (binary or multi-class)
        if Y_train.ndim == 1 or Y_train.shape[1] == 1:
            self.layers = [X_train.shape[1]] + hidden_layers + [1]
            self.output_activation = 'sigmoid'
        else:
            self.layers = [X_train.shape[1]] + hidden_layers + [Y_train.shape[1]]
            self.output_activation = 'softmax'

        self.activations = activations
        
        if len(self.activations) != len(hidden_layers):
            raise ValueError("The number of activation functions must match the number of hidden layers.")

        # Setup loss function
        self.loss = loss
        self.loss_func = get_loss_function(self.loss)
        self.loss_derivative = get_loss_derivative(self.loss)

        # Move training data to the device (GPU or CPU)
        self.X_train = self.device.array(X_train)
        self.y_train = self.device.array(Y_train)
        
        # Validate weight_init and bias_init parameters
        num_weight_layers = len(self.layers) - 1
        validator.validate_weight_init(weight_init, num_layers=num_weight_layers)
        validator.validate_bias_init(bias_init)
        
        # Determine initialization mode and create WeightInitializer
        if weight_init == 'auto':
            weight_initializer = WeightInitializer(
                device=self.device, 
                mode='auto',
                bias_init=bias_init
            )
        elif isinstance(weight_init, list):
            # Layer-specific initialization
            weight_initializer = WeightInitializer(
                device=self.device,
                mode='manual',
                method=weight_init,
                bias_init=bias_init
            )
        else:
            # Manual mode with single method for all layers
            weight_initializer = WeightInitializer(
                device=self.device,
                mode='manual',
                method=weight_init,
                bias_init=bias_init
            )
        
        # Initialize weights and biases using the new WeightInitializer system
        self.weights = []
        self.biases = []
        self.init_metadata = []  # Store initialization metadata for introspection
        
        for i in range(len(self.layers) - 1):
            # Get the activation function for this layer
            if i < len(self.activations):
                activation_fn = self.activations[i]
            else:
                # Output layer uses output_activation
                activation_fn = self.output_activation
            
            # Initialize weights and biases using WeightInitializer
            W, b, metadata = weight_initializer.initialize_dense_layer(
                input_dim=self.layers[i],
                output_dim=self.layers[i + 1],
                activation=activation_fn
            )
            
            # Convert to device arrays and reshape bias to (1, n) for broadcasting
            self.weights.append(self.device.array(W))
            self.biases.append(self.device.array(b.reshape(1, -1)))
            self.init_metadata.append(metadata)

        # Initialize training attribute
        self.training = False

        # Store metrics for plotting
        self.history = {'train_loss': [], 'val_loss': [], 'train_accuracy': [], 'val_accuracy': []}

        # Batch Normalization setup
        self.use_batch_norm = use_batch_norm
        self.batch_norm_layers = []
        
        if self.use_batch_norm:
            for i in range(len(self.layers) - 2):  # Exclude input and output layers
                self.batch_norm_layers.append(BatchNormalization(self.layers[i+1], device=self.device))

        # Optimizer setup
        if optimizer == 'adam':
            self.optimizer = Adam()
        elif optimizer == 'rmsprop':
            self.optimizer = RMSprop()
        else:
            self.optimizer = None  # Default to SGD

    def forward_propagation(self, X):
        """
        Performs forward propagation through the network.

        Args:
            X (np.ndarray): The input data.

        Returns:
            tuple: A tuple containing:
                - activations (list): A list of activation values for each layer.
                - Z_values (list): A list of the pre-activation (linear) values for each layer.
        """
        activations = [X]
        Z_values = []

        # Forward pass through hidden layers with dropout and batch normalization
        for i in range(len(self.weights) - 1):
            Z = self.device.dot(activations[-1], self.weights[i]) + self.biases[i]
            if self.use_batch_norm:
                Z = self.batch_norm_layers[i].normalize(Z, training=self.training)
            Z_values.append(Z)
            A = activation(Z, self.activations[i], self.device)
            A = self.regularization.apply_dropout(A, training=self.training)
            activations.append(A)

        # Forward pass through the output layer
        Z_output = self.device.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        A_output = activation(Z_output, self.output_activation, self.device)
        Z_values.append(Z_output)
        activations.append(A_output)

        return activations, Z_values

    def backpropagation(self, X, y, activations, Z_values, learning_rate, clip_value=None):
        """
        Performs backpropagation to compute gradients and update model weights and biases.

        Args:
            X (np.ndarray): The input data for the current batch.
            y (np.ndarray): The true labels for the current batch.
            activations (list): The list of activations from the forward pass.
            Z_values (list): The list of pre-activation values from the forward pass.
            learning_rate (float): The learning rate for weight updates.
            clip_value (float, optional): The value to clip gradients to, preventing exploding gradients.
                                          Defaults to None.
        """
        pass

    def fit(self, epochs=100, learning_rate=0.01, generator=None, steps_per_epoch=None, lr_scheduler=None,
            early_stop=None, X_val=None, y_val=None, checkpoint=None, verbose=False, clipping_threshold=None):
        """
        Trains the neural network model using either a static dataset or a data generator.

        Args:
            epochs (int): The number of epochs to train the model. Defaults to 100.
            learning_rate (float, optional): The learning rate for the optimizer. Defaults to 0.01.
            generator (ImageDataGenerator, optional): A data generator. If provided, training uses batches from this generator. Defaults to None.
            steps_per_epoch (int, optional): Batches per epoch when using a generator. Required if generator is provided. Defaults to None.
            lr_scheduler (object, optional): A learning rate scheduler. Defaults to None.
            early_stop (object, optional): An early stopping callback. Defaults to None.
            X_val (np.ndarray, optional): Validation features. Defaults to None.
            y_val (np.ndarray, optional): Validation labels. Defaults to None.
            checkpoint (object, optional): A model checkpointing callback. Defaults to None.
            verbose (bool, optional): If True, prints training progress. Defaults to False.
            clipping_threshold (float, optional): The value for gradient clipping. Defaults to None.
        """
        pass

    def predict(self, X):
        """
        Makes predictions on new data.

        Args:
            X (np.ndarray): The input data for which to make predictions.

        Returns:
            np.ndarray: The predicted probabilities or class labels.
        """
        activations, _ = self.forward_propagation(X)
        return activations[-1]

    def evaluate(self, X, y, metrics=['loss', 'accuracy']):
        """
        Evaluates the model's performance on a given dataset.

        This method computes various performance metrics to assess the model's accuracy and effectiveness.
        It can calculate loss, accuracy, precision, recall, F1-score, and a confusion matrix.

        Args:
            X (np.ndarray): The input features for evaluation.
            y (np.ndarray): The true labels for evaluation.
            metrics (list, optional): A list of metrics to calculate.
                                      Defaults to ['loss', 'accuracy'].
                                      Available metrics: 'loss', 'accuracy', 'precision', 'recall', 'f1_score', 'confusion_matrix', 'root_mean_squared_error'.

        Returns:
            dict: A dictionary where keys are the metric names and values are the computed scores.
        """
        predictions = self.predict(X)
        results = {}

        if 'loss' in metrics:
            results['loss'] = self.loss_func(y, predictions, self.device)

        y_pred_classes = (predictions >= 0.5).astype(int) if self.output_activation == 'sigmoid' else np.argmax(predictions, axis=1)
        y_true_classes = y if self.output_activation == 'sigmoid' else np.argmax(y, axis=1)

        if 'accuracy' in metrics:
            results['accuracy'] = np.mean(y_pred_classes == y_true_classes)
        
        if 'precision' in metrics:
            results['precision'] = precision_score(y_true_classes, y_pred_classes)

        if 'recall' in metrics:
            results['recall'] = recall_score(y_true_classes, y_pred_classes)

        if 'f1_score' in metrics:
            results['f1_score'] = f1_score(y_true_classes, y_pred_classes)
        
        if 'confusion_matrix' in metrics:
            num_classes = self.layers[-1]
            results['confusion_matrix'] = confusion_matrix(y_true_classes, y_pred_classes, num_classes)
             
        if 'mean_absolute_error' in metrics:
          results['mean_absolute_error'] = mean_absolute_error(y, predictions)

        if 'mean_squared_error' in metrics:
          results['mean_squared_error'] = mean_squared_error(y, predictions)

        if 'r2_score' in metrics:
         results['r2_score'] = r2_score(y, predictions)

        if 'root_mean_squared_error' in metrics:
            results['root_mean_squared_error'] = root_mean_squared_error(y, predictions)



        return results
       
    def load_checkpoint(self, checkpoint_path):
        """
        Loads model weights and biases from a checkpoint file.

        Args:
            checkpoint_path (str): The path to the checkpoint file.
        """
        pass

    def save_model(self, file_path):
        """
        Saves the entire model to a file.

        This includes weights, biases, layer architecture, and activation functions.

        Args:
            file_path (str): The path to the file where the model will be saved.
        """
        pass

    def load_model(self, file_path):
        """
        Loads a model from a file.

        This restores the weights, biases, layer architecture, and activation functions.

        Args:
            file_path (str): The path to the file from which to load the model.
        """
        pass

    def summary(self):
        """
        Displays a summary of the model architecture using the introspection module.
        
        This method provides a comprehensive overview of the neural network structure,
        similar to Keras model.summary(), showing:
        - Layer-by-layer breakdown with input/output shapes
        - Parameter count for each layer
        - Total trainable parameters
        - Estimated memory usage
        - Model configuration details
        """
        pass

    def get_model_info(self):
        """
        Returns a dictionary containing detailed model information using the introspection module.
        
        This method provides programmatic access to model architecture details,
        useful for automated analysis or integration with other tools.
        
        Returns:
            dict: A dictionary containing:
                - layer_info: List of dictionaries with layer details
                - total_params: Total number of parameters
                - memory_usage: Estimated memory usage in MB
                - configuration: Model configuration details
        """
        pass

    def get_initialization_info(self):
        """
        Retrieve initialization metadata for all layers.
        
        Returns detailed information about how each layer's weights and biases
        were initialized, including the method used, activation function, shape,
        and scaling factors.
        
        Returns
        -------
        list of InitializationMetadata
            List of metadata objects, one for each layer in the network.
            Each metadata object contains:
            - layer_index: Index of the layer (0-based)
            - layer_type: Type of layer ('dense' or 'conv')
            - method: Initialization method used (e.g., 'he_normal', 'xavier_uniform')
            - activation: Activation function for the layer
            - shape: Shape of the weight matrix/tensor
            - bias_value: Value used for bias initialization
            - fan_in: Number of input connections
            - fan_out: Number of output connections
            - scale: Scaling factor used in initialization
        
        Examples
        --------
        >>> model = Multi_Layer_ANN(X_train, y_train, [128, 64], ['relu', 'relu'])
        >>> init_info = model.get_initialization_info()
        >>> for metadata in init_info:
        ...     print(metadata)
        Layer 0 (dense): he_normal for relu, shape=(784, 128), scale=0.0535
        Layer 1 (dense): he_normal for relu, shape=(128, 64), scale=0.1768
        Layer 2 (dense): he_normal for softmax, shape=(64, 10), scale=0.2500
        
        Notes
        -----
        This method is useful for:
        - Debugging initialization issues
        - Understanding model configuration
        - Verifying that appropriate initialization methods were selected
        - Documenting model architecture for reproducibility
        """
        pass

    def _validate_inputs(self, X_train, Y_train, hidden_layers, activations, loss, 
                        l2_lambda, dropout_rate, optimizer, learning_rate, epochs, batch_size, initial_weights):
        """
        Comprehensive validation of all input parameters for model initialization.
        
        Args:
        X_train (np.ndarray): Training input data, shape (n_samples, n_features)
        Y_train (np.ndarray): Training target data, shape (n_samples, n_outputs)
        hidden_layers (list[int]): List of hidden layer sizes, all positive integers
        activations (list[str]): List of activation function names (e.g., 'relu', 'sigmoid')
        loss (str): Loss function name (e.g., 'mse', 'cross_entropy')
        l2_lambda (float): L2 regularization parameter, non-negative
        dropout_rate (float): Dropout rate, value between 0.0 and 1.0
        optimizer (str): Optimizer name (e.g., 'adam', 'sgd')
        learning_rate (float): Learning rate for optimization, positive value
        epochs (int): Number of training epochs, positive integer
        batch_size (int): Batch size for training, positive integer
        initial_weights (str): Weight initialization strategy (e.g., 'auto', 'he', 'xavier')

            
        Raises:
            ValueError: If any input parameter is invalid
            TypeError: If input types are incorrect
        """
        pass

    def _validate_training_data(self, data, data_name):
        """Validate training data (X_train or Y_train)."""
        pass

    def _validate_data_compatibility(self, X_train, Y_train):
        """Validate that X_train and Y_train are compatible."""
        pass

    def _validate_hidden_layers(self, hidden_layers):
        """Validate hidden layer configuration."""
        pass

    def _validate_activations(self, activations, hidden_layers):
        """Validate activation functions."""
        pass

    def _validate_loss_function(self, loss):
        """Validate loss function."""
        pass

    def _validate_regularization_params(self, l2_lambda, dropout_rate):
        """Validate regularization parameters."""
        pass

    def _validate_optimizer(self, optimizer):
        """Validate optimizer."""
        pass
                # Note: 'sgd' is handled as string since there's no SGD class

    def _validate_training_hyperparameters(self, learning_rate, epochs, batch_size, X_train):
        """Validate training hyperparameters (learning rate, epochs, batch size)."""
        pass

    def _validate_initial_weights(self, initial_weights):
        """Validate initial weights parameter."""
        pass

# ====================================================================
# Plotting utilities (UNMODIFIED)
# ====================================================================

class Plotting_Utils:
    def plot_training_history(self, history, metrics=('loss', 'accuracy'), figure='history.png'):
        """
        Plot training history using a non-interactive backend so this works in
        headless environments (CI, containers, servers) where GUI backends like
        GTK are unavailable.
        """
        pass
        # Do not call plt.show() â€” this avoids GUI backend imports in headless envs

    def plot_learning_curve(self, train_sizes, train_scores, val_scores, figure='learning_curve.png'):
        pass
        # Do not call plt.show() to avoid GUI backend usage


# ====================================================================
# NEW CLASS: Multi_Layer_CNN (The Structural Fix)
# ====================================================================

class Multi_Layer_CNN:
    """
    A Sequential Model wrapper that chains Convolutional, Flatten, and Dense layers.
    It implements end-to-end forward propagation and backpropagation for CNN training.
    """

    def __init__(self, layers_list, X_train, Y_train, loss='categorical_crossentropy',
                 use_gpu=False, l2_lambda=0.0, dropout_rate=0.0, optimizer='sgd'):

        validator = ModelValidator()
        validator.validate_training_data(X_train, "X_train", max_dimensions=4)
        if np.asarray(X_train).ndim != 4:
            raise ValueError("X_train must be a 4D array (N, H, W, C) for CNN models.")
        validator.validate_training_data(Y_train, "Y_train", max_dimensions=2)
        validator.validate_data_compatibility(X_train, Y_train)
        validator.validate_cnn_layers(layers_list)
        validator.validate_loss_function(loss)
        validator.validate_regularization_params(l2_lambda, dropout_rate)
        validator.validate_optimizer(optimizer)

        self.device = Device(use_gpu=use_gpu)
        self.regularization = Regularization(l2_lambda, dropout_rate)

        self.loss = loss
        self.loss_func = get_loss_function(self.loss)
        self.loss_derivative = get_loss_derivative(self.loss)

        self.X_train = self.device.array(X_train)
        self.y_train = self.device.array(Y_train)
        self.training = False
        self.history = {'train_loss': [], 'val_loss': [], 'train_accuracy': [], 'val_accuracy': []}

        self.layers_list = []
        self.trainable_params = []

        current_input_shape = X_train.shape[1:]  # (H, W, C)

        for layer_config in layers_list:
            layer_type = layer_config['type'].lower()

            if layer_type == 'conv':
                in_c = current_input_shape[-1]
                conv_layer = ConvLayer(in_channels=in_c, out_channels=layer_config['out_channels'], kernel_size=layer_config['kernel_size'], stride=layer_config.get('stride', 1), padding=layer_config.get('padding', 0), device=self.device)
                self.layers_list.append(conv_layer)
                H, W, _ = current_input_shape
                k, s, p = conv_layer.Fh, conv_layer.stride, conv_layer.padding
                out_h, out_w = (H + 2*p - k)//s + 1, (W + 2*p - k)//s + 1
                current_input_shape = (out_h, out_w, conv_layer.out_channels)
                self.trainable_params.extend([conv_layer.params['W'], conv_layer.params['b']])

            elif layer_type == 'maxpool':
                # Get pool_size and stride from config, providing defaults
                pool_size_config = layer_config.get('pool_size', (2, 2))
                stride = layer_config.get('stride', 2)

                # Add the layer instance
                self.layers_list.append(MaxPooling2D(pool_size=pool_size_config, stride=stride))

                # Calculate output shape
                H, W, C = current_input_shape

                # *** FIX: Handle int or tuple for pool_size BEFORE calculating shape ***
                if isinstance(pool_size_config, int):
                    pool_h = pool_w = pool_size_config
                elif isinstance(pool_size_config, (tuple, list)) and len(pool_size_config) == 2:
                    pool_h, pool_w = pool_size_config
                else:
                    raise ValueError(
                        f"Invalid pool_size '{pool_size_config}' for MaxPooling2D. Must be int or tuple/list of 2 ints.")

                # Calculate output height and width
                out_h = (H - pool_h) // stride + 1
                out_w = (W - pool_w) // stride + 1

                # Update current shape for the next layer
                current_input_shape = (out_h, out_w, C)

            elif layer_type == 'avgpool':
                # Get pool_size and stride from config, providing defaults
                pool_size_config = layer_config.get('pool_size', (2, 2))
                stride = layer_config.get('stride', 2)

                # Add the layer instance
                self.layers_list.append(AveragePooling2D(pool_size=pool_size_config, stride=stride))

                # Calculate output shape
                H, W, C = current_input_shape

                # *** FIX: Handle int or tuple for pool_size BEFORE calculating shape ***
                if isinstance(pool_size_config, int):
                    pool_h = pool_w = pool_size_config
                elif isinstance(pool_size_config, (tuple, list)) and len(pool_size_config) == 2:
                    pool_h, pool_w = pool_size_config
                else:
                    raise ValueError(
                        f"Invalid pool_size '{pool_size_config}' for AveragePooling2D. Must be int or tuple/list of 2 ints.")

                # Calculate output height and width
                out_h = (H - pool_h) // stride + 1
                out_w = (W - pool_w) // stride + 1

                # Update current shape for the next layer
                current_input_shape = (out_h, out_w, C)

            elif layer_type == 'flatten':
                self.layers_list.append(Flatten())
                current_input_shape = (np.prod(current_input_shape),)

            elif layer_type == 'dense':
                input_dim, output_dim, activation_name = current_input_shape[0], layer_config['neurons'], layer_config['activation']
                initializer = WeightInitializer(device=self.device, mode='auto', bias_init='auto')
                w, b, _ = initializer.initialize_dense_layer(input_dim, output_dim, activation_name)
                dense_layer = {'W': self.device.array(w), 'b': self.device.array(b.reshape(1, -1)), 'activation': activation_name}
                self.layers_list.append(dense_layer)
                current_input_shape = (output_dim,)
                self.trainable_params.extend([dense_layer['W'], dense_layer['b']])

        self.output_dim = Y_train.shape[1] if Y_train.ndim > 1 else 1
        self.output_activation = 'softmax' if self.output_dim > 1 else 'sigmoid'

        if optimizer == 'adam': self.optimizer = Adam()
        elif optimizer == 'rmsprop': self.optimizer = RMSprop()
        else: self.optimizer = None

    def forward_propagation(self, X):
        """
        Performs forward propagation by chaining through all layers (Conv -> Flatten -> Dense).
        Caches inputs and Z-values for backpropagation.
        Handles ConvLayer, Flatten, and Dense layers in correct order.
        """
        current_activation = X
        Z_values = []
        A_values = [X]  # Stores all activation outputs (A0 = Input, A1, A2...)

        for layer_idx, layer in enumerate(self.layers_list):
            if isinstance(layer, (ConvLayer, Flatten, MaxPooling2D, AveragePooling2D)):
                # --- ConvLayer forward ---
                current_activation = layer.forward(current_activation)
                A_values.append(current_activation)
            elif isinstance(layer, Flatten):
                # --- Flatten forward ---
                current_activation = layer.forward(current_activation)
                A_values.append(current_activation)
            elif isinstance(layer, dict) and 'W' in layer:
                # --- Dense forward ---
                W, b = layer['W'], layer['b']
                # Linear Transformation
                Z = self.device.dot(current_activation, W) + b
                Z_values.append(Z)
                # Activation
                if layer_idx == len(self.layers_list) - 1:
                    # Final output layer: use output_activation
                    A = activation(Z, self.output_activation, self.device)
                else:
                    A = activation(Z, layer['activation'], self.device)
                    A = self.regularization.apply_dropout(A, training=self.training)
                current_activation = A
                A_values.append(A)
        return A_values, Z_values

    def backpropagation(self, X, y, A_values, Z_values, learning_rate, clip_value=None):
        """
        Propagates gradients backward through Dense, Flatten, and Conv layers, updating all parameters.
        Handles ConvLayer and Flatten integration for CNNs.
        """
        pass


    # --- Methods copied from Multi_Layer_ANN and adapted for CNN structure ---

    def fit(self, epochs=50, learning_rate=0.01, generator=None, steps_per_epoch=None, lr_scheduler=None, early_stop=None, X_val=None, y_val=None,
            checkpoint=None, verbose=False, clipping_threshold=None):
        # Validate training hyperparameters
        pass

    def predict(self, X):
        activations, _ = self.forward_propagation(X)
        return activations[-1]

    def evaluate(self, X, y, metrics=['loss', 'accuracy']):
        predictions = self.predict(X)
        results = {}

        if 'loss' in metrics:
            results['loss'] = self.loss_func(y, predictions, self.device)

        y_pred_classes = (predictions >= 0.5).astype(int) if self.output_activation == 'sigmoid' else np.argmax(predictions, axis=1)
        y_true_classes = y if self.output_activation == 'sigmoid' else np.argmax(y, axis=1)
        
        # NOTE: Metrics need full prediction chain, but we'll use simplified Dense metric call
        # Since Multi_Layer_CNN doesn't store self.layers like ANN, metrics must be calculated manually

        if 'accuracy' in metrics:
            results['accuracy'] = np.mean(y_pred_classes == y_true_classes)

        if 'precision' in metrics:
            results['precision'] = precision_score(y_true_classes, y_pred_classes)

        if 'recall' in metrics:
            results['recall'] = recall_score(y_true_classes, y_pred_classes)

        if 'f1_score' in metrics:
            results['f1_score'] = f1_score(y_true_classes, y_pred_classes)

        if 'mean_absolute_error' in metrics:
            results['mean_absolute_error'] = mean_absolute_error(y, predictions)

        if 'mean_squared_error' in metrics:
            results['mean_squared_error'] = mean_squared_error(y, predictions)

        if 'r2_score' in metrics:
            results['r2_score'] = r2_score(y, predictions)    
        
        if 'root_mean_squared_error' in metrics:
            results['root_mean_squared_error'] = root_mean_squared_error(y, predictions)

        return results # Removed confusion_matrix for simplification/dependency reasons

    def save_model(self, file_path):
        # NOTE: Saving a complex CNN requires serializing the layers_list and trainable_params
        pass

    def load_model(self, file_path):
        # NOTE: Loading requires re-initializing the class and setting parameters
        # This is typically complex, but for Hacktoberfest MVP, we provide a placeholder:
        pass
        
        # Actual implementation requires re-creating layers and re-injecting params
        # This is outside the scope of the immediate fix.

    def summary(self):
        """
        Displays a summary of the CNN model architecture using the introspection module.
        
        This method provides a comprehensive overview of the CNN structure,
        showing convolutional layers, flatten operations, and dense layers with
        their respective parameters and output shapes.
        """
        pass

    def get_model_info(self):
        """
        Returns a dictionary containing detailed CNN model information using the introspection module.
        
        Returns:
            dict: A dictionary containing:
                - layer_info: List of dictionaries with layer details
                - total_params: Total number of parameters
                - memory_usage: Estimated memory usage in MB
                - configuration: Model configuration details
        """
        pass


# --- END Multi_Layer_CNN ---

# NOTE: The provided init.py is correct for exposing the new class:
# from.model import Multi_Layer_ANN, Plotting_Utils
# from.model import ConvLayer
# from.model import Flatten
# from.model import Multi_Layer_CNN # You must add this import