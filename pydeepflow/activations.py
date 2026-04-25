import numpy as np

# Activation functions
def _relu(x, device, alpha):
    pass
def _leaky_relu(x, device, alpha):
    pass
def _prelu(x, device, alpha):
    pass
def _elu(x, device, alpha):
    pass
def _gelu(x, device, alpha):
    pass
def _swish(x, device, alpha):
    pass
def _selu(x, device, alpha):
    pass
def _softplus(x, device, alpha):
    pass
def _mish(x, device, alpha):
    pass
def _rrelu(x, device, alpha):
    pass
def _hardswish(x, device, alpha):
    pass
def _sigmoid(x, device, alpha):
    pass
def _softsign(x, device, alpha):
    pass
def _tanh(x, device, alpha):
    pass
def _hardtanh(x, device, alpha):
    pass
def _hardsigmoid(x, device, alpha):
    pass
def _tanhshrink(x, device, alpha):
    pass
def _softshrink(x, device, alpha):
    pass
def _hardshrink(x, device, alpha):
    pass
def _softmax(x, device, alpha):
    pass


# Activation Derivatives functions
def _relu_derivative(x, device, alpha):
    pass
def _leaky_relu_derivative(x, device, alpha):
    pass
def _prelu_derivative(x, device, alpha):
    pass
def _elu_derivative(x, device, alpha):
    pass
def _gelu_derivative(x, device, alpha):
    pass
def _swish_derivative(x, device, alpha):
    pass
def _selu_derivative(x, device, alpha):
    pass
def _softplus_derivative(x, device, alpha):
    pass
def _mish_derivative(x, device, alpha):
    pass
def _rrelu_derivative(x, device, alpha):
    pass
def _hardswish_derivative(x, device, alpha):
    pass
def _sigmoid_derivative(x, device, alpha):
    pass
def _softsign_derivative(x, device, alpha):
    pass
def _tanh_derivative(x, device, alpha):
    pass
def _hardtanh_derivative(x, device, alpha):
    pass
def _hardsigmoid_derivative(x, device, alpha):
    pass
def _tanhshrink_derivative(x, device, alpha):
    pass
def _softshrink_derivative(x, device, alpha):
    pass
def _hardshrink_derivative(x, device, alpha):
    pass
def _softmax_derivative(x, device, alpha):
    pass



ACTIVATION_FUNCTIONS = {
    'relu': _relu,
    'leaky_relu': _leaky_relu,
    'prelu': _prelu,
    'elu': _elu,
    'gelu': _gelu,
    'swish': _swish,
    'selu': _selu,
    'softplus': _softplus,
    'mish': _mish,
    'rrelu': _rrelu,
    'hardswish': _hardswish,
    'sigmoid': _sigmoid,
    'softsign': _softsign,
    'tanh': _tanh,
    'hardtanh': _hardtanh,
    'hardsigmoid': _hardsigmoid,
    'tanhshrink': _tanhshrink,
    'softshrink': _softshrink,
    'hardshrink': _hardshrink,
    'softmax': _softmax,
}

ACTIVATION_DERIVATIVES = {
    'relu': _relu_derivative,
    'leaky_relu': _leaky_relu_derivative,
    'prelu': _prelu_derivative,
    'elu': _elu_derivative,
    'gelu': _gelu_derivative,
    'swish': _swish_derivative,
    'selu': _selu_derivative,
    'softplus': _softplus_derivative,
    'mish': _mish_derivative,
    'rrelu': _rrelu_derivative,
    'hardswish': _hardswish_derivative,
    'sigmoid': _sigmoid_derivative,
    'softsign': _softsign_derivative,
    'tanh': _tanh_derivative,
    'hardtanh': _hardtanh_derivative,
    'hardsigmoid': _hardsigmoid_derivative,
    'tanhshrink': _tanhshrink_derivative,
    'softshrink': _softshrink_derivative,
    'hardshrink': _hardshrink_derivative,
    'softmax': _softmax_derivative,
}

def activation(x, func, device, alpha=0.01):
    """
    Applies the specified activation function to the input data.

    Parameters:
    -----------
    x : np.ndarray or similar
        The input data to which the activation function will be applied.
    func : str
        The activation function to apply.
        Supported values: 'relu', 'leaky_relu', 'prelu', 'elu', 'gelu', 'swish', 'selu',
                          'softplus', 'mish', 'rrelu', 'hardswish', 'sigmoid', 'softsign',
                          'tanh', 'hardtanh', 'hardsigmoid', 'tanhshrink', 'softshrink',
                          'hardshrink', 'softmax'.
    device : object
        The computational device (CPU or GPU) that handles array operations.
    alpha : float, optional (default=0.01)
        Parameter used for activations like Leaky ReLU, PReLU, and RReLU.

    Returns:
    --------
    np.ndarray
        The result of applying the specified activation function to the input data.

    Raises:
    -------
    ValueError
        If the specified activation function is unsupported.

    Notes:
    ------
    - ReLU (Rectified Linear Unit): Returns 0 for negative inputs, otherwise returns the input value.
    - Leaky ReLU: Similar to ReLU, but allows a small negative slope (alpha * x) for x < 0.
    - PReLU (Parametric ReLU): Similar to Leaky ReLU but with a learnable parameter for the negative slope.
    - ELU (Exponential Linear Unit): Applies exponential transformation for x < 0, linear for x > 0.
    - GELU (Gaussian Error Linear Unit): Approximates a Gaussian error function. Smooth curve activation.
    - Swish: Uses sigmoid(x) * x, introducing smooth non-linearity.
    - SELU: Scaled ELU with fixed scaling factors to promote self-normalization in neural networks.
    - Softplus: Smooth approximation of ReLU, calculated as log(1 + exp(x)).
    - Mish: A newer activation that uses x * tanh(softplus(x)).
    - RReLU (Randomized Leaky ReLU): A randomized variant of Leaky ReLU used mainly for regularization.
    - HardSwish: Similar to Swish but uses a piecewise linear approximation for faster computation.
    - Sigmoid: S-shaped curve that maps any input to the range (0, 1).
    - Softsign: Another S-shaped function, but uses x / (1 + |x|) for smoother transitions.
    - Tanh: Maps input to the range (-1, 1) with a hyperbolic tangent curve.
    - HardTanh: Similar to Tanh but clamped to the range [-1, 1].
    - HardSigmoid: A faster approximation of sigmoid, producing values in the range (0, 1).
    - Tanhshrink: Subtracts the tanh activation from the input: x - tanh(x).
    - Softshrink: Shrinks the values towards zero by a threshold of alpha.
    - Hardshrink: Similar to Softshrink but with hard cutoffs at alpha and -alpha.
    - Softmax: Maps input to a probability distribution by exponentiating and normalizing the inputs.
    """
    if func not in ACTIVATION_FUNCTIONS:
        raise ValueError(f"Unsupported activation function: {func}")
    
    return ACTIVATION_FUNCTIONS[func](x, device, alpha)

def activation_derivative(x, func, device, alpha=0.01):
    """
    Computes the derivative of the specified activation function.

    Parameters:
    -----------
    x : np.ndarray or similar
        The input data on which the derivative will be computed.
    func : str
        The activation function whose derivative is to be computed.
        Supported values: 'relu', 'leaky_relu', 'prelu', 'elu', 'gelu', 'swish', 'selu',
                          'softplus', 'mish', 'rrelu', 'hardswish', 'sigmoid', 'softsign',
                          'tanh', 'hardtanh', 'hardsigmoid', 'tanhshrink', 'softshrink',
                          'hardshrink', 'softmax'.
    device : object
        The computational device (CPU or GPU) that handles array operations.
    alpha : float, optional (default=0.01)
        Parameter used for activations like Leaky ReLU, PReLU, and RReLU.

    Returns:
    --------
    np.ndarray
        The derivative of the activation function applied to the input data.

    Raises:
    -------
    ValueError
        If the specified activation function's derivative is unsupported.

    Notes:
    ------
    - The ReLU derivative is 1 if x > 0, otherwise 0.
    - The Leaky ReLU derivative is 1 if x > 0, otherwise alpha.
    - The PReLU derivative is 1 if x > 0, otherwise alpha.
    - The ELU derivative is 1 if x > 0, otherwise alpha * exp(x).
    - The GELU derivative is complex but approximated as a smooth function using tanh and polynomials.
    - The Swish derivative is sigmoid(x) + x * sigmoid'(x).
    - The SELU derivative is lam if x > 0, otherwise lam * alpha_selu * exp(x).
    - The Softplus derivative is sigmoid(x).
    - The Mish derivative is a combination of tanh(softplus(x)) and x.
    - The RReLU derivative is 1 if x > 0, otherwise alpha.
    - The HardSwish derivative is a piecewise function that ranges from 0 to 1, depending on x.
    - The Sigmoid derivative is sigmoid(x) * (1 - sigmoid(x)).
    - The Softsign derivative is 1 / (1 + |x|)^2.
    - The Tanh derivative is 1 - tanh(x)^2.
    - The HardTanh derivative is 1 in the range [-1, 1], otherwise 0.
    - The HardSigmoid derivative is 0.5 for x in [-1, 1], otherwise 0.
    - The Tanhshrink derivative is 1 - tanh(x)^2.
    - The Softshrink and Hardshrink derivatives are 1 where |x| > alpha, otherwise 0.
    - The Softmax derivative assumes usage with cross-entropy loss, resulting in softmax(x) * (1 - softmax(x)).
    """
    if func not in ACTIVATION_DERIVATIVES:
        raise ValueError(f"Unsupported activation derivative: {func}")

    return ACTIVATION_DERIVATIVES[func](x, device, alpha)