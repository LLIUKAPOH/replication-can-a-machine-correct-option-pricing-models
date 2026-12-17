"""Three sigmoid layers and a linear output. All scaling is fitted on day t."""

import numpy as np
from scipy.special import expit

WIDTHS = (2, 32, 16, 8, 1)


def initialize(rng):
    matrices = []
    for inputs, outputs in zip(WIDTHS, WIDTHS[1:]):
        limit = np.sqrt(6 / (inputs + outputs))
        weights = rng.uniform(-limit, limit, (inputs, outputs))
        matrices.extend([weights.ravel(), np.zeros(outputs)])
    return np.concatenate(matrices)


def unpack(params):
    offset = 0
    for inputs, outputs in zip(WIDTHS, WIDTHS[1:]):
        end = offset + inputs * outputs
        yield params[offset:end].reshape(inputs, outputs), params[end : end + outputs]
        offset = end + outputs


def forward(params, x):
    layers = list(unpack(params))
    states = [x]
    for weights, bias in layers[:-1]:
        states.append(expit(states[-1] @ weights + bias))
    weights, bias = layers[-1]
    return (states[-1] @ weights + bias).ravel(), states, layers


def objective(params, x, y):
    fitted, states, layers = forward(params, x)
    error = fitted - y
    derivative = (2 / len(y)) * error[:, None]
    gradients = []
    for i in reversed(range(len(layers))):
        gradients.append(derivative.sum(axis=0))
        gradients.append((states[i].T @ derivative).ravel())
        if i:
            derivative = (derivative @ layers[i][0].T) * states[i] * (1 - states[i])
    return error @ error / len(y), np.concatenate(gradients[::-1])


def scaled_cg(loss_grad, params, steps):
    """Scaled conjugate gradient with a finite-difference curvature estimate.

    Møller (1993), doi:10.1016/S0893-6080(05)80056-5. Damping and stopping
    are specified here explicitly, independently of a MATLAB toolbox release.
    """
    loss, grad = loss_grad(params)
    direction = -grad
    damping = 1e-6
    accepted = True
    updates = 0
    for _ in range(steps):
        if np.linalg.norm(grad) < 1e-6:
            break
        if accepted:
            slope = direction @ grad
            if slope >= 0:
                direction = -grad
                slope = direction @ grad
            norm_sq = direction @ direction
            epsilon = 1e-5 / np.sqrt(norm_sq)
            _, shifted = loss_grad(params + epsilon * direction)
            curvature = direction @ (shifted - grad) / epsilon
        delta = curvature + damping * norm_sq
        if delta <= 0:
            delta = damping * norm_sq
            damping -= curvature / norm_sq
        step = -slope / delta
        candidate = params + step * direction
        next_loss, next_grad = loss_grad(candidate)
        ratio = 2 * (next_loss - loss) / (step * slope)
        accepted = np.isfinite(ratio) and ratio >= 0
        if accepted:
            updates += 1
            beta = (grad - next_grad) @ next_grad / slope
            direction = -next_grad + beta * direction
            if updates % len(params) == 0:
                direction = -next_grad
            params, loss, grad = candidate, next_loss, next_grad
        if not np.isfinite(ratio) or ratio < 0.25:
            damping = min(4 * damping, 1e15)
        elif ratio > 0.75:
            damping = max(0.5 * damping, 1e-15)
    return params


def fit_correction(x, residual, seed, steps):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-10)
    x_train = (x - center) / scale
    target_mean = residual.mean()
    target_sd = max(residual.std(), 1e-10)
    target = (residual - target_mean) / target_sd

    def training_loss(params):
        return objective(params, x_train, target)

    params = scaled_cg(training_loss, initialize(np.random.default_rng(seed)), steps)

    def predict(features):
        output, _, _ = forward(params, (features - center) / scale)
        return target_mean + target_sd * output

    return predict
