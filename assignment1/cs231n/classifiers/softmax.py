from builtins import range
import numpy as np
from random import shuffle
from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg):
    """
    Softmax loss function, naive implementation (with loops)

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg: (float) regularization strength

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """
    loss = 0.0
    dW = np.zeros_like(W)

    #############################################################################
    # TODO: Compute the softmax loss and its gradient using explicit loops.     #
    # Store the loss in loss and the gradient in dW. If you are not careful     #
    # here, it is easy to run into numeric instability. Don't forget the        #
    # regularization!                                                           #
    #############################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    num_train = X.shape[0]
    num_classes = W.shape[1]

    for i in range(num_train):
        scores = X[i].dot(W) # raw scores
        scores -= np.max(scores) # preventing explosion of exp
        
        exp_scores = np.exp(scores)
        probs = exp_scores / np.sum(exp_scores) # softmax
        
        loss += -np.log(probs[y[i]] + 1e-8)
        
        for j in range(num_classes): # calculating gradient for each class
            if j == y[i]: # the correct class
                dW[:, j] += X[i] * (probs[j] - 1)
            else: # incorrect classes
                dW[:, j] += X[i] * probs[j]

    # average loss and gradient over batch size
    loss /= num_train
    dW /= num_train

    # L2 Regularization 
    loss += reg * np.sum(W * W)
    dW += 2 * reg * W

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    return loss, dW


def softmax_loss_vectorized(W, X, y, reg):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    loss = 0.0
    dW = np.zeros_like(W)

    #############################################################################
    # TODO: Compute the softmax loss and its gradient using no explicit loops.  #
    # Store the loss in loss and the gradient in dW. If you are not careful     #
    # here, it is easy to run into numeric instability. Don't forget the        #
    # regularization!                                                           #
    #############################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    num_train = X.shape[0]

    scores = X.dot(W)

    scores -= np.max(scores, axis=1, keepdims=True) # preventing exp explosion

    exp_scores = np.exp(scores)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    # compute Loss
    correct_class_probs = probs[np.arange(num_train), y]
    loss = np.sum(-np.log(correct_class_probs + 1e-8)) / num_train
    loss += reg * np.sum(W * W)

    # compute Gradient
    probs[np.arange(num_train), y] -= 1
    
    # average gradient over batch size and chain rule
    dW = X.T.dot(probs) / num_train
    
    # L2 regularization gradient
    dW += 2 * reg * W

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    return loss, dW