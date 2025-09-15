# Databricks notebook source
# MAGIC %md
# MAGIC # Residual Networks
# MAGIC
# MAGIC Welcome to the first assignment of this week! You'll be building a very deep convolutional network, using Residual Networks (ResNets). In theory, very deep networks can represent very complex functions; but in practice, they are hard to train. Residual Networks, introduced by [He et al.](https://arxiv.org/pdf/1512.03385.pdf), allow you to train much deeper networks than were previously feasible.
# MAGIC
# MAGIC **By the end of this assignment, you'll be able to:**
# MAGIC
# MAGIC - Implement the basic building blocks of ResNets in a deep neural network using Keras
# MAGIC - Put together these building blocks to implement and train a state-of-the-art neural network for image classification
# MAGIC - Implement a skip connection in your network
# MAGIC
# MAGIC For this assignment, you'll use Keras. 
# MAGIC
# MAGIC Before jumping into the problem, run the cell below to load the required packages.
# MAGIC
# MAGIC ## Important Note on Submission to the AutoGrader
# MAGIC
# MAGIC Before submitting your assignment to the AutoGrader, please make sure you are not doing the following:
# MAGIC
# MAGIC 1. You have not added any _extra_ `print` statement(s) in the assignment.
# MAGIC 2. You have not added any _extra_ code cell(s) in the assignment.
# MAGIC 3. You have not changed any of the function parameters.
# MAGIC 4. You are not using any global variables inside your graded exercises. Unless specifically instructed to do so, please refrain from it and use the local variables instead.
# MAGIC 5. You are not changing the assignment code where it is not required, like creating _extra_ variables.
# MAGIC
# MAGIC If you do any of the following, you will get something like, `Grader Error: Grader feedback not found` (or similarly unexpected) error upon submitting your assignment. Before asking for help/debugging the errors in your assignment, check for these first. If this is the case, and you don't remember the changes you have made, you can get a fresh copy of the assignment by following these [instructions](https://www.coursera.org/learn/convolutional-neural-networks/supplement/DS4yP/h-ow-to-refresh-your-workspace).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table of Content
# MAGIC
# MAGIC - [1 - Packages](#1)
# MAGIC - [2 - The Problem of Very Deep Neural Networks](#2)
# MAGIC - [3 - Building a Residual Network](#3)
# MAGIC     - [3.1 - The Identity Block](#3-1)
# MAGIC         - [Exercise 1 - identity_block](#ex-1)
# MAGIC     - [3.2 - The Convolutional Block](#3-2)
# MAGIC         - [Exercise 2 - convolutional_block](#ex-2)
# MAGIC - [4 - Building Your First ResNet Model (50 layers)](#4)
# MAGIC     - [Exercise 3 - ResNet50](#ex-3)
# MAGIC - [5 - Test on Your Own Image (Optional/Ungraded)](#5)
# MAGIC - [6 - Bibliography](#6)

# COMMAND ----------

# MAGIC %md
# MAGIC <a name='1'></a>
# MAGIC ## 1 - Packages

# COMMAND ----------

### v3.0

# COMMAND ----------

import tensorflow as tf
import numpy as np
import scipy.misc
from tensorflow.keras.applications.resnet_v2 import ResNet50V2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet_v2 import preprocess_input, decode_predictions
from tensorflow.keras import layers
from tensorflow.keras.layers import Input, Add, Dense, Activation, ZeroPadding2D, Flatten, Conv2D, AveragePooling2D, MaxPooling2D, GlobalMaxPooling2D
from tensorflow.keras.models import Model, load_model
from resnets_utils import *
from tensorflow.keras.initializers import random_uniform, glorot_uniform, constant, identity
from tensorflow.python.framework.ops import EagerTensor
from matplotlib.pyplot import imshow


from test_utils import summary, comparator
import public_tests

%matplotlib inline
np.random.seed(1)
tf.random.set_seed(2)

# COMMAND ----------

# MAGIC %md
# MAGIC <a name='2'></a>
# MAGIC ## 2 - The Problem of Very Deep Neural Networks
# MAGIC
# MAGIC Last week, you built your first convolutional neural networks: first manually with numpy, then using Tensorflow and Keras. 
# MAGIC
# MAGIC In recent years, neural networks have become much deeper, with state-of-the-art networks evolving from having just a few layers (e.g., AlexNet) to over a hundred layers.
# MAGIC
# MAGIC * The main benefit of a very deep network is that it can represent very complex functions. It can also learn features at many different levels of abstraction, from edges (at the shallower layers, closer to the input) to very complex features (at the deeper layers, closer to the output). 
# MAGIC
# MAGIC * However, using a deeper network doesn't always help. A huge barrier to training them is vanishing gradients: very deep networks often have a gradient signal that goes to zero quickly, thus making gradient descent prohibitively slow.
# MAGIC
# MAGIC * More specifically, during gradient descent, as you backpropagate from the final layer back to the first layer, you are multiplying by the weight matrix on each step, and thus the gradient can decrease exponentially quickly to zero (or, in rare cases, grow exponentially quickly and "explode," from gaining very large values). 
# MAGIC
# MAGIC * During training, you might therefore see the magnitude (or norm) of the gradient for the shallower layers decrease to zero very rapidly as training proceeds, as shown below: 

# COMMAND ----------

# MAGIC %md
# MAGIC <img src="images/vanishing_grad_kiank.png" style="width:450px;height:220px;">
# MAGIC <caption><center> <u> <font color='purple'> <b>Figure 1</b> </u><font color='purple'>  : <b>Vanishing gradient</b> <br> The speed of learning decreases very rapidly for the shallower layers as the network trains </center></caption>
# MAGIC
# MAGIC Not to worry! You are now going to solve this problem by building a Residual Network!

# COMMAND ----------

# MAGIC %md
# MAGIC <a name='3'></a>
# MAGIC ## 3 - Building a Residual Network
# MAGIC
# MAGIC In ResNets, a "shortcut" or a "skip connection" allows the model to skip layers:  
# MAGIC
# MAGIC <img src="images/skip_connection_kiank.png" style="width:650px;height:200px;">
# MAGIC <caption><center> <u> <font color='purple'> <b>Figure 2</b> </u><font color='purple'>  : A ResNet block showing a skip-connection <br> </center></caption>
# MAGIC
# MAGIC The image on the left shows the "main path" through the network. The image on the right adds a shortcut to the main path. By stacking these ResNet blocks on top of each other, you can form a very deep network. 
# MAGIC
# MAGIC The lecture mentioned that having ResNet blocks with the shortcut also makes it very easy for one of the blocks to learn an identity function. This means that you can stack on additional ResNet blocks with little risk of harming training set performance.  
# MAGIC     
# MAGIC On that note, there is also some evidence that the ease of learning an identity function accounts for ResNets' remarkable performance even more than skip connections help with vanishing gradients.
# MAGIC
# MAGIC Two main types of blocks are used in a ResNet, depending mainly on whether the input/output dimensions are the same or different. You are going to implement both of them: the "identity block" and the "convolutional block."

# COMMAND ----------

# MAGIC %md
# MAGIC <a name='3-1'></a>
# MAGIC ### 3.1 - The Identity Block
# MAGIC
# MAGIC The identity block is the standard block used in ResNets, and corresponds to the case where the input activation (say $a^{[l]}$) has the same dimension as the output activation (say $a^{[l+2]}$). To flesh out the different steps of what happens in a ResNet's identity block, here is an alternative diagram showing the individual steps:
# MAGIC
# MAGIC <img src="images/idblock2_kiank.png" style="width:650px;height:150px;">
# MAGIC <caption><center> <u> <font color='purple'> <b>Figure 3</b> </u><font color='purple'>  : <b>Identity block.</b> Skip connection "skips over" 2 layers. </center></caption>
# MAGIC
# MAGIC The upper path is the "shortcut path." The lower path is the "main path." In this diagram, notice the CONV2D and ReLU steps in each layer. To speed up training, a BatchNorm step has been added. Don't worry about this being complicated to implement--you'll see that BatchNorm is just one line of code in Keras! 
# MAGIC
# MAGIC In this exercise, you'll actually implement a slightly more powerful version of this identity block, in which the skip connection "skips over" 3 hidden layers rather than 2 layers. It looks like this: 
# MAGIC
# MAGIC <img src="images/idblock3_kiank.png" style="width:650px;height:150px;">
# MAGIC     <caption><center> <u> <font color='purple'> <b>Figure 4</b> </u><font color='purple'>  : <b>Identity block.</b> Skip connection "skips over" 3 layers.</center></caption>

# COMMAND ----------

# MAGIC %md
# MAGIC These are the individual steps:
# MAGIC
# MAGIC First component of main path: 
# MAGIC - The first CONV2D has $F_1$ filters of shape (1,1) and a stride of (1,1). Its padding is "valid". Use 0 as the seed for the random uniform initialization: `kernel_initializer = initializer(seed=0)`. 
# MAGIC - The first BatchNorm is normalizing the 'channels' axis.
# MAGIC - Then apply the ReLU activation function. This has no hyperparameters. 
# MAGIC
# MAGIC Second component of main path:
# MAGIC - The second CONV2D has $F_2$ filters of shape $(f,f)$ and a stride of (1,1). Its padding is "same". Use 0 as the seed for the random uniform initialization: `kernel_initializer = initializer(seed=0)`.
# MAGIC - The second BatchNorm is normalizing the 'channels' axis.
# MAGIC - Then apply the ReLU activation function. This has no hyperparameters.
# MAGIC
# MAGIC Third component of main path:
# MAGIC - The third CONV2D has $F_3$ filters of shape (1,1) and a stride of (1,1). Its padding is "valid". Use 0 as the seed for the random uniform initialization: `kernel_initializer = initializer(seed=0)`. 
# MAGIC - The third BatchNorm is normalizing the 'channels' axis.
# MAGIC - Note that there is **no** ReLU activation function in this component. 
# MAGIC
# MAGIC Final step: 
# MAGIC - The `X_shortcut` and the output from the 3rd layer `X` are added together.
# MAGIC - **Hint**: The syntax will look something like `Add()([var1,var2])`
# MAGIC - Then apply the ReLU activation function. This has no hyperparameters. 
# MAGIC
# MAGIC <a name='ex-1'></a>
# MAGIC ### Exercise 1 - identity_block
# MAGIC
# MAGIC Implement the ResNet identity block. The first component of the main path has been implemented for you already! First, you should read these docs carefully to make sure you understand what's happening. Then, implement the rest. 
# MAGIC - To implement the Conv2D step: [Conv2D](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Conv2D)
# MAGIC - To implement BatchNorm: [BatchNormalization](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/BatchNormalization) `BatchNormalization(axis = 3)(X)`. If training is set to False, its weights are not updated with the new examples. I.e when the model is used in prediction mode.
# MAGIC - For the activation, use:  `Activation('relu')(X)`
# MAGIC - To add the value passed forward by the shortcut: [Add](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Add)
# MAGIC
# MAGIC We have added the initializer argument to our functions. This parameter receives an initializer function like the ones included in the package [tensorflow.keras.initializers](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/initializers) or any other custom initializer. By default it will be set to [random_uniform](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/initializers/RandomUniform)
# MAGIC
# MAGIC Remember that these functions accept a `seed` argument that can be any value you want, but that in this notebook must set to 0 for **grading purposes**.

# COMMAND ----------

# MAGIC %md
# MAGIC  Here is where you're actually using the power of the Functional API to create a shortcut path: 

# COMMAND ----------

# UNQ_C1
# GRADED FUNCTION: identity_block

def identity_block(X, f, filters, initializer=random_uniform):
    """
    Implementation of the identity block as defined in Figure 4
    
    Arguments:
    X -- input tensor of shape (m, n_H_prev, n_W_prev, n_C_prev)
    f -- integer, specifying the shape of the middle CONV's window for the main path
    filters -- python list of integers, defining the number of filters in the CONV layers of the main path
    initializer -- to set up the initial weights of a layer. Equals to random uniform initializer
    
    Returns:
    X -- output of the identity block, tensor of shape (m, n_H, n_W, n_C)
    """
    
    # Retrieve Filters
    F1, F2, F3 = filters
    
    # Save the input value. You'll need this later to add back to the main path. 
    X_shortcut = X
    
    # First component of main path
    X = Conv2D(filters = F1, kernel_size = 1, strides = (1,1), padding = 'valid', kernel_initializer = initializer(seed=0))(X)
    X = BatchNormalization(axis = 3)(X) # Default axis
    X = Activation('relu')(X)
    
    ### START CODE HERE
    ## Second component of main path (≈3 lines)
    ## Set the padding = 'same'
    X = Conv2D(filters = F2, kernel_size = f, strides = (1,1), padding = 'same', kernel_initializer = initializer(seed=0))(X)
    X = BatchNormalization(axis = 3)(X)
    X = Activation('relu')(X) 

    ## Third component of main path (≈2 lines)
    ## Set the padding = 'valid'
    X = Conv2D(filters = F3, kernel_size = 1, strides = (1,1), padding = 'valid', kernel_initializer = initializer(seed=0))(X)
    X = BatchNormalization(axis = 3)(X)
    
    ## Final step: Add shortcut value to main path, and pass it through a RELU activation (≈2 lines)
    X = Add()([X,X_shortcut])
    X = Activation('relu')(X) 
    ### END CODE HERE

    return X

# COMMAND ----------

### you cannot edit this cell

tf.keras.backend.set_learning_phase(False)

np.random.seed(1)
tf.random.set_seed(2)
X1 = np.ones((1, 4, 4, 3)) * -1
X2 = np.ones((1, 4, 4, 3)) * 1
X3 = np.ones((1, 4, 4, 3)) * 3

X = np.concatenate((X1, X2, X3), axis = 0).astype(np.float32)

A3 = identity_block(X, f=2, filters=[4, 4, 3],
                   initializer=lambda seed=0:constant(value=1))
print('\033[1mWith training=False\033[0m\n')
A3np = A3.numpy()
print(np.around(A3.numpy()[:,(0,-1),:,:].mean(axis = 3), 5))
resume = A3np[:,(0,-1),:,:].mean(axis = 3)
print(resume[1, 1, 0])

tf.keras.backend.set_learning_phase(True)

print('\n\033[1mWith training=True\033[0m\n')
np.random.seed(1)
tf.random.set_seed(2)
A4 = identity_block(X, f=2, filters=[3, 3, 3],
                   initializer=lambda seed=0:constant(value=1))
print(np.around(A4.numpy()[:,(0,-1),:,:].mean(axis = 3), 5))

public_tests.identity_block_test(identity_block)

# COMMAND ----------

# MAGIC %md
# MAGIC **Expected value**
# MAGIC
# MAGIC ```
# MAGIC With training=False
# MAGIC
# MAGIC [[[  0.        0.        0.        0.     ]
# MAGIC   [  0.        0.        0.        0.     ]]
# MAGIC
# MAGIC  [[192.99992 192.99992 192.99992  96.99996]
# MAGIC   [ 96.99996  96.99996  96.99996  48.99998]]
# MAGIC
# MAGIC  [[578.99976 578.99976 578.99976 290.99988]
# MAGIC   [290.99988 290.99988 290.99988 146.99994]]]
# MAGIC 96.99996
# MAGIC
# MAGIC With training=True
# MAGIC
# MAGIC [[[0.      0.      0.      0.     ]
# MAGIC   [0.      0.      0.      0.     ]]
# MAGIC
# MAGIC  [[0.40732 0.40732 0.40732 0.40732]
# MAGIC   [0.40732 0.40732 0.40732 0.40732]]
# MAGIC
# MAGIC  [[5.00011 5.00011 5.00011 3.25955]
# MAGIC   [3.25955 3.25955 3.25955 2.40732]]]
# MAGIC [[[  0.        0.        0.        0.     ]
# MAGIC   [  0.        0.        0.        0.     ]]
# MAGIC All tests passed!
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC <a name='3-2'></a>
# MAGIC ### 3.2 - The Convolutional Block
# MAGIC
# MAGIC The ResNet "convolutional block" is the second block type. You can use this type of block when the input and output dimensions don't match up. The difference with the identity block is that there is a CONV2D layer in the shortcut path: 
# MAGIC
# MAGIC <img src="images/convblock_kiank.png" style="width:650px;height:150px;">
# MAGIC <caption><center> <u> <font color='purple'> <b>Figure 4</b> </u><font color='purple'>  : <b>Convolutional block</b> </center></caption>
# MAGIC
# MAGIC * The CONV2D layer in the shortcut path is used to resize the input $x$ to a different dimension, so that the dimensions match up in the final addition needed to add the shortcut value back to the main path. (This plays a similar role as the matrix $W_s$ discussed in lecture.) 
# MAGIC * For example, to reduce the activation dimensions's height and width by a factor of 2, you can use a 1x1 convolution with a stride of 2. 
# MAGIC * The CONV2D layer on the shortcut path does not use any non-linear activation function. Its main role is to just apply a (learned) linear function that reduces the dimension of the input, so that the dimensions match up for the later addition step. 
# MAGIC * As for the previous exercise, the additional `initializer` argument is required for grading purposes, and it has been set by default to [glorot_uniform](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/initializers/GlorotUniform)
# MAGIC
# MAGIC The details of the convolutional block are as follows. 
# MAGIC
# MAGIC First component of main path:
# MAGIC - The first CONV2D has $F_1$ filters of shape (1,1) and a stride of (s,s). Its padding is "valid". Use 0 as the `glorot_uniform` seed `kernel_initializer = initializer(seed=0)`.
# MAGIC - The first BatchNorm is normalizing the 'channels' axis.
# MAGIC - Then apply the ReLU activation function. This has no hyperparameters. 
# MAGIC
# MAGIC Second component of main path:
# MAGIC - The second CONV2D has $F_2$ filters of shape (f,f) and a stride of (1,1). Its padding is "same".  Use 0 as the `glorot_uniform` seed `kernel_initializer = initializer(seed=0)`.
# MAGIC - The second BatchNorm is normalizing the 'channels' axis.
# MAGIC - Then apply the ReLU activation function. This has no hyperparameters. 
# MAGIC
# MAGIC Third component of main path:
# MAGIC - The third CONV2D has $F_3$ filters of shape (1,1) and a stride of (1,1). Its padding is "valid".  Use 0 as the `glorot_uniform` seed `kernel_initializer = initializer(seed=0)`.
# MAGIC - The third BatchNorm is normalizing the 'channels' axis. Note that there is no ReLU activation function in this component. 
# MAGIC
# MAGIC Shortcut path:
# MAGIC - The CONV2D has $F_3$ filters of shape (1,1) and a stride of (s,s). Its padding is "valid".  Use 0 as the `glorot_uniform` seed `kernel_initializer = initializer(seed=0)`.
# MAGIC - The BatchNorm is normalizing the 'channels' axis. 
# MAGIC
# MAGIC Final step: 
# MAGIC - The shortcut and the main path values are added together.
# MAGIC - Then apply the ReLU activation function. This has no hyperparameters. 
# MAGIC  
# MAGIC <a name='ex-2'></a>    
# MAGIC ### Exercise 2 - convolutional_block
# MAGIC     
# MAGIC Implement the convolutional block. The first component of the main path is already implemented; then it's your turn to implement the rest! As before, always use 0 as the seed for the random initialization, to ensure consistency with the grader.
# MAGIC - [Conv2D](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Conv2D)
# MAGIC - [BatchNormalization](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/BatchNormalization) (axis: Integer, the axis that should be normalized (typically the features axis)) `BatchNormalization(axis = 3)(X)`. If training is set to False, its weights are not updated with the new examples. I.e when the model is used in prediction mode.
# MAGIC - For the activation, use:  `Activation('relu')(X)`
# MAGIC - [Add](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Add)
# MAGIC     
# MAGIC We have added the initializer argument to our functions. This parameter receives an initializer function like the ones included in the package [tensorflow.keras.initializers](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/initializers) or any other custom initializer. By default it will be set to [glorot_uniform](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/initializers/GlorotUniform)
# MAGIC
# MAGIC Remember that these functions accept a `seed` argument that can be any value you want, but that in this notebook must set to 0 for **grading purposes**.

# COMMAND ----------

# UNQ_C2
# GRADED FUNCTION: convolutional_block

def convolutional_block(X, f, filters, s = 2, initializer=glorot_uniform):
    """
    Implementation of the convolutional block as defined in Figure 4
    
    Arguments:
    X -- input tensor of shape (m, n_H_prev, n_W_prev, n_C_prev)
    f -- integer, specifying the shape of the middle CONV's window for the main path
    filters -- python list of integers, defining the number of filters in the CONV layers of the main path
    s -- Integer, specifying the stride to be used
    initializer -- to set up the initial weights of a layer. Equals to Glorot uniform initializer, 
                   also called Xavier uniform initializer.
    
    Returns:
    X -- output of the convolutional block, tensor of shape (m, n_H, n_W, n_C)
    """
    
    # Retrieve Filters
    F1, F2, F3 = filters
    
    # Save the input value
    X_shortcut = X


    ##### MAIN PATH #####
    
    # First component of main path glorot_uniform(seed=0)
    X = Conv2D(filters = F1, 
               kernel_size = 1, 
               strides = (s, s), 
               padding='valid', 
               kernel_initializer = initializer(seed=0)
              )(X)
    X = BatchNormalization(axis = 3)(X)
    X = Activation('relu')(X)

    ### START CODE HERE
    
    ## Second component of main path (≈3 lines)
    X = Conv2D(filters = F2, 
               kernel_size = f, 
               strides=(1,1),
               padding = 'same',
               kernel_initializer = initializer(seed=0))(X) 
    X = BatchNormalization(axis = 3)(X) 
    X = Activation('relu')(X) 

    ## Third component of main path (≈2 lines)
    X = Conv2D(filters = F3, 
               kernel_size = 1, 
               strides =(1,1), 
               padding = 'valid',
               kernel_initializer =initializer(seed =0))(X) 
    X = BatchNormalization(axis = 3)(X)
    
    ##### SHORTCUT PATH ##### (≈2 lines)
    X_shortcut = Conv2D(filters = F3, 
                        kernel_size = 1, 
                        strides = (s,s), 
                        padding = 'valid',
                        kernel_initializer = initializer(seed = 0))(X_shortcut)
    X_shortcut = BatchNormalization(axis = 3)(X_shortcut)
    
    ### END CODE HERE

    # Final step: Add shortcut value to main path (Use this order [X, X_shortcut]), and pass it through a RELU activation
    X = Add()([X, X_shortcut])
    X = Activation('relu')(X)
    
    return X
    

# COMMAND ----------

### you cannot edit this cell

public_tests.convolutional_block_test(convolutional_block)

# COMMAND ----------

# MAGIC %md
# MAGIC **Expected value**
# MAGIC
# MAGIC ```
# MAGIC tf.Tensor(
# MAGIC [[[0.33485505 1.6415989  0.33789736 0.08511472 0.814965   0.        ]
# MAGIC   [0.17509979 1.5699672  0.2606045  0.         0.767209   0.        ]]
# MAGIC
# MAGIC  [[0.         1.4983511  0.16896994 0.         0.61830646 0.        ]
# MAGIC   [0.         1.4502985  0.11632714 0.         0.58068544 0.        ]]], shape=(2, 2, 6), dtype=float32)
# MAGIC All tests passed!
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC <a name='4'></a>  
# MAGIC ## 4 - Building Your First ResNet Model (50 layers)
# MAGIC
# MAGIC You now have the necessary blocks to build a very deep ResNet. The following figure describes in detail the architecture of this neural network. "ID BLOCK" in the diagram stands for "Identity block," and "ID BLOCK x3" means you should stack 3 identity blocks together.
# MAGIC
# MAGIC <img src="images/resnet_kiank.png" style="width:850px;height:150px;">
# MAGIC <caption><center> <u> <font color='purple'> <b>Figure 5</b> </u><font color='purple'>  : <b>ResNet-50 model</b> </center></caption>
# MAGIC
# MAGIC The details of this ResNet-50 model are:
# MAGIC - Zero-padding pads the input with a pad of (3,3)
# MAGIC - Stage 1:
# MAGIC     - The 2D Convolution has 64 filters of shape (7,7) and uses a stride of (2,2). 
# MAGIC     - BatchNorm is applied to the 'channels' axis of the input.
# MAGIC     - MaxPooling uses a (3,3) window and a (2,2) stride.
# MAGIC - Stage 2:
# MAGIC     - The convolutional block uses three sets of filters of size [64,64,256], "f" is 3, and "s" is 1.
# MAGIC     - The 2 identity blocks use three sets of filters of size [64,64,256], and "f" is 3.
# MAGIC - Stage 3:
# MAGIC     - The convolutional block uses three sets of filters of size [128,128,512], "f" is 3 and "s" is 2.
# MAGIC     - The 3 identity blocks use three sets of filters of size [128,128,512] and "f" is 3.
# MAGIC - Stage 4:
# MAGIC     - The convolutional block uses three sets of filters of size [256, 256, 1024], "f" is 3 and "s" is 2.
# MAGIC     - The 5 identity blocks use three sets of filters of size [256, 256, 1024] and "f" is 3.
# MAGIC - Stage 5:
# MAGIC     - The convolutional block uses three sets of filters of size [512, 512, 2048], "f" is 3 and "s" is 2.
# MAGIC     - The 2 identity blocks use three sets of filters of size [512, 512, 2048] and "f" is 3.
# MAGIC - The 2D Average Pooling uses a window (pool_size) of shape (2,2).
# MAGIC - The 'flatten' layer doesn't have any hyperparameters.
# MAGIC - The Fully Connected (Dense) layer reduces its input to the number of classes using a softmax activation.
# MAGIC
# MAGIC     
# MAGIC <a name='ex-3'></a>      
# MAGIC ### Exercise 3 - ResNet50 
# MAGIC     
# MAGIC Implement the ResNet with 50 layers described in the figure above. We have implemented Stages 1 and 2. Please implement the rest. (The syntax for implementing Stages 3-5 should be quite similar to that of Stage 2) Make sure you follow the naming convention in the text above. 
# MAGIC
# MAGIC You'll need to use this function: 
# MAGIC - Average pooling [see reference](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/AveragePooling2D)
# MAGIC
# MAGIC Here are some other functions we used in the code below:
# MAGIC - Conv2D: [See reference](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Conv2D)
# MAGIC - BatchNorm: [See reference](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/BatchNormalization) (axis: Integer, the axis that should be normalized (typically the features axis))
# MAGIC - Zero padding: [See reference](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/ZeroPadding2D)
# MAGIC - Max pooling: [See reference](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/MaxPool2D)
# MAGIC - Fully connected layer: [See reference](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Dense)
# MAGIC - Addition: [See reference](https://www.tensorflow.org/versions/r2.9/api_docs/python/tf/keras/layers/Add)

# COMMAND ----------

# UNQ_C3
# GRADED FUNCTION: ResNet50

def ResNet50(input_shape = (64, 64, 3), classes = 6, training=False):
    """
    Stage-wise implementation of the architecture of the popular ResNet50:
    CONV2D -> BATCHNORM -> RELU -> MAXPOOL -> CONVBLOCK -> IDBLOCK*2 -> CONVBLOCK -> IDBLOCK*3
    -> CONVBLOCK -> IDBLOCK*5 -> CONVBLOCK -> IDBLOCK*2 -> AVGPOOL -> FLATTEN -> DENSE 

    Arguments:
    input_shape -- shape of the images of the dataset
    classes -- integer, number of classes

    Returns:
    model -- a Model() instance in Keras
    """
    
    # Define the input as a tensor with shape input_shape
    X_input = Input(input_shape)

    
    # Zero-Padding
    X = ZeroPadding2D((3, 3))(X_input)
    
    # Stage 1
    X = Conv2D(64, (7, 7), strides = (2, 2), kernel_initializer = glorot_uniform(seed=0))(X)
    X = BatchNormalization(axis = 3)(X)
    X = Activation('relu')(X)
    X = MaxPooling2D((3, 3), strides=(2, 2))(X)

    # Stage 2
    X = convolutional_block(X, f = 3, filters = [64, 64, 256], s = 1)
    X = identity_block(X, 3, [64, 64, 256])
    X = identity_block(X, 3, [64, 64, 256])

    ### START CODE HERE
    
    # Use the instructions above in order to implement all of the Stages below
    # Make sure you don't miss adding any required parameter
    
    ## Stage 3 (≈4 lines)
    # `convolutional_block` with correct values of `f`, `filters` and `s` for this stage
    X = convolutional_block(X, f = 3, filters = [128, 128, 512], s = 2)
    
    # the 3 `identity_block` with correct values of `f` and `filters` for this stage
    X = identity_block(X,  3, filters = [128, 128, 512])
    X = identity_block(X,  3, filters = [128, 128, 512])
    X = identity_block(X,  3, filters = [128, 128, 512])

    # Stage 4 (≈6 lines)
    # add `convolutional_block` with correct values of `f`, `filters` and `s` for this stage
    X = convolutional_block(X , f= 3, filters = [256,256,1024], s = 2)
    
    # the 5 `identity_block` with correct values of `f` and `filters` for this stage
    X = identity_block(X,  3, filters = [256,256,1024])
    X = identity_block(X,  3, filters = [256,256,1024])
    X = identity_block(X,  3, filters = [256,256,1024])
    X = identity_block(X,  3, filters = [256,256,1024])
    X = identity_block(X,  3, filters = [256,256,1024])

    # Stage 5 (≈3 lines)
    # add `convolutional_block` with correct values of `f`, `filters` and `s` for this stage
    X = convolutional_block(X, f = 3, filters =[512,512,2048], s = 2)
    
    # the 2 `identity_block` with correct values of `f` and `filters` for this stage
    X = identity_block(X, f = 3,filters =[512,512,2048])
    X = identity_block(X, f = 3,filters =[512,512,2048])

    # AVGPOOL (≈1 line). Use "X = AveragePooling2D()(X)"
    X = AveragePooling2D()(X)
    
    ### END CODE HERE

    # output layer
    X = Flatten()(X)
    X = Dense(classes, activation='softmax', kernel_initializer = glorot_uniform(seed=0))(X)
    
    
    # Create model
    model = Model(inputs = X_input, outputs = X)

    return model

# COMMAND ----------

# MAGIC %md
# MAGIC Run the following code to build the model's graph. If your implementation is incorrect, you'll know it by checking your accuracy when running `model.fit(...)` below.

# COMMAND ----------

tf.keras.backend.set_learning_phase(True)

model = ResNet50(input_shape = (64, 64, 3), classes = 6)
print(model.summary())

# COMMAND ----------

### you cannot edit this cell

from outputs import ResNet50_summary

model = ResNet50(input_shape = (64, 64, 3), classes = 6)

comparator(summary(model), ResNet50_summary)


# COMMAND ----------

# MAGIC %md
# MAGIC As shown in the Keras Tutorial Notebook, prior to training a model, you need to configure the learning process by compiling the model.

# COMMAND ----------

np.random.seed(1)
tf.random.set_seed(2)
opt = tf.keras.optimizers.Adam(learning_rate=0.00015)
model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

# COMMAND ----------

# MAGIC %md
# MAGIC The model is now ready to be trained. The only thing you need now is a dataset!

# COMMAND ----------

# MAGIC %md
# MAGIC Let's load your old friend, the SIGNS dataset.
# MAGIC
# MAGIC <img src="images/signs_data_kiank.png" style="width:450px;height:250px;">
# MAGIC <caption><center> <u> <font color='purple'> <b>Figure 6</b> </u><font color='purple'>  : <b>SIGNS dataset</b> </center></caption>
# MAGIC

# COMMAND ----------

X_train_orig, Y_train_orig, X_test_orig, Y_test_orig, classes = load_dataset()

# Normalize image vectors
X_train = X_train_orig / 255.
X_test = X_test_orig / 255.

# Convert training and test labels to one hot matrices
Y_train = convert_to_one_hot(Y_train_orig, 6).T
Y_test = convert_to_one_hot(Y_test_orig, 6).T

print ("number of training examples = " + str(X_train.shape[0]))
print ("number of test examples = " + str(X_test.shape[0]))
print ("X_train shape: " + str(X_train.shape))
print ("Y_train shape: " + str(Y_train.shape))
print ("X_test shape: " + str(X_test.shape))
print ("Y_test shape: " + str(Y_test.shape))

# COMMAND ----------

# MAGIC %md
# MAGIC Run the following cell to train your model on 10 epochs with a batch size of 32. On a GPU, it should take less than 2 minutes. 

# COMMAND ----------

model.fit(X_train, Y_train, epochs = 10, batch_size = 32)

# COMMAND ----------

# MAGIC %md
# MAGIC **Expected Output**:
# MAGIC
# MAGIC ```
# MAGIC Epoch 1/10
# MAGIC 34/34 [==============================] - 16s 64ms/step - loss: 1.7770 - accuracy: 0.3111
# MAGIC Epoch 2/10
# MAGIC 34/34 [==============================] - 2s 50ms/step - loss: 1.1800 - accuracy: 0.5583
# MAGIC Epoch 3/10
# MAGIC 34/34 [==============================] - 2s 51ms/step - loss: 0.7900 - accuracy: 0.6935
# MAGIC Epoch 4/10
# MAGIC 34/34 [==============================] - 2s 50ms/step - loss: 0.5295 - accuracy: 0.8065
# MAGIC Epoch 5/10
# MAGIC 34/34 [==============================] - 2s 50ms/step - loss: 0.3665 - accuracy: 0.8648
# MAGIC Epoch 6/10
# MAGIC 34/34 [==============================] - 2s 50ms/step - loss: 0.3032 - accuracy: 0.8880
# MAGIC Epoch 7/10
# MAGIC 34/34 [==============================] - 2s 51ms/step - loss: 0.2456 - accuracy: 0.9194
# MAGIC Epoch 8/10
# MAGIC 34/34 [==============================] - 2s 51ms/step - loss: 0.2123 - accuracy: 0.9278
# MAGIC Epoch 9/10
# MAGIC 34/34 [==============================] - 2s 50ms/step - loss: 0.2113 - accuracy: 0.9389
# MAGIC Epoch 10/10
# MAGIC 34/34 [==============================] - 2s 50ms/step - loss: 0.1469 - accuracy: 0.9491
# MAGIC ```
# MAGIC
# MAGIC The exact values could not match, but don't worry about that. The important thing that you must see is that the loss value decreases, and the accuracy increases for the firsts 5 epochs.

# COMMAND ----------

# MAGIC %md
# MAGIC Let's see how this model (trained on only two epochs) performs on the test set.

# COMMAND ----------

preds = model.evaluate(X_test, Y_test)
print ("Loss = " + str(preds[0]))
print ("Test Accuracy = " + str(preds[1]))

# COMMAND ----------

# MAGIC %md
# MAGIC **Expected Output**:
# MAGIC
# MAGIC <table>
# MAGIC     <tr>
# MAGIC         <td>
# MAGIC             <b>Test Accuracy</b>
# MAGIC         </td>
# MAGIC         <td>
# MAGIC            >0.70
# MAGIC         </td>
# MAGIC     </tr>
# MAGIC
# MAGIC </table>

# COMMAND ----------

# MAGIC %md
# MAGIC For the purposes of this assignment, you've been asked to train the model for ten epochs. You can see that it performs well. The online grader will only run your code for a small number of epochs as well. Please go ahead and submit your assignment. 

# COMMAND ----------

# MAGIC %md
# MAGIC After you have finished this official (graded) part of this assignment, you can also optionally train the ResNet for more iterations, if you want. It tends to get much better performance when trained for ~20 epochs, but this does take more than an hour when training on a CPU. 
# MAGIC
# MAGIC Using a GPU, this ResNet50 model's weights were trained on the SIGNS dataset. You can load and run the trained model on the test set in the cells below. It may take ≈1min to load the model. Have fun! 

# COMMAND ----------

pre_trained_model = load_model('resnet50.h5')

# COMMAND ----------

preds = pre_trained_model.evaluate(X_test, Y_test)
print ("Loss = " + str(preds[0]))
print ("Test Accuracy = " + str(preds[1]))

# COMMAND ----------

# MAGIC %md
# MAGIC **Congratulations** on finishing this assignment! You've now implemented a state-of-the-art image classification system! Woo hoo! 
# MAGIC
# MAGIC ResNet50 is a powerful model for image classification when it's trained for an adequate number of iterations. Hopefully, from this point, you can use what you've learned and apply it to your own classification problem to perform state-of-the-art accuracy.

# COMMAND ----------

# MAGIC %md
# MAGIC <font color = 'blue'>
# MAGIC
# MAGIC **What you should remember**:
# MAGIC
# MAGIC - Very deep "plain" networks don't work in practice because vanishing gradients make them hard to train.  
# MAGIC - Skip connections help address the Vanishing Gradient problem. They also make it easy for a ResNet block to learn an identity function. 
# MAGIC - There are two main types of blocks: The **identity block** and the **convolutional block**. 
# MAGIC - Very deep Residual Networks are built by stacking these blocks together.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Free Up Resources for Other Learners
# MAGIC
# MAGIC If you don't plan on continuing to the next `Optional` section, help us to provide our learners a smooth learning experience, by freeing up the resources used by your assignment by running the cell below so that the other learners can take advantage of those resources just as much as you did. Thank you!
# MAGIC
# MAGIC **Note**: 
# MAGIC - Run the cell below when you are done with the assignment and are ready to submit it for grading.
# MAGIC - When you'll run it, a pop up will open, click `Ok`.
# MAGIC - Running the cell will `restart the kernel`.

# COMMAND ----------

# %%javascript
# IPython.notebook.save_checkpoint();
# if (confirm("Clear memory?") == true)
# {
#     IPython.notebook.kernel.restart();
# }

# COMMAND ----------

# MAGIC %md
# MAGIC <a name='5'></a>  
# MAGIC ## 5 - Test on Your Own Image (Optional/Ungraded)

# COMMAND ----------

# MAGIC %md
# MAGIC If you wish, you can also take a picture of your own hand and see the output of the model. To do this:
# MAGIC     1. Click on "File" in the upper bar of this notebook, then click "Open" to go on your Coursera Hub.
# MAGIC     2. Add your image to this Jupyter Notebook's directory, in the "images" folder
# MAGIC     3. Write your image's name in the following code
# MAGIC     4. Run the code and check if the algorithm is right! 

# COMMAND ----------

img_path = 'images/download.jpeg'
img = image.load_img(img_path, target_size=(64, 64))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = x/255.0
x2 = x 
print('Input image shape:', x.shape)
imshow(img)
prediction = pre_trained_model.predict(x2)
print("Class prediction vector [p(0), p(1), p(2), p(3), p(4), p(5)] = ", prediction)
print("Class:", np.argmax(prediction))


# COMMAND ----------

# MAGIC %md
# MAGIC Even though the model has high accuracy, it might be performing poorly on your own set of images. Notice that, the shape of the pictures, the lighting where the photos were taken, and all of the preprocessing steps can have an impact on the performance of the model. Considering everything you have learned in this specialization so far, what do you think might be the cause here?
# MAGIC
# MAGIC *Hint*: It might be related to some distributions. Can you come up with a potential solution ?

# COMMAND ----------

# MAGIC %md
# MAGIC You can also print a summary of your model by running the following code.

# COMMAND ----------

pre_trained_model.summary()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Free Up Resources for Other Learners
# MAGIC
# MAGIC In order to provide our learners a smooth learning experience, please free up the resources used by your assignment by running the cell below so that the other learners can take advantage of those resources just as much as you did. Thank you!
# MAGIC
# MAGIC **Note**: 
# MAGIC - Run the cell below when you are done with the assignment and are ready to submit it for grading.
# MAGIC - When you'll run it, a pop up will open, click `Ok`.
# MAGIC - Running the cell will `restart the kernel`.

# COMMAND ----------

# MAGIC %%javascript
# MAGIC IPython.notebook.save_checkpoint();
# MAGIC if (confirm("Clear memory?") == true)
# MAGIC {
# MAGIC     IPython.notebook.kernel.restart();
# MAGIC }

# COMMAND ----------

# MAGIC %md
# MAGIC <a name='6'></a>  
# MAGIC ## 6 - Bibliography
# MAGIC
# MAGIC This notebook presents the ResNet algorithm from He et al. (2015). The implementation here also took significant inspiration and follows the structure given in the GitHub repository of Francois Chollet: 
# MAGIC
# MAGIC - Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun - [Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
# MAGIC - Francois Chollet's GitHub repository: https://github.com/fchollet/deep-learning-models/blob/master/resnet50.py
# MAGIC

# COMMAND ----------

