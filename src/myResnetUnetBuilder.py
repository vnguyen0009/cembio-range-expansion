import numpy as np
#import pandas as pd 
import matplotlib.pyplot as plt
import tifffile
import tensorflow as tf
from tensorflow import keras

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Conv2DTranspose, BatchNormalization, Dropout, Lambda
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import MeanIoU
from tensorflow.keras import backend as K
from tensorflow.keras import layers
from tensorflow.keras import models
from tensorflow.keras import utils

def get_submodules_from_keras():
#     backend = K #kwargs.get('backend', _KERAS_BACKEND)
#     layers = layers #kwargs.get('layers', _KERAS_LAYERS)
#     models = models #kwargs.get('models', _KERAS_MODELS)
#     utils = utils #kwargs.get('utils', _KERAS_UTILS)
#     for key in kwargs.keys():
#         if key not in ['backend', 'layers', 'models', 'utils']:
#             raise TypeError('Invalid keyword argument: %s', key)
    return K, layers, models, utils

def block1_dep2(x, filters, kernel_size=3, stride=1,
           conv_shortcut=True, name=None):
    
    """A residual block.

    # Arguments
        x: input tensor.
        filters: integer, filters of the bottleneck layer.
        kernel_size: default 3, kernel size of the bottleneck layer.
        stride: default 1, stride of the first layer.
        conv_shortcut: default True, use convolution shortcut if True,
            otherwise identity shortcut.
        name: string, block label.

    # Returns
        Output tensor for the residual block.
    """
    bn_axis = 3 if backend.image_data_format() == 'channels_last' else 1

    if conv_shortcut is True:
        shortcut = layers.Conv2D( filters, 1, strides=stride,
                                 name=name + '_0_conv')(x)
        shortcut = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                             name=name + '_0_bn')(shortcut)
    else:
        shortcut = x

    x = layers.Conv2D(filters, kernel_size, strides=stride, padding='SAME', name=name + '_1_conv')(x)
    x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                  name=name + '_1_bn')(x)
    x = layers.Activation('relu', name=name + '_1_relu')(x)

    x = layers.Conv2D(filters, kernel_size, padding='SAME',
                      name=name + '_2_conv')(x)
    x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                  name=name + '_2_bn')(x)
    
    #    x = layers.Activation('relu', name=name + '_2_relu')(x)

    #     x = layers.Conv2D(4 * filters, 1, name=name + '_3_conv')(x)
    #     x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
    #                                   name=name + '_3_bn')(x)
    
    x = layers.Add(name=name + '_add')([shortcut, x])
    x = layers.Activation('relu', name=name + '_out')(x)
    return x

def stack1_dep2(x, filters, blocks, stride1=2, name=None):
    """A set of stacked residual blocks.

    # Arguments
        x: input tensor.
        filters: integer, filters of the bottleneck layer in a block.
        blocks: integer, blocks in the stacked blocks.
        stride1: default 2, stride of the first layer in the first block.
        name: string, stack label.

    # Returns
        Output tensor for the stacked blocks.
    """
    x = block1_dep2(x, filters, stride=stride1, name=name + '_block1')
    for i in range(2, blocks + 1):
        x = block1_dep2(x, filters, conv_shortcut=False, name=name + '_block' + str(i))
    return x

def block1(x, filters, kernel_size=3, stride=1,
           conv_shortcut=True, name=None):
    """A residual block.

    # Arguments
        x: input tensor.
        filters: integer, filters of the bottleneck layer.
        kernel_size: default 3, kernel size of the bottleneck layer.
        stride: default 1, stride of the first layer.
        conv_shortcut: default True, use convolution shortcut if True,
            otherwise identity shortcut.
        name: string, block label.

    # Returns
        Output tensor for the residual block.
    """
    bn_axis = 3 if backend.image_data_format() == 'channels_last' else 1

    if conv_shortcut is True:
        shortcut = layers.Conv2D(4 * filters, 1, strides=stride,
                                 name=name + '_0_conv')(x)
        shortcut = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                             name=name + '_0_bn')(shortcut)
    else:
        shortcut = x

    x = layers.Conv2D(filters, 1, strides=stride, name=name + '_1_conv')(x)
    x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                  name=name + '_1_bn')(x)
    x = layers.Activation('relu', name=name + '_1_relu')(x)

    x = layers.Conv2D(filters, kernel_size, padding='SAME',
                      name=name + '_2_conv')(x)
    x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                  name=name + '_2_bn')(x)
    x = layers.Activation('relu', name=name + '_2_relu')(x)

    x = layers.Conv2D(4 * filters, 1, name=name + '_3_conv')(x)
    x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                  name=name + '_3_bn')(x)

    x = layers.Add(name=name + '_add')([shortcut, x])
    x = layers.Activation('relu', name=name + '_out')(x)
    return x


def stack1(x, filters, blocks, stride1=2, name=None):
    """A set of stacked residual blocks.

    # Arguments
        x: input tensor.
        filters: integer, filters of the bottleneck layer in a block.
        blocks: integer, blocks in the stacked blocks.
        stride1: default 2, stride of the first layer in the first block.
        name: string, stack label.

    # Returns
        Output tensor for the stacked blocks.
    """
    x = block1(x, filters, stride=stride1, name=name + '_block1')
    for i in range(2, blocks + 1):
        x = block1(x, filters, conv_shortcut=False, name=name + '_block' + str(i))
    return x


def block2_dep2(x, filters, kernel_size=3, stride=1,
           conv_shortcut=False, name=None):
    """A residual block.

    # Arguments
        x: input tensor.
        filters: integer, filters of the bottleneck layer.
        kernel_size: default 3, kernel size of the bottleneck layer.
        stride: default 1, stride of the first layer.
        conv_shortcut: default False, use convolution shortcut if True,
            otherwise identity shortcut.
        name: string, block label.

    # Returns
        Output tensor for the residual block.
    """
    bn_axis = 3 if backend.image_data_format() == 'channels_last' else 1

    preact = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                       name=name + '_preact_bn')(x)
    preact = layers.Activation('relu', name=name + '_preact_relu')(preact)

    if conv_shortcut is True:
        shortcut = layers.Conv2D( filters, 1, strides=stride,
                                 name=name + '_0_conv')(preact)
    else:
        shortcut = layers.MaxPooling2D(1, strides=stride)(x) if stride > 1 else x

    x = layers.Conv2D(filters, kernel_size, padding='SAME',strides=1, use_bias=False,
                      name=name + '_1_conv')(preact)
    x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                  name=name + '_1_bn')(x)
    x = layers.Activation('relu', name=name + '_1_relu')(x)

    x = layers.ZeroPadding2D(padding=((1, 1), (1, 1)), name=name + '_2_pad')(x)
    x = layers.Conv2D(filters, kernel_size, strides=stride,
                      use_bias=False, name=name + '_2_conv')(x)
    #x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
     #                             name=name + '_2_bn')(x)
    #x = layers.Activation('relu', name=name + '_2_relu')(x)

    #x = layers.Conv2D(4 * filters, 1, name=name + '_3_conv')(x)
    x = layers.Add(name=name + '_out')([shortcut, x])
    return x

def stack2_dep2(x, filters, blocks, stride1=2, name=None):
    """A set of stacked residual blocks.

    # Arguments
        x: input tensor.
        filters: integer, filters of the bottleneck layer in a block.
        blocks: integer, blocks in the stacked blocks.
        stride1: default 2, stride of the first layer in the first block.
        name: string, stack label.

    # Returns
        Output tensor for the stacked blocks.
    """
    x = block2_dep2(x, filters, conv_shortcut=True, name=name + '_block1')
    for i in range(2, blocks):
        x = block2(x, filters, name=name + '_block' + str(i))
    x = block2_dep2(x, filters, stride=stride1, name=name + '_block' + str(blocks))
    return x

def block2(x, filters, kernel_size=3, stride=1,
           conv_shortcut=False, name=None):
    """A residual block.

    # Arguments
        x: input tensor.
        filters: integer, filters of the bottleneck layer.
        kernel_size: default 3, kernel size of the bottleneck layer.
        stride: default 1, stride of the first layer.
        conv_shortcut: default False, use convolution shortcut if True,
            otherwise identity shortcut.
        name: string, block label.

    # Returns
        Output tensor for the residual block.
    """
    bn_axis = 3 if backend.image_data_format() == 'channels_last' else 1

    preact = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                       name=name + '_preact_bn')(x)
    preact = layers.Activation('relu', name=name + '_preact_relu')(preact)

    if conv_shortcut is True:
        shortcut = layers.Conv2D(4 * filters, 1, strides=stride,
                                 name=name + '_0_conv')(preact)
    else:
        shortcut = layers.MaxPooling2D(1, strides=stride)(x) if stride > 1 else x

    x = layers.Conv2D(filters, 1, strides=1, use_bias=False,
                      name=name + '_1_conv')(preact)
    x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                  name=name + '_1_bn')(x)
    x = layers.Activation('relu', name=name + '_1_relu')(x)

    x = layers.ZeroPadding2D(padding=((1, 1), (1, 1)), name=name + '_2_pad')(x)
    x = layers.Conv2D(filters, kernel_size, strides=stride,
                      use_bias=False, name=name + '_2_conv')(x)
    x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                  name=name + '_2_bn')(x)
    x = layers.Activation('relu', name=name + '_2_relu')(x)

    x = layers.Conv2D(4 * filters, 1, name=name + '_3_conv')(x)
    x = layers.Add(name=name + '_out')([shortcut, x])
    return x


def stack2(x, filters, blocks, stride1=2, name=None):
    """A set of stacked residual blocks.

    # Arguments
        x: input tensor.
        filters: integer, filters of the bottleneck layer in a block.
        blocks: integer, blocks in the stacked blocks.
        stride1: default 2, stride of the first layer in the first block.
        name: string, stack label.

    # Returns
        Output tensor for the stacked blocks.
    """
    x = block2(x, filters, conv_shortcut=True, name=name + '_block1')
    for i in range(2, blocks):
        x = block2(x, filters, name=name + '_block' + str(i))
    x = block2(x, filters, stride=stride1, name=name + '_block' + str(blocks))
    return x



def ResNet(stack_fn,
           preact,
           use_bias,
           model_name='resnet',
           include_top=True,
           weights='imagenet',
           input_tensor=None,
           input_shape=(None,None,3),
           pooling=None,
           classes=1000,
           **kwargs):
    """Instantiates the ResNet, ResNetV2, and ResNeXt architecture.

    Optionally loads weights pre-trained on ImageNet.
    Note that the data format convention used by the model is
    the one specified in your Keras config at `~/.keras/keras.json`.

    # Arguments
        stack_fn: a function that returns output tensor for the
            stacked residual blocks.
        preact: whether to use pre-activation or not
            (True for ResNetV2, False for ResNet and ResNeXt).
        use_bias: whether to use biases for convolutional layers or not
            (True for ResNet and ResNetV2, False for ResNeXt).
        model_name: string, model name.
        include_top: whether to include the fully-connected
            layer at the top of the network.
        weights: one of `None` (random initialization),
              'imagenet' (pre-training on ImageNet),
              or the path to the weights file to be loaded.
        input_tensor: optional Keras tensor
            (i.e. output of `layers.Input()`)
            to use as image input for the model.
        input_shape: optional shape tuple, only to be specified
            if `include_top` is False (otherwise the input shape
            has to be `(224, 224, 3)` (with `channels_last` data format)
            or `(3, 224, 224)` (with `channels_first` data format).
            It should have exactly 3 inputs channels.
        pooling: optional pooling mode for feature extraction
            when `include_top` is `False`.
            - `None` means that the output of the model will be
                the 4D tensor output of the
                last convolutional layer.
            - `avg` means that global average pooling
                will be applied to the output of the
                last convolutional layer, and thus
                the output of the model will be a 2D tensor.
            - `max` means that global max pooling will
                be applied.
        classes: optional number of classes to classify images
            into, only to be specified if `include_top` is True, and
            if no `weights` argument is specified.

    # Returns
        A Keras model instance.

    # Raises
        ValueError: in case of invalid argument for `weights`,
            or invalid input shape.
    """
    global backend, layers, models, keras_utils
    backend, layers, models, keras_utils = get_submodules_from_keras()

    # if not (weights in {'imagenet', None} or os.path.exists(weights)):
    #     raise ValueError('The `weights` argument should be either '
    #                      '`None` (random initialization), `imagenet` '
    #                      '(pre-training on ImageNet), '
    #                      'or the path to the weights file to be loaded.')

    # if weights == 'imagenet' and include_top and classes != 1000:
    #     raise ValueError('If using `weights` as `"imagenet"` with `include_top`'
    #                      ' as true, `classes` should be 1000')

    # Determine proper input shape
    #input_shape = input_shape = (224,224,3)(None,None,n_chan)
#     _obtain_input_shape(input_shape,
#                                       default_size=224,
#                                       min_size=32,
#                                       data_format=backend.image_data_format(),
#                                       require_flatten=include_top,
#                                       weights=weights)

    #if input_tensor is None:
    #img_input = layers.Input(shape=input_shape)
    # else:
    #     if not backend.is_keras_tensor(input_tensor):
    #         img_input = layers.Input(tensor=input_tensor, shape=input_shape)
    #     else:
    #         img_input = input_tensor

    img_input = layers.Input(shape=input_shape)
    bn_axis = 3 if backend.image_data_format() == 'channels_last' else 1
    
    # conv 1 is not a res block
    x = layers.ZeroPadding2D(padding=((3, 3), (3, 3)), name='conv1_pad')(img_input)
    x = layers.Conv2D(64, 7, strides=2, use_bias=use_bias, name='conv1_conv')(x)

    if preact is False:
        x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                      name='conv1_bn')(x)
        x = layers.Activation('relu', name='conv1_relu')(x)

    x = layers.ZeroPadding2D(padding=((1, 1), (1, 1)), name='pool1_pad')(x)
    x = layers.MaxPooling2D(3, strides=2, name='pool1_pool')(x)

    # this is the sequence of res blocks:
    x = stack_fn(x)

    if preact is True:
        x = layers.BatchNormalization(axis=bn_axis, epsilon=1.001e-5,
                                      name='post_bn')(x)
        x = layers.Activation('relu', name='post_relu')(x)

    if include_top:
        x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
        x = layers.Dense(classes, activation='softmax', name='probs')(x)
    else:
        if pooling == 'avg':
            x = layers.GlobalAveragePooling2D(name='avg_pool')(x)
        elif pooling == 'max':
            x = layers.GlobalMaxPooling2D(name='max_pool')(x)

    # Ensure that the model takes into account
    # any potential predecessors of `input_tensor`.
    if input_tensor is not None:
        inputs = keras_utils.get_source_inputs(input_tensor)
    else:
        inputs = img_input

    # Create model.
    model = models.Model(inputs, x, name=model_name)

    # # Load weights.
    # if (weights == 'imagenet') and (model_name in WEIGHTS_HASHES):
    #     if include_top:
    #         file_name = model_name + '_weights_tf_dim_ordering_tf_kernels.h5'
    #         file_hash = WEIGHTS_HASHES[model_name][0]
    #     else:
    #         file_name = model_name + '_weights_tf_dim_ordering_tf_kernels_notop.h5'
    #         file_hash = WEIGHTS_HASHES[model_name][1]
    #     weights_path = keras_utils.get_file(file_name,
    #                                         BASE_WEIGHTS_PATH + file_name,
    #                                         cache_subdir='models',
    #                                         file_hash=file_hash)
    #     by_name = True if 'resnext' in model_name else False
    #     model.load_weights(weights_path, by_name=by_name)
    # elif weights is not None:
    #     model.load_weights(weights)

    return model

def myResNet18(include_top=True,
             weights='imagenet',
             input_tensor=None,
             input_shape=None,
             pooling=None,
             classes=1000,
             **kwargs):
    def stack_fn(x):
        x = stack1_dep2(x, 64, 2, stride1=1, name='conv2')
        x = stack1_dep2(x, 128, 2, name='conv3')
        x = stack1_dep2(x, 256, 2, name='conv4')
        x = stack1_dep2(x, 512, 2, name='conv5')
        return x
    return ResNet(stack_fn, False, True, 'resnet18',
                  include_top, weights,
                  input_tensor, input_shape,
                  pooling, classes,
                  **kwargs)
# def myResNet18v2(include_top=True,
#              weights='imagenet',
#              input_tensor=None,
#              input_shape=None,
#              pooling=None,
#              classes=1000,
#              **kwargs):
#     def stack_fn(x):
#         x = stack2_dep2(x, 64, 2, stride1=1, name='conv2')
#         x = stack2_dep2(x, 128, 2, name='conv3')
#         x = stack2_dep2(x, 256, 2, name='conv4')
#         x = stack2_dep2(x, 512, 2, name='conv5')
#         return x
#     return ResNet(stack_fn, True, True, 'resnet18v2',
#                   include_top, weights,
#                   input_tensor, input_shape,
#                   pooling, classes,
#                   **kwargs)

# def ResNet50(include_top=True,
#              weights='imagenet',
#              input_tensor=None,
#              input_shape=None,
#              pooling=None,
#              classes=1000,
#              **kwargs):
#     def stack_fn(x):
#         x = stack1(x, 64, 3, stride1=1, name='conv2')
#         x = stack1(x, 128, 4, name='conv3')
#         x = stack1(x, 256, 6, name='conv4')
#         x = stack1(x, 512, 3, name='conv5')
#         return x
#     return ResNet(stack_fn, False, True, 'resnet50',
#                   include_top, weights,
#                   input_tensor, input_shape,
#                   pooling, classes,
#                   **kwargs)



# def ResNet50V2(include_top=True,
#                weights='imagenet',
#                input_tensor=None,
#                input_shape=None,
#                pooling=None,
#                classes=1000,
#                **kwargs):
#     def stack_fn(x):
#         x = stack2(x, 64, 3, name='conv2')
#         x = stack2(x, 128, 4, name='conv3')
#         x = stack2(x, 256, 6, name='conv4')
#         x = stack2(x, 512, 3, stride1=1, name='conv5')
#         return x
#     return ResNet(stack_fn, True, True, 'resnet50v2',
#                   include_top, weights,
#                   input_tensor, input_shape,
#                   pooling, classes,
#                   **kwargs)




def Conv2dBn(
        filters,
        kernel_size,
        strides=(1, 1),
        padding='valid',
        data_format=None,
        dilation_rate=(1, 1),
        activation=None,
        kernel_initializer='glorot_uniform',
        bias_initializer='zeros',
        kernel_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
        use_batchnorm=False,
        **kwargs
):
    """Extension of Conv2D layer with batchnorm"""

    conv_name, act_name, bn_name = None, None, None
    block_name = kwargs.pop('name', None)
    #backend, layers, models, keras_utils = get_submodules_from_kwargs(kwargs)

    if block_name is not None:
        conv_name = block_name + '_conv'

    if block_name is not None and activation is not None:
        act_str = activation.__name__ if callable(activation) else str(activation)
        act_name = block_name + '_' + act_str

    if block_name is not None and use_batchnorm:
        bn_name = block_name + '_bn'

    bn_axis = 3 if backend.image_data_format() == 'channels_last' else 1

    def wrapper(input_tensor):

        x = layers.Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            strides=strides,
            padding=padding,
            data_format=data_format,
            dilation_rate=dilation_rate,
            activation=None,
            use_bias=not (use_batchnorm),
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            activity_regularizer=activity_regularizer,
            kernel_constraint=kernel_constraint,
            bias_constraint=bias_constraint,
            name=conv_name,
        )(input_tensor)

        if use_batchnorm:
            x = layers.BatchNormalization(axis=bn_axis, name=bn_name)(x)

        if activation:
            x = layers.Activation(activation, name=act_name)(x)

        return x

    return wrapper


def Conv3x3BnReLU(filters, use_batchnorm, name=None):
    #kwargs = get_submodules()

    def wrapper(input_tensor):
        return Conv2dBn(
            filters,
            kernel_size=3,
            activation='relu',
            kernel_initializer='he_uniform',
            padding='same',
            use_batchnorm=use_batchnorm,
            name=name,
        )(input_tensor)

    return wrapper


def DecoderUpsamplingX2Block(filters, stage, use_batchnorm=False):
    up_name = 'dec_st{}_upsampling'.format(stage)
    conv1_name = 'dec_st{}a'.format(stage)
    conv2_name = 'dec_st{}b'.format(stage)
    concat_name = 'dec_st{}_concat'.format(stage)

    concat_axis = 3 if backend.image_data_format() == 'channels_last' else 1

    def wrapper(input_tensor, skip=None):
        x = layers.UpSampling2D(size=2, name=up_name)(input_tensor)

        if skip is not None:
            x = layers.Concatenate(axis=concat_axis, name=concat_name)([x, skip])

        x = Conv3x3BnReLU(filters, use_batchnorm, name=conv1_name)(x)
        x = Conv3x3BnReLU(filters, use_batchnorm, name=conv2_name)(x)

        return x

    return wrapper

def build_unet(
        backbone,
        decoder_block,
        skip_connection_layers,
        decoder_filters=(256, 128, 64, 32, 16),
        n_upsample_blocks=5,
        classes=1,
        activation='sigmoid',
        use_batchnorm=True
):
    input_ = backbone.input
    x = backbone.output

    # extract skip connections
    skips = ([backbone.get_layer(name=i).output if isinstance(i, str)
              else backbone.get_layer(index=i).output for i in skip_connection_layers])

    # add center block if previous operation was maxpooling (for vgg models)
    if isinstance(backbone.layers[-1], layers.MaxPooling2D):
        x = Conv3x3BnReLU(512, use_batchnorm, name='center_block1')(x)
        x = Conv3x3BnReLU(512, use_batchnorm, name='center_block2')(x)

    # building decoder blocks
    for i in range(n_upsample_blocks):

        if i < len(skips):
            skip = skips[i]
        else:
            skip = None
            
        x = decoder_block(decoder_filters[i], stage=i, use_batchnorm=use_batchnorm)(x, skip)


    # model head (define number of output classes)
    x = layers.Conv2D(
        filters=classes,
        kernel_size=(3, 3),
        padding='same',
        use_bias=True,
        kernel_initializer='glorot_uniform',
        name='final_conv',
    )(x)
    x = layers.Activation(activation, name=activation)(x)

    # create keras model instance
    model = models.Model(input_, x)

    return model


def build_unet_deepSup(
        backbone,
        decoder_block,
        skip_connection_layers,
        decoder_filters=(256, 128, 64, 32, 16),
        n_upsample_blocks=5,
        classes=1,
        activation='sigmoid',
        use_batchnorm=True
):
    input_ = backbone.input
    x = backbone.output

    # extract skip connections
    skips = ([backbone.get_layer(name=i).output if isinstance(i, str)
              else backbone.get_layer(index=i).output for i in skip_connection_layers])

    # add center block if previous operation was maxpooling (for vgg models)
    if isinstance(backbone.layers[-1], layers.MaxPooling2D):
        x = Conv3x3BnReLU(512, use_batchnorm, name='center_block1')(x)
        x = Conv3x3BnReLU(512, use_batchnorm, name='center_block2')(x)

    # building decoder blocks
    side_out = []
    for i in range(n_upsample_blocks):

        if i < len(skips):
            skip = skips[i]
        else:
            skip = None
            
        x = decoder_block(decoder_filters[i], stage=i, use_batchnorm=use_batchnorm)(x, skip)
        
        if i>0:
            side_out.append(layers.Activation(activation, name=activation+'_{}'.format(i))(layers.Conv2D(
                    filters=classes,
                    kernel_size=(3, 3),
                    padding='same',
                    use_bias=True,
                    kernel_initializer='glorot_uniform',
                    name='final_conv_{}'.format(i),
                    )(x)))

    # # model head (define number of output classes)
    # x = layers.Conv2D(
    #     filters=classes,
    #     kernel_size=(3, 3),
    #     padding='same',
    #     use_bias=True,
    #     kernel_initializer='glorot_uniform',
    #     name='final_conv',
    # )(x)
    # x = layers.Activation(activation, name=activation)(x)

    # create keras model instance
    model = models.Model(input_, side_out)

    return model

def build_unet_drop_skip(
        backbone,
        decoder_block,
        skip_connection_layers,
        decoder_filters=(256, 128, 64, 32, 16),
        n_upsample_blocks=5,
        classes=1,
        activation='sigmoid',
        use_batchnorm=True,
        drop_rate=0.3
):
    input_ = backbone.input
    x = backbone.output

    # Extract skip connections
    skips = ([backbone.get_layer(name=i).output if isinstance(i, str)
              else backbone.get_layer(index=i).output for i in skip_connection_layers])

    # Define shared decoder blocks (to be reused with and without dropout)
    decoder_blocks = []
    for i in range(n_upsample_blocks):
        decoder_blocks.append(decoder_block(decoder_filters[i], stage=i, use_batchnorm=use_batchnorm))

    # Building the standard model
    x_standard = x
    for i, block in enumerate(decoder_blocks):
        skip = skips[i] if i < len(skips) else None
        x_standard = block(x_standard, skip)

    # Model head for standard model
    x_standard = layers.Conv2D(filters=classes, kernel_size=(3, 3), padding='same', use_bias=True, kernel_initializer='glorot_uniform')(x_standard)
    x_standard = layers.Activation(activation)(x_standard)

    # Building the perturbed model
    x_perturbed = x
    perturbed_skips = [layers.SpatialDropout2D(drop_rate)(sk) for sk in skips]
    for i, block in enumerate(decoder_blocks):
        skip = perturbed_skips[i] if i < len(perturbed_skips) else None
        x_perturbed = block(x_perturbed, skip)

    # Model head for perturbed model
    x_perturbed = layers.Conv2D(filters=classes, kernel_size=(3, 3), padding='same', use_bias=True, kernel_initializer='glorot_uniform')(x_perturbed)
    x_perturbed = layers.Activation(activation)(x_perturbed)

    # Create Keras model instances
    model_standard = models.Model(inputs=input_, outputs=x_standard)
    model_perturbed = models.Model(inputs=input_, outputs=x_perturbed)

    return model_standard, model_perturbed


def get_resnet18_unet(input_shape = (256,256,1),classes = 1,activation = "sigmoid",
                      decoder_filters = (256, 128, 64, 32, 16),
                      encoder_features = ['conv4_block2_out','conv3_block2_out','conv2_block2_out','conv1_relu'],
                      decoder_use_batchnorm = True):

    myresnet = myResNet18(include_top=False,
                 weights=None,
                 input_tensor=None,
                 pooling=None,
                 classes=classes,
                input_shape = input_shape
                )
    
    
    myUResNet = build_unet(
            backbone=myresnet,
            decoder_block=DecoderUpsamplingX2Block,
            skip_connection_layers=encoder_features,
            decoder_filters=decoder_filters,
            classes=classes,
            activation=activation,
            n_upsample_blocks=len(decoder_filters),
            use_batchnorm=decoder_use_batchnorm,
        )
    return myUResNet

def get_resnet18_unet_deepSup(input_shape = (256,256,1),classes = 1,activation = "sigmoid",
                      decoder_filters = (256, 128, 64, 32, 16),
                      encoder_features = ['conv4_block2_out','conv3_block2_out','conv2_block2_out','conv1_relu'],
                      decoder_use_batchnorm = True):

    myresnet = myResNet18(include_top=False,
                 weights=None,
                 input_tensor=None,
                 pooling=None,
                 classes=classes,
                input_shape = input_shape
                )
    
    
    myUResNet = build_unet_deepSup(
            backbone=myresnet,
            decoder_block=DecoderUpsamplingX2Block,
            skip_connection_layers=encoder_features,
            decoder_filters=decoder_filters,
            classes=classes,
            activation=activation,
            n_upsample_blocks=len(decoder_filters),
            use_batchnorm=decoder_use_batchnorm,
        )
    return myUResNet

def get_resnet18_unet_drop_skip(input_shape = (256,256,1),classes = 1,activation = "sigmoid",
                      decoder_filters = (256, 128, 64, 32, 16),
                      encoder_features = ['conv4_block2_out','conv3_block2_out','conv2_block2_out','conv1_relu'],
                      decoder_use_batchnorm = True,drop_rate = 0.3):

    myresnet = myResNet18(include_top=False,
                 weights=None,
                 input_tensor=None,
                 pooling=None,
                 classes=classes,
                input_shape = input_shape
                )
    
    
    myUResNet = build_unet_drop_skip(
            backbone=myresnet,
            decoder_block=DecoderUpsamplingX2Block,
            skip_connection_layers=encoder_features,
            decoder_filters=decoder_filters,
            classes=classes,
            activation=activation,
            n_upsample_blocks=len(decoder_filters),
            use_batchnorm=decoder_use_batchnorm,
        drop_rate = drop_rate
        
        )
    return myUResNet

