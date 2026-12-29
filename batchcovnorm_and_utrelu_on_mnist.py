"""BatchCovNorm_and_UTReLU_on_MNIST.py
"""

import numpy as np
import pandas as pd

import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras.layers import Input, Dense, BatchNormalization, Concatenate, ReLU, Layer, Conv2D, MaxPool2D, ZeroPadding2D, GlobalMaxPool2D, Flatten, AveragePooling2D

from tensorflow.keras import Model, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.initializers import Initializer

from keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import gc
import time
import csv

import altair as alt
alt.data_transformers.enable('vegafusion')

tf.keras.backend.clear_session()

"""# Unique Covariance Initializer"""

class UniqueCovarianceInitializer(Initializer):
    def __init__(self, **kwargs):
        super(UniqueCovarianceInitializer, self).__init__(**kwargs)

    def __call__(self, shape, dtype=None):
        steps = tf.range(1.0, tf.cast(shape[-1], dtype=tf.float32) + 1.0)
        return tf.broadcast_to(steps, shape)

    def get_config(self):
        return super(UniqueCovarianceInitializer, self).get_config()

"""# Batch Covariance Normalization"""

class BatchCovarianceNormalization(Layer):
    def __init__(self, momentum=0.99, epsilon=1e-3, calculate_global=False, **kwargs):
        super(BatchCovarianceNormalization, self).__init__(**kwargs)
        self.momentum = momentum
        self.epsilon = epsilon
        self.calculate_global = calculate_global

        self.reduction_axes = None
        self.broadcast_shape = None
        self.delta = None

    def build(self, input_shape):
        num_features = input_shape[-1]
        ndims = len(input_shape)

        self.reduction_axes = list(range(ndims - 1))
        self.broadcast_shape = [1] * (ndims - 1) + [num_features]
        self.delta = self.epsilon / tf.cast(num_features, dtype=tf.float32)

        self.gamma = self.add_weight(
            name='gamma', shape=(num_features,), initializer='zeros',
            trainable=True
        )
        self.beta = self.add_weight(
            name='beta', shape=(num_features,), initializer='zeros',
            trainable=True
        )
        self.moving_mean = self.add_weight(
            name='moving_mean', shape=(num_features,), initializer='zeros',
            trainable=False
        )
        self.moving_theta = self.add_weight(
            name='moving_theta', shape=(num_features,), initializer=UniqueCovarianceInitializer(),
            trainable=False
        )

        super(BatchCovarianceNormalization, self).build(input_shape)

    def call(self, inputs, training=False):
        target_dtype = inputs.dtype

        if training:
            batch_mean = tf.math.reduce_mean(inputs, axis=self.reduction_axes)
            batch_covariance = tfp.stats.covariance(inputs, sample_axis=self.reduction_axes, event_axis=-1)

            batch_variance = tf.linalg.tensor_diag_part(batch_covariance)
            batch_variance = batch_variance + self.delta
            batch_variance = batch_variance[:, tf.newaxis]

            batch_theta = tf.linalg.band_part(batch_covariance, 0, -1)
            batch_theta = tf.math.square(batch_theta)
            batch_theta = batch_theta / batch_variance
            batch_theta = tf.math.reduce_sum(batch_theta, axis=0)

            self.moving_mean.assign(self.moving_mean * self.momentum + batch_mean * (1.0 - self.momentum))
            self.moving_theta.assign(self.moving_theta * self.momentum + batch_theta * (1.0 - self.momentum))

            if self.calculate_global:
                mean = tf.cast(self.moving_mean, dtype=target_dtype)
                theta = tf.cast(self.moving_theta, dtype=target_dtype)
            else:
                mean = batch_mean
                theta = batch_theta

        else:
            mean = tf.cast(self.moving_mean, dtype=target_dtype)
            theta = tf.cast(self.moving_theta, dtype=target_dtype)

        mean = tf.reshape(mean, self.broadcast_shape)
        theta = tf.reshape(theta, self.broadcast_shape)
        gamma = tf.reshape(tf.cast(self.gamma, dtype=target_dtype), self.broadcast_shape)
        beta = tf.reshape(tf.cast(self.beta, dtype=target_dtype), self.broadcast_shape)

        normalized = (inputs - mean) * tf.math.rsqrt(theta + self.epsilon)
        return (1.0 + gamma) * normalized + beta

    def get_config(self):
        config = super(BatchCovarianceNormalization, self).get_config()
        config.update({
            "momentum": self.momentum,
            "epsilon": self.epsilon,
            "calculate_global": self.calculate_global
        })
        return config

"""# Unique Threshold ReLU"""

class UniqueThresholdReLU(Layer):
    def __init__(self, **kwargs):
        super(UniqueThresholdReLU, self).__init__(**kwargs)

    def call(self, tensor_input):
        feature_len = tensor_input.shape[-1]
        ndims = len(tensor_input.shape)

        steps = tf.range(1.0, tf.cast(feature_len, dtype=tf.float32) + 1.0, dtype=tensor_input.dtype)
        delta = -tf.math.rsqrt(steps)

        broadcast_shape = [1] * (ndims - 1) + [feature_len]
        const_scale = tf.reshape(delta, broadcast_shape)

        return tf.math.maximum(tensor_input, const_scale)

    def get_config(self):
        config = super(UniqueThresholdReLU, self).get_config()
        return config

"""# Hyperparameters"""

x_height = 28
x_width = 28
x_channels = 1
y_classes = 10
features = [2**(7+i) for i in range(6)]
features_small = [2**(1+i) for i in range(6)]
learning_rate = 1e-5
learning_rate_large = 1e-4

"""# Conventional NN"""

class AI_Conventional():

  def __init__(self, x_height, x_width, x_channels, y_classes, features, learning_rate):

    self.height = x_height
    self.width = x_width
    self.channels = x_channels
    self.classes = y_classes
    self.use_bias = False
    self.kernel_size = (3,3)
    self.padding = 'same'
    self.padding_zero = (1,1)
    self.pool_size = 2
    self.filters = features[:4]
    self.units = features[4:]
    self.adam = Adam(learning_rate=learning_rate)

    self.model = self.def_model_core()

  def def_model_core(self):

    x_input = Input(shape=(x_height, x_width, x_channels))
    x_avgp_0 = AveragePooling2D(pool_size=self.pool_size)(x_input)

    x_conv_1 = Conv2D(filters=self.filters[0], kernel_size=self.kernel_size, padding=self.padding, use_bias=self.use_bias)(x_input)
    x_maxp_1 = MaxPool2D()(x_conv_1)
    x_padd_1 = ZeroPadding2D(padding=self.padding_zero)(x_maxp_1)
    x_skip_1 = MaxPool2D()(x_padd_1)
    x_norm_1 = BatchNormalization()(x_maxp_1)
    x_relu_1 = ReLU()(x_norm_1)
    x_ccat_1 = Concatenate()([x_relu_1, x_avgp_0])

    x_conv_2 = Conv2D(filters=self.filters[1], kernel_size=self.kernel_size, padding=self.padding, use_bias=self.use_bias)(x_ccat_1)
    x_padd_2 = ZeroPadding2D(padding=self.padding_zero)(x_conv_2)
    x_maxp_2 = MaxPool2D()(x_padd_2)
    x_skip_2 = MaxPool2D()(x_maxp_2)
    x_ccat_2 = Concatenate()([x_maxp_2, x_skip_1])
    x_norm_2 = BatchNormalization()(x_ccat_2)
    x_relu_2 = ReLU()(x_norm_2)

    x_conv_3 = Conv2D(filters=self.filters[2], kernel_size=self.kernel_size, padding=self.padding, use_bias=self.use_bias)(x_relu_2)
    x_maxp_3 = MaxPool2D()(x_conv_3)
    x_skip_3 = MaxPool2D()(x_maxp_3)
    x_ccat_3 = Concatenate()([x_maxp_3, x_skip_2])
    x_norm_3 = BatchNormalization()(x_ccat_3)
    x_relu_3 = ReLU()(x_norm_3)

    x_conv_4 = Conv2D(filters=self.filters[3], kernel_size=self.kernel_size, padding=self.padding, use_bias=self.use_bias)(x_relu_3)
    x_maxp_4 = MaxPool2D()(x_conv_4)
    x_skip_4 = GlobalMaxPool2D()(x_maxp_4)
    x_ccat_4 = Concatenate()([x_maxp_4, x_skip_3])
    x_norm_4 = BatchNormalization()(x_ccat_4)
    x_relu_4 = ReLU()(x_norm_4)
    x_flat_4 = Flatten()(x_relu_4)

    x_dnse_5 = Dense(units=self.units[0], use_bias=self.use_bias)(x_flat_4)
    x_ccat_5 = Concatenate()([x_dnse_5, x_skip_4])
    x_norm_5 = BatchNormalization()(x_ccat_5)
    x_relu_5 = ReLU()(x_norm_5)

    x_dnse_6 = Dense(units=self.units[1], use_bias=self.use_bias)(x_relu_5)
    x_ccat_6 = Concatenate()([x_dnse_6, x_dnse_5])
    x_norm_6 = BatchNormalization()(x_ccat_6)
    x_relu_6 = ReLU()(x_norm_6)

    x_output = Dense(units=self.classes, activation='softmax')(x_relu_6)

    x_model = Model(x_input, x_output)

    x_model.compile(loss='sparse_categorical_crossentropy', optimizer=self.adam, metrics=['sparse_categorical_accuracy'])

    return x_model

"""# Unique NN"""

class AI_Unique():

  def __init__(self, x_height, x_width, x_channels, y_classes, features, learning_rate, calculate_global=False):

    self.height = x_height
    self.width = x_width
    self.channels = x_channels
    self.classes = y_classes
    self.use_bias = False
    self.kernel_size = (3,3)
    self.padding = 'same'
    self.padding_zero = (1,1)
    self.pool_size = 2
    self.filters = features[:4]
    self.units = features[4:]
    self.adam = Adam(learning_rate=learning_rate)
    self.calculate_global = calculate_global

    self.model = self.def_model_core()

  def def_model_core(self):

    x_input = Input(shape=(x_height, x_width, x_channels))
    x_avgp_0 = AveragePooling2D(pool_size=self.pool_size)(x_input)

    x_conv_1 = Conv2D(filters=self.filters[0], kernel_size=self.kernel_size, padding=self.padding, use_bias=self.use_bias)(x_input)
    x_maxp_1 = MaxPool2D()(x_conv_1)
    x_padd_1 = ZeroPadding2D(padding=self.padding_zero)(x_maxp_1)
    x_skip_1 = MaxPool2D()(x_padd_1)
    x_norm_1 = BatchCovarianceNormalization(calculate_global=self.calculate_global)(x_maxp_1)
    x_relu_1 = UniqueThresholdReLU()(x_norm_1)
    x_ccat_1 = Concatenate()([x_relu_1, x_avgp_0])

    x_conv_2 = Conv2D(filters=self.filters[1], kernel_size=self.kernel_size, padding=self.padding, use_bias=self.use_bias)(x_ccat_1)
    x_padd_2 = ZeroPadding2D(padding=self.padding_zero)(x_conv_2)
    x_maxp_2 = MaxPool2D()(x_padd_2)
    x_skip_2 = MaxPool2D()(x_maxp_2)
    x_ccat_2 = Concatenate()([x_maxp_2, x_skip_1])
    x_norm_2 = BatchCovarianceNormalization(calculate_global=self.calculate_global)(x_ccat_2)
    x_relu_2 = UniqueThresholdReLU()(x_norm_2)

    x_conv_3 = Conv2D(filters=self.filters[2], kernel_size=self.kernel_size, padding=self.padding, use_bias=self.use_bias)(x_relu_2)
    x_maxp_3 = MaxPool2D()(x_conv_3)
    x_skip_3 = MaxPool2D()(x_maxp_3)
    x_ccat_3 = Concatenate()([x_maxp_3, x_skip_2])
    x_norm_3 = BatchCovarianceNormalization(calculate_global=self.calculate_global)(x_ccat_3)
    x_relu_3 = UniqueThresholdReLU()(x_norm_3)

    x_conv_4 = Conv2D(filters=self.filters[3], kernel_size=self.kernel_size, padding=self.padding, use_bias=self.use_bias)(x_relu_3)
    x_maxp_4 = MaxPool2D()(x_conv_4)
    x_skip_4 = GlobalMaxPool2D()(x_maxp_4)
    x_ccat_4 = Concatenate()([x_maxp_4, x_skip_3])
    x_norm_4 = BatchCovarianceNormalization(calculate_global=self.calculate_global)(x_ccat_4)
    x_relu_4 = UniqueThresholdReLU()(x_norm_4)
    x_flat_4 = Flatten()(x_relu_4)

    x_dnse_5 = Dense(units=self.units[0], use_bias=self.use_bias)(x_flat_4)
    x_ccat_5 = Concatenate()([x_dnse_5, x_skip_4])
    x_norm_5 = BatchCovarianceNormalization(calculate_global=self.calculate_global)(x_ccat_5)
    x_relu_5 = UniqueThresholdReLU()(x_norm_5)

    x_dnse_6 = Dense(units=self.units[1], use_bias=self.use_bias)(x_relu_5)
    x_ccat_6 = Concatenate()([x_dnse_6, x_dnse_5])
    x_norm_6 = BatchCovarianceNormalization(calculate_global=self.calculate_global)(x_ccat_6)
    x_relu_6 = UniqueThresholdReLU()(x_norm_6)

    x_output = Dense(units=self.classes, activation='softmax')(x_relu_6)

    x_model = Model(x_input, x_output)

    x_model.compile(loss='sparse_categorical_crossentropy', optimizer=self.adam, metrics=['sparse_categorical_accuracy'])

    return x_model

"""# MNIST Data"""

(x_train, y_train), (x_test, y_test) = mnist.load_data()

len_train = len(x_train)
len_test = len(x_test)

x_train = x_train.reshape(len_train, x_height, x_width, x_channels)/255.
x_test = x_test.reshape(len_test, x_height, x_width, x_channels)/255.

x_train = x_train.astype('float32')
x_test = x_test.astype('float32')

print("Training matrix shape", x_train.shape)
print("Testing matrix shape", x_test.shape)

gen = ImageDataGenerator()

mini_batch = 100
epochs = 2000
epochs_small = 100
rolling_window = 50
iterations = 20
train_generator = gen.flow(x_train, y_train, batch_size=mini_batch)

gc.collect()

"""# Conventional NN Training"""

nn_conventional = AI_Conventional(x_height, x_width, x_channels, y_classes, features, learning_rate)

nn_conventional.model.summary()

variable_names = ['Epoch', 'Accuracy Conventional']
output = []
time_train_conventional = 0
time_test_conventional = 0
for i in range(epochs):
  start_train_conventional = time.time()
  nn_conventional.model.fit(train_generator, steps_per_epoch=len_train//mini_batch, epochs=1, verbose=2)
  end_train_conventional = time.time()
  start_test_conventional = time.time()
  acc = nn_conventional.model.evaluate(x_test, y_test, verbose=2)[1]
  end_test_conventional = time.time()
  output.append([i+1, acc])
  time_train_conventional += end_train_conventional - start_train_conventional
  time_test_conventional += end_test_conventional - start_test_conventional

print("Conventional training time")
print(time_train_conventional)

print("Conventional test time")
print(time_test_conventional)

network_location_conventional = '/content/drive/My Drive/MNIST/nn/NN_conventional.weights.h5'

nn_conventional.model.save_weights(network_location_conventional)

output = np.array(output)
output_conventional_data = pd.DataFrame({
    variable_names[0]: output[:,0],
    variable_names[1]: output[:,1],
})

output_conventional_data.set_index(variable_names[0], inplace=True)

output_conventional_data['Mean Accuracy Conventional'] = output_conventional_data['Accuracy Conventional'].rolling(rolling_window).mean()

output_conventional_data['STD Accuracy Conventional'] = output_conventional_data['Accuracy Conventional'].rolling(rolling_window).std()

output_conventional_data['ICV Accuracy Conventional'] = output_conventional_data['Mean Accuracy Conventional'] / output_conventional_data['STD Accuracy Conventional']

output_conventional_data.tail(10)

save_dir_conventional = "/content/drive/My Drive/MNIST/conventional_data.csv"

output_conventional_data.to_csv(save_dir_conventional)

gc.collect()

"""# Unique Batch NN Training"""

nn_unique_batch = AI_Unique(x_height, x_width, x_channels, y_classes, features, learning_rate)

nn_unique_batch.model.summary()

variable_names = ['Epoch', 'Accuracy Unique Batch']
output = []
time_train_unique = 0
time_test_unique = 0
for i in range(epochs):
  start_train_unique = time.time()
  nn_unique_batch.model.fit(train_generator, steps_per_epoch=len_train//mini_batch, epochs=1, verbose=2)
  end_train_unique = time.time()
  start_test_unique = time.time()
  acc = nn_unique_batch.model.evaluate(x_test, y_test, verbose=2)[1]
  end_test_unique = time.time()
  output.append([i+1, acc])
  time_train_unique += end_train_unique - start_train_unique
  time_test_unique += end_test_unique - start_test_unique

print("Unique training time")
print(time_train_unique)

print("Unique test time")
print(time_test_unique)

network_location_unique_batch = '/content/drive/My Drive/MNIST/nn/NN_unique_batch.weights.h5'

nn_unique_batch.model.save_weights(network_location_unique_batch)

output = np.array(output)
output_unique_batch_data = pd.DataFrame({
    variable_names[0]: output[:,0],
    variable_names[1]: output[:,1],
})

output_unique_batch_data.set_index(variable_names[0], inplace=True)

output_unique_batch_data['Mean Accuracy Unique Batch'] = output_unique_batch_data['Accuracy Unique Batch'].rolling(rolling_window).mean()

output_unique_batch_data['STD Accuracy Unique Batch'] = output_unique_batch_data['Accuracy Unique Batch'].rolling(rolling_window).std()

output_unique_batch_data['ICV Accuracy Unique Batch'] = output_unique_batch_data['Accuracy Unique Batch'] / output_unique_batch_data['STD Accuracy Unique Batch']

output_unique_batch_data.tail(10)

save_dir_unique_batch = "/content/drive/My Drive/MNIST/unique_batch_data.csv"

output_unique_batch_data.to_csv(save_dir_unique_batch)

gc.collect()

"""# Unique Batch NN Training"""

nn_unique_global = AI_Unique(x_height, x_width, x_channels, y_classes, features, learning_rate, True)

nn_unique_global.model.summary()

variable_names = ['Epoch', 'Accuracy Unique Global']
output = []
time_train_unique = 0
time_test_unique = 0
for i in range(epochs):
  start_train_unique = time.time()
  nn_unique_global.model.fit(train_generator, steps_per_epoch=len_train//mini_batch, epochs=1, verbose=2)
  end_train_unique = time.time()
  start_test_unique = time.time()
  acc = nn_unique_global.model.evaluate(x_test, y_test, verbose=2)[1]
  end_test_unique = time.time()
  output.append([i+1, acc])
  time_train_unique += end_train_unique - start_train_unique
  time_test_unique += end_test_unique - start_test_unique

print("Unique training time")
print(time_train_unique)

print("Unique test time")
print(time_test_unique)

network_location_unique_global = '/content/drive/My Drive/MNIST/nn/NN_unique_global.weights.h5'

nn_unique_global.model.save_weights(network_location_unique_global)

output = np.array(output)
output_unique_global_data = pd.DataFrame({
    variable_names[0]: output[:,0],
    variable_names[1]: output[:,1],
})

output_unique_global_data.set_index(variable_names[0], inplace=True)

output_unique_global_data['Mean Accuracy Unique Global'] = output_unique_global_data['Accuracy Unique Global'].rolling(rolling_window).mean()

output_unique_global_data['STD Accuracy Unique Global'] = output_unique_global_data['Accuracy Unique Global'].rolling(rolling_window).std()

output_unique_global_data['ICV Accuracy Unique Global'] = output_unique_global_data['Accuracy Unique Global'] / output_unique_global_data['STD Accuracy Unique Global']

output_unique_global_data.tail(10)

save_dir_unique_global = "/content/drive/My Drive/MNIST/unique_global_data.csv"

output_unique_global_data.to_csv(save_dir_unique_global)

gc.collect()

"""# Unique NN Accuracy Statistics"""

plot_width = 250
plot_height = 250
line_opacity = 0.5
line_size = 5

circle_opacity = 0.5
circle_size = 150
color = 'turbo'

plot_width_large = 4 * plot_width

accuracy_stats = pd.concat([output_conventional_data['Accuracy Conventional'], output_unique_batch_data['Accuracy Unique Batch'], output_unique_global_data['Accuracy Unique Global']], axis=1, sort=True).dropna()

accuracy_stats[variable_names[0]] = accuracy_stats.index

mean_accuracy_stats = pd.concat([output_conventional_data['Mean Accuracy Conventional'], output_unique_batch_data['Mean Accuracy Unique Batch'], output_unique_global_data['Mean Accuracy Unique Global']], axis=1, sort=True).dropna()

mean_accuracy_stats[variable_names[0]] = mean_accuracy_stats.index

std_accuracy_stats = pd.concat([output_conventional_data['STD Accuracy Conventional'], output_unique_batch_data['STD Accuracy Unique Batch'], output_unique_global_data['STD Accuracy Unique Global']], axis=1, sort=True).dropna()

std_accuracy_stats[variable_names[0]] = std_accuracy_stats.index

icv_accuracy_stats = pd.concat([output_conventional_data['ICV Accuracy Conventional'], output_unique_batch_data['ICV Accuracy Unique Batch'], output_unique_global_data['ICV Accuracy Unique Global']], axis=1, sort=True).dropna()

icv_accuracy_stats[variable_names[0]] = icv_accuracy_stats.index

accuracy_melted = accuracy_stats.melt(
    id_vars=['Epoch'],
    value_vars=['Accuracy Conventional', 'Accuracy Unique Batch', 'Accuracy Unique Global'],
    var_name='Model Type',
    value_name='Accuracy'
)

accuracy_melted['Model Type'] = accuracy_melted['Model Type'].map({
    'Accuracy Conventional': 'Conventional',
    'Accuracy Unique Batch': 'Unique Batch',
    'Accuracy Unique Global': 'Unique Global',
})

alt.Chart(accuracy_melted).mark_line(opacity=line_opacity, size=line_size).encode(
    x=alt.X('Epoch:Q').scale(zero=False),
    y=alt.Y('Accuracy:Q').title('Accuracy').scale(zero=False),
    color=alt.Color('Model Type:N').scale(range=['blue', 'green', 'black']).legend(title="Model Type")
).properties(width=plot_width, height=plot_height).interactive()

mean_accuracy_melted = mean_accuracy_stats.melt(
    id_vars=['Epoch'],
    value_vars=['Mean Accuracy Conventional', 'Mean Accuracy Unique Batch', 'Mean Accuracy Unique Global'],
    var_name='Model Type',
    value_name='Mean Accuracy'
)

mean_accuracy_melted['Model Type'] = mean_accuracy_melted['Model Type'].map({
    'Mean Accuracy Conventional': 'Conventional',
    'Mean Accuracy Unique Batch': 'Unique Batch',
    'Mean Accuracy Unique Global': 'Unique Global',
})

alt.Chart(mean_accuracy_melted).mark_line(opacity=line_opacity, size=line_size).encode(
    x=alt.X('Epoch:Q').bin().scale(zero=False),
    y=alt.Y('Mean Accuracy:Q').title('Mean Accuracy').scale(zero=False),
    color=alt.Color('Model Type:N').scale(range=['blue', 'green', 'black']).legend(title="Model Type")
).properties(width=plot_width, height=plot_height).interactive()

std_accuracy_melted = std_accuracy_stats.melt(
    id_vars=['Epoch'],
    value_vars=['STD Accuracy Conventional', 'STD Accuracy Unique Batch', 'STD Accuracy Unique Global'],
    var_name='Model Type',
    value_name='STD Accuracy'
)

std_accuracy_melted['Model Type'] = std_accuracy_melted['Model Type'].map({
    'STD Accuracy Conventional': 'Conventional',
    'STD Accuracy Unique Batch': 'Unique Batch',
    'STD Accuracy Unique Global': 'Unique Global',
})

alt.Chart(std_accuracy_melted).mark_line(opacity=line_opacity, size=line_size).encode(
    x=alt.X('Epoch:Q').scale(zero=False),
    y=alt.Y('STD Accuracy:Q').title('STD Accuracy').scale(zero=False),
    color=alt.Color('Model Type:N').scale(range=['blue', 'green', 'black']).legend(title="Model Type")
).properties(width=plot_width, height=plot_height).interactive()

icv_accuracy_melted = icv_accuracy_stats.melt(
    id_vars=['Epoch'],
    value_vars=['ICV Accuracy Conventional', 'ICV Accuracy Unique Batch', 'ICV Accuracy Unique Global'],
    var_name='Model Type',
    value_name='ICV Accuracy'
)

icv_accuracy_melted['Model Type'] = icv_accuracy_melted['Model Type'].map({
    'ICV Accuracy Conventional': 'Conventional',
    'ICV Accuracy Unique Batch': 'Unique Batch',
    'ICV Accuracy Unique Global': 'Unique Global',
})

alt.Chart(icv_accuracy_melted).mark_line(opacity=line_opacity, size=line_size).encode(
    x=alt.X('Epoch:Q').scale(zero=False),
    y=alt.Y('ICV Accuracy:Q').title('ICV Accuracy').scale(zero=False),
    color=alt.Color('Model Type:N').scale(range=['blue', 'green', 'black']).legend(title="Model Type")
).properties(width=plot_width, height=plot_height).interactive()

"""# Unique NN Covariance Statistics"""

variable_names = ['Layer', 'Feature', 'Covariance', 'Correlation', 'Variance']

output = nn_unique_batch.model.get_layer('batch_covariance_normalization').get_weights()[-1]

output_variance_data = pd.DataFrame({
    variable_names[0]: [1],
    variable_names[-1]: [output[0]],
    variable_names[1]: [1]
})

output_covariance_data = pd.DataFrame({
    variable_names[0]: features[0]*[1],
    variable_names[1]: np.arange(features[0]),
    variable_names[2]: output,
    variable_names[3]: output/output[0],
})

print("Layer")
print(1)
print("Feature")
print(np.argmax(output/output[0]) + 1)
print("Correlation")
print(np.max(output/output[0]))
print('-------------------------------------')

for i in range(1, len(features)):
  output = nn_unique_batch.model.get_layer('batch_covariance_normalization_'+str(i)).get_weights()[-1]

  output_variance_data = pd.concat([output_variance_data, pd.DataFrame({
    variable_names[0]: [i+1] + [i+1],
    variable_names[-1]: [output[0]] + [output[features[i-1]]],
    variable_names[1]: [1] + [features[i-1]+1]
    })], ignore_index=True)

for i in range(1, len(features)):
  output = nn_unique_batch.model.get_layer('batch_covariance_normalization_'+str(i)).get_weights()[-1]

  output_covariance_data = pd.concat([output_covariance_data, pd.DataFrame({
    variable_names[0]: (i+1) * np.ones(len(output)),
    variable_names[1]: np.arange(1, len(output)+1),
    variable_names[2]: output,
    variable_names[3]: output/output[0]
    })], ignore_index=True)

  print("Layer")
  print(i+1)
  print("Feature")
  print(np.argmax(output[:features[i]]/output[0]) + 1)
  print("Correlation")
  print(np.max(output[:features[i]]/output[0]))
  print("Skip connection feature")
  print(np.argmax(output[features[i]:]/output[0]) + 1)
  print("Skip connection correlation")
  print(np.max(output[features[i]:])/output[0])
  print('-------------------------------------')

alt.Chart(output_variance_data).mark_circle(size=circle_size, opacity=circle_opacity).encode(
    x = alt.X(variable_names[0]).scale(zero=False),
    y = alt.Y('Variance').scale(zero=False),
    color = alt.Color(variable_names[1], legend=alt.Legend(titleOrient="left"), sort='ascending').scale(alt.Scale(scheme=alt.SchemeParams(name=color)))
).properties(width=plot_width, height=plot_height).interactive()

alt.Chart(output_covariance_data).mark_circle(size=circle_size, opacity=circle_opacity).encode(
    x = alt.X(variable_names[0]).scale(zero=False),
    y = alt.Y(variable_names[2]).scale(zero=False),
    color = alt.Color(variable_names[1], legend=alt.Legend(titleOrient="left"), sort='ascending').scale(alt.Scale(scheme=alt.SchemeParams(name=color)))
).properties(width=plot_width, height=plot_height).interactive()

alt.Chart(output_covariance_data).mark_circle(size=circle_size, opacity=circle_opacity).encode(
    x = alt.X(variable_names[0]).scale(zero=False),
    y = alt.Y(variable_names[3]).scale(zero=False),
    color = alt.Color(variable_names[1], legend=alt.Legend(titleOrient="left"), sort='ascending').scale(alt.Scale(scheme=alt.SchemeParams(name=color)))
).properties(width=plot_width, height=plot_height).interactive()

"""# NN Weights Statistics"""

conventional_weigts = []
for i in range(iterations):
  tf.keras.backend.clear_session()
  gc.collect()
  nn_conventional = AI_Unique(x_height, x_width, x_channels, y_classes, features_small, learning_rate_large)
  nn_conventional.model.fit(train_generator, steps_per_epoch=len_train//mini_batch, epochs=epochs_small, verbose=2)
  conventional_weigts_tmp = tf.concat([tf.reshape(w, [-1]) for w in nn_conventional.model.trainable_variables], axis=0)
  conventional_weigts.append(conventional_weigts_tmp)

variable_names = ['Parameter', 'Mean Conventional', 'STD Conventional', 'CV Conventional']

weigts_data_conventional = pd.DataFrame({
    variable_names[0]: np.arange(len(conventional_weigts[0]))+1,
    variable_names[1]: np.mean(conventional_weigts, axis=0),
    variable_names[2]: np.std(conventional_weigts, axis=0),
    variable_names[3]: np.std(conventional_weigts, axis=0)/np.mean(conventional_weigts, axis=0)
})

weigts_data_conventional.set_index(variable_names[0], inplace=True)

save_dir_weights_conventional = "/content/drive/My Drive/MNIST/weigths_data_conventional.csv"

weigts_data_conventional.to_csv(save_dir_weights_conventional)

unique_batch_weigts = []
for i in range(iterations):
  tf.keras.backend.clear_session()
  gc.collect()
  nn_unique = AI_Unique(x_height, x_width, x_channels, y_classes, features_small, learning_rate_large)
  nn_unique.model.fit(train_generator, steps_per_epoch=len_train//mini_batch, epochs=epochs_small, verbose=2)
  unique_weigts_tmp = tf.concat([tf.reshape(w, [-1]) for w in nn_unique.model.trainable_variables], axis=0)
  unique_batch_weigts.append(unique_weigts_tmp)

variable_names = ['Parameter', 'Mean Unique Batch', 'STD Unique Batch', 'CV Unique Batch']

weigts_data_unique_batch = pd.DataFrame({
    variable_names[0]: np.arange(len(unique_batch_weigts[0]))+1,
    variable_names[1]: np.mean(unique_batch_weigts, axis=0),
    variable_names[2]: np.std(unique_batch_weigts, axis=0),
    variable_names[3]: np.std(unique_batch_weigts, axis=0)/np.mean(unique_batch_weigts, axis=0)
})

weigts_data_unique_batch.set_index(variable_names[0], inplace=True)

save_dir_weights_unique_batch = "/content/drive/My Drive/MNIST/weigths_data_unique_batch.csv"

weigts_data_unique_batch.to_csv(save_dir_weights_unique_batch)

unique_global_weigts = []
for i in range(iterations):
  tf.keras.backend.clear_session()
  gc.collect()
  nn_unique = AI_Unique(x_height, x_width, x_channels, y_classes, features_small, learning_rate_large, True)
  nn_unique.model.fit(train_generator, steps_per_epoch=len_train//mini_batch, epochs=epochs_small, verbose=2)
  unique_weigts_tmp = tf.concat([tf.reshape(w, [-1]) for w in nn_unique.model.trainable_variables], axis=0)
  unique_global_weigts.append(unique_weigts_tmp)

variable_names = ['Parameter', 'Mean Unique Global', 'STD Unique Global', 'CV Unique Global']

weigts_data_unique_global = pd.DataFrame({
    variable_names[0]: np.arange(len(unique_global_weigts[0]))+1,
    variable_names[1]: np.mean(unique_global_weigts, axis=0),
    variable_names[2]: np.std(unique_global_weigts, axis=0),
    variable_names[3]: np.std(unique_global_weigts, axis=0)/np.mean(unique_global_weigts, axis=0)
})

weigts_data_unique_global.set_index(variable_names[0], inplace=True)

save_dir_weights_unique_global = "/content/drive/My Drive/MNIST/weigths_data_global_batch.csv"

weigts_data_unique_batch.to_csv(save_dir_weights_unique_batch)

cv_weigts_stats = pd.concat([weigts_data_conventional['CV Conventional'], weigts_data_unique_batch['CV Unique Batch'], weigts_data_unique_global['CV Unique Global']], axis=1, sort=True).dropna().apply(np.abs)

cv_weigts_stats[variable_names[0]] = cv_weigts_stats.index

cv_weigts_stats.head(10)

weigts_melted = cv_weigts_stats.melt(
    id_vars=['Parameter'],
    value_vars=['CV Conventional', 'CV Unique Batch', 'CV Unique Global'],
    var_name='Model Type',
    value_name='CV'
)

weigts_melted['Model Type'] = weigts_melted['Model Type'].map({
    'CV Conventional': 'Conventional',
    'CV Unique Batch': 'Unique Batch',
    'CV Unique Global': 'Unique Global'
})

alt.Chart(weigts_melted).mark_circle(opacity=circle_opacity, size=circle_size).encode(
    x=alt.X('Parameter:Q').scale(zero=False),
    y=alt.Y('CV:Q').title('Parameter CV').scale(zero=False),
    color=alt.Color('Model Type:N').scale(range=['blue', 'green', 'black']).legend(title="Model Type")
).properties(width=plot_width_large, height=plot_height).interactive()

print('Model Consistency')
cv_weigts_stats.apply(np.square).mean().apply(np.sqrt)

