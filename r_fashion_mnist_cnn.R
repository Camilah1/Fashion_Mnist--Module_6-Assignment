library(keras3)

fashion_mnist <- dataset_fashion_mnist()

X_train <- fashion_mnist$train$x / 255
X_test <- fashion_mnist$test$x / 255

y_train <- to_categorical(fashion_mnist$train$y, 10)
y_test <- to_categorical(fashion_mnist$test$y, 10)

X_train <- array_reshape(X_train, c(dim(X_train)[1], 28, 28, 1))
X_test <- array_reshape(X_test, c(dim(X_test)[1], 28, 28, 1))

model <- keras_model_sequential()
model %>%
  layer_conv_2d(filters = 32, kernel_size = c(3,3),
                activation = "relu", input_shape = c(28,28,1)) %>%
  layer_max_pooling_2d(pool_size = c(2,2)) %>%
  layer_conv_2d(filters = 64, kernel_size = c(3,3),
                activation = "relu") %>%
  layer_max_pooling_2d(pool_size = c(2,2)) %>%
  layer_flatten() %>%
  layer_dense(units = 10, activation = "softmax")

model %>% compile(
  optimizer = "adam",
  loss = "categorical_crossentropy",
  metrics = "accuracy"
)

model %>% fit(
  X_train, y_train,
  epochs = 5,
  batch_size = 64,
  validation_split = 0.1
)

predictions <- model %>% predict(X_test[1:2,,,drop=FALSE])
print(predictions)