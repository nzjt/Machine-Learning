cmake_minimum_required(VERSION 4.5.2)

project(Machine_Learning LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CXX_SCAN_FOR_MODULES ON)
set(CMAKE_CXX_MODULE_STD ON)

add_executable(Machine_Learning
        main.cpp
        Dense.cpp
        Model.cpp
        Shape.cppm
)

target_sources(Machine_Learning
        PRIVATE
        FILE_SET CXX_MODULES FILES
        ActivationFunction.cppm
        BinaryCrossentropy.cppm
        Dense.cppm
        GradientDescent.cppm
        Layer.cppm
        LeakyReLU.cppm
        linalg.cppm
        Linear.cppm
        LossFunction.cppm
        MeanSquaredError.cppm
        Model.cppm
        Momentum.cppm
        MyRandom.cppm
        Nesterov.cppm
        Optimiser.cppm
        ReLU.cppm
        RMSProp.cppm
        Sigmoid.cppm
        Softmax.cppm
        SparseCategoricalCrossentropy.cppm
        Tensor.cppm
        TensorLayout.cppm
        TensorView.cppm
        Transform.cppm
)

find_package(OpenMP REQUIRED)

target_link_libraries(
        Machine_Learning
        PRIVATE OpenMP::OpenMP_CXX
)