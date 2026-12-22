#ifndef MACHINE_LEARNING_TENSOR_H
#define MACHINE_LEARNING_TENSOR_H
#include <bits/stdc++.h>

template <class T>
struct Tensor {
    std::vector<size_t> shape;
    std::vector<size_t> stride;
    std::vector<T> data;

    template <std::integral... U>
    explicit Tensor(U... args) : shape{static_cast<size_t>(args)...}, stride(sizeof...(args)) {
        static_assert(sizeof...(args) >= 1);

        size_t current_stride = 1;
        for (size_t i = sizeof...(args); i-- > 0;) {
            stride[i] = current_stride;
            current_stride *= shape[i];
        }

        data.resize(current_stride);
    }

    template <std::integral... U>
    size_t getOffset(U... args) const {
        assert(sizeof...(args) == shape.size());

        std::array<size_t, sizeof...(args)> indices{
            static_cast<size_t>(args)...
        };
        size_t offset = 0;
        for (size_t i = 0; i < sizeof...(args); ++i) {
            assert(indices[i] < shape[i]);
            offset += stride[i] * indices[i];
        }

        return offset;
    }

    template <std::integral... U>
    T &at(U... args) {
        return data[getOffset(args...)];
    }

    template <std::integral... U>
    const T &at(U... args) const {
        return data[getOffset(args...)];
    }
};


#endif //MACHINE_LEARNING_TENSOR_H
