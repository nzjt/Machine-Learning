module;

#include <cassert>

export module Tensor;

import std;
import TensorLayout;
import TensorView;

export template <class T>
struct Tensor {
    TensorLayout layout;
    std::vector<T> data;

    template <std::integral... U>
    explicit Tensor(U... args) : layout(args...), data(layout.size()) {}

    template <std::integral... U>
    [[nodiscard]] T &at(U... args) {
        return data[layout.getOffset(args...)];
    }

    template <std::integral... U>
    [[nodiscard]] const T &at(U... args) const {
        return data[layout.getOffset(args...)];
    }

    [[nodiscard]] TensorView<T> view() {
        return {layout, data.data()};
    }

    [[nodiscard]] TensorView<const T> view() const {
        return {layout, data.data()};
    }

    Tensor operator+(const Tensor &other) const {
         
    }
};
