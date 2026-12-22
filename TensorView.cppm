export module TensorView;

import Shape;
import std;
import TensorLayout;

export template <class T>
struct TensorView {
    TensorLayout layout;
    T *data;

    [[nodiscard]] TensorView broadcastTo(const Shape &shape) const {
        std::vector<std::size_t> stride(shape.size());
        std::size_t currentStride = 1;
        for (std::size_t i = shape.size(); i-- > 0;) {
            std::size_t d = i >= shape.size() - layout.shape.size() ? layout.shape[i - (shape.size() - layout.shape.size())] : 1;
            if (shape[i] > d) {
                stride[i] = 0;
            } else {
                stride[i] = currentStride;
                currentStride *= shape[i];
            }
        }

        return {{shape, stride}, data};
    }
};