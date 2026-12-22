export module TensorView;

import std;
import TensorLayout;

export template <class T>
struct TensorView {
    TensorLayout layout;
    T *data;
};