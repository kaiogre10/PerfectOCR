#pragma once
#include <opencv2/core.hpp>

namespace image_utils {
    void decolorate(cv::Mat& image);
    void make_contiguous(cv::Mat& image);
    bool validate_image(cv::Mat& image);
    void normalize_image(cv::Mat& image);
    void norm_dims(cv::Mat& image);
    void load_img(const char* filepath, cv::Mat& image);
    bool save_image_debug(const char* output_path, const uint8_t* data, int rows, int cols);
}