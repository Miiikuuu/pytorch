#pragma once
#include <ATen/OpMathType.h>
#include <ATen/core/Tensor.h>
#include <ATen/TensorUtils.h>
#include <ATen/native/PoolingChecks.h>
#include <c10/util/irange.h>

namespace at::native {

template<typename scalar_t>
inline std::vector<int64_t> generate_intervals(
    scalar_t sample,
    int64_t inputSize,
    int64_t outputSize,
    int64_t poolSize) {
  std::vector<int64_t> sequence(outputSize);
  if (outputSize > 1) {
    using opmath_t = at::opmath_type<scalar_t>;
    const opmath_t alpha = static_cast<opmath_t>(inputSize - poolSize) /
        static_cast<opmath_t>(outputSize - 1);
    const opmath_t offset = sample;

    for (const auto i : c10::irange(outputSize - 1)) {
      sequence[i] =
          static_cast<int>((i + offset) * alpha) - static_cast<int>(offset * alpha);
    }
  }
  if (outputSize > 0) {
    sequence[outputSize - 1] = inputSize - poolSize;
  }
  return sequence;
}

} // namespace at::native
