#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

template <typename T>
__device__ T monomial(const T p[3][5], int a, int b, int c, T coefficient) {
  return coefficient * p[0][a] * p[1][b] * p[2][c];
}

template <typename T, int Mode, bool Project>
__global__ void harmonics_kernel(
    const T* xyz, const T* coefficients, const int64_t* powers,
    const int64_t* offsets, const T* pull, const T* tangent,
    int64_t n, int channels, T* output, T* grad_xyz,
    const T* projection_scale, const T* live_norm) {
  const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  // A Cartesian Jacobian has no cross-channel reduction. Adjacent threads
  // write adjacent harmonic components of the same input vector.
  const int64_t row = Mode == 3 ? index / channels : index;
  if (row >= n) return;
  T p[3][5];
  for (int k = 0; k < 3; ++k) {
    p[k][0] = T(1);
    p[k][1] = xyz[3 * row + k];
    p[k][2] = p[k][1] * p[k][1];
    p[k][3] = p[k][2] * p[k][1];
    p[k][4] = p[k][2] * p[k][2];
  }
  T gx[3] = {T(0), T(0), T(0)};
  const int begin = Mode == 3 ? int(index % channels) : 0;
  const int end = Mode == 3 ? begin + 1 : channels;
  for (int d = begin; d < end; ++d) {
    T value = T(0), jacobian[3] = {T(0), T(0), T(0)};
    T hessian_tangent[3] = {T(0), T(0), T(0)};
    for (int64_t t = offsets[d]; t < offsets[d + 1]; ++t) {
      int e[3] = {int(powers[3*t]), int(powers[3*t+1]), int(powers[3*t+2])};
      const T c = coefficients[t];
      if (Mode == 0 || Mode == 3) {
        value += monomial(p, e[0], e[1], e[2], c);
      }
      if (Mode != 0) {
        for (int k = 0; k < 3; ++k) {
          const int ek = e[k];
          if (!ek) continue;
          --e[k];
          jacobian[k] += monomial(p, e[0], e[1], e[2], c * T(ek));
          if (Mode == 2) {
            for (int l = 0; l < 3; ++l) {
              const int el = e[l];
              if (!el) continue;
              --e[l];
              hessian_tangent[k] += monomial(
                  p, e[0], e[1], e[2], c * T(ek * el)) * tangent[3 * row + l];
              ++e[l];
            }
          }
          ++e[k];
        }
      }
    }
    if (Mode == 0 || Mode == 3) {
      output[row * channels + d] = value;
      if (Mode == 3) {
        if constexpr (Project) {
          // d(hat)/d(rij) acts on the local Cartesian derivative before it leaves registers.
          const T radial = jacobian[0]*p[0][1] + jacobian[1]*p[1][1] + jacobian[2]*p[2][1];
          const T factor = projection_scale[row], live = live_norm[row];
          for (int k = 0; k < 3; ++k)
            jacobian[k] = (jacobian[k] - radial*p[k][1]*live)*factor;
        }
        for (int k = 0; k < 3; ++k)
          grad_xyz[(row * channels + d) * 3 + k] = jacobian[k];
      }
    } else {
      for (int k = 0; k < 3; ++k) {
        gx[k] += pull[row * channels + d] *
            (Mode == 1 ? jacobian[k] : hessian_tangent[k]);
        if (Mode == 2) value += jacobian[k] * tangent[3 * row + k];
      }
      if (Mode == 2) output[row * channels + d] = value;
    }
  }
  if (Mode == 1 || Mode == 2) {
    for (int k = 0; k < 3; ++k) grad_xyz[3 * row + k] = gx[k];
  }
}

// For the nine c516 L<=2 coordinates the homogeneous degree is known. Euler's
// identity gives grad(Y) dot hat = l*Y even when the clamped hat is non-unit.
__device__ void harmonic_l2(int channel, float x, float y, float z,
                            float& value, float& dx, float& dy, float& dz) {
  constexpr float a = 1.7320508075688772f, b = 3.872983346207417f;
  constexpr float c = 1.118033988749895f, d = 1.9364916731037085f;
  dx = dy = dz = 0.f;
  switch (channel) {
    case 0: value = 1.f; break;
    case 1: value = a*x; dx = a; break;
    case 2: value = a*y; dy = a; break;
    case 3: value = a*z; dz = a; break;
    case 4: value = b*x*z; dx = b*z; dz = b*x; break;
    case 5: value = b*x*y; dx = b*y; dy = b*x; break;
    case 6:
      value = (2*c)*(y*y) - c*(x*x + z*z);
      dx = -2*c*x; dy = 4*c*y; dz = -2*c*z;
      break;
    case 7: value = b*y*z; dy = b*z; dz = b*y; break;
    default: value = d*(z*z - x*x); dx = -2*d*x; dz = 2*d*z; break;
  }
}

__global__ void projected_l2_kernel(const float* hat, const float* scale, const float* live,
                                    int64_t count, float* values, float* projected) {
  const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const int64_t edge = index / 9;
  const int channel = index % 9;
  const float x = hat[3*edge], y = hat[3*edge+1], z = hat[3*edge+2];
  float value, dx, dy, dz;
  harmonic_l2(channel, x, y, z, value, dx, dy, dz);
  const int degree = (channel > 0) + (channel >= 4);
  const float radial = live[edge] * degree * value;
  values[index] = value;
  const float factor = scale[edge];
  projected[3*index] = (dx - x*radial)*factor;
  projected[3*index+1] = (dy - y*radial)*factor;
  projected[3*index+2] = (dz - z*radial)*factor;
}

// The edge geometry and site primitives depend only on this batch's inputs.
__global__ void spin_inputs_l2_kernel(
    const float* rij, const float* spins, const int64_t* types, const bool* active,
    float* inverse, float* hat, float* geometry, float* jac, float* phi, float* dphi,
    int64_t edges, int64_t atoms, int64_t num_types) {
  int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < 9 * edges) {
    const int64_t edge = index / 9;
    const int channel = index % 9;
    float x = rij[3*edge], y = rij[3*edge+1], z = rij[3*edge+2];
    const float norm = sqrtf(x*x + y*y + z*z);
    const float scale = 1.f / fmaxf(norm, 1.e-12f);
    x *= scale;
    y *= scale;
    z *= scale;
    if (channel == 0) {
      inverse[edge] = scale;
      hat[3*edge] = x;
      hat[3*edge+1] = y;
      hat[3*edge+2] = z;
    }
    float value, dx, dy, dz;
    harmonic_l2(channel, x, y, z, value, dx, dy, dz);
    const float radial = norm >= 1.e-12f ? ((channel > 0) + (channel >= 4))*value : 0.f;
    geometry[index] = value;
    jac[3*index] = (dx - x*radial)*scale;
    jac[3*index+1] = (dy - y*radial)*scale;
    jac[3*index+2] = (dz - z*radial)*scale;
    return;
  }

  index -= 9 * edges;
  if (index >= 10 * atoms) return;
  const int64_t row = index / 10;
  const int channel = index % 10;
  const int64_t type = types[row];
  CUDA_KERNEL_ASSERT(type >= 0 && type < num_types);
  const float mask = active[type] ? 1.f : 0.f;
  const float x = spins[3*row]*mask, y = spins[3*row+1]*mask, z = spins[3*row+2]*mask;
  float value, dx, dy, dz;
  if (channel == 4) {
    // Degree-two scalar precedes the five rank-two components in model order.
    value = x*x + y*y + z*z;
    dx = 2*x;
    dy = 2*y;
    dz = 2*z;
  } else {
    harmonic_l2(channel - (channel > 4), x, y, z, value, dx, dy, dz);
  }
  phi[index] = value;
  dphi[3*index] = dx*mask;
  dphi[3*index+1] = dy*mask;
  dphi[3*index+2] = dz*mask;
}

void check(at::Tensor xyz, at::Tensor c, at::Tensor p, at::Tensor o) {
  TORCH_CHECK(xyz.is_cuda() && xyz.is_contiguous() && xyz.dim() == 2 && xyz.size(1) == 3,
              "xyz must be contiguous CUDA [N,3]");
  TORCH_CHECK(xyz.scalar_type() == at::kFloat || xyz.scalar_type() == at::kDouble,
              "harmonics requires float32 or float64");
  for (const auto& t : {c, p, o}) {
    TORCH_CHECK(t.device() == xyz.device() && t.is_contiguous(), "harmonic table device/layout mismatch");
  }
  TORCH_CHECK(c.scalar_type() == xyz.scalar_type() && c.dim() == 1 &&
              p.scalar_type() == at::kLong && p.dim() == 2 &&
              p.size(0) == c.numel() && p.size(1) == 3 &&
              o.scalar_type() == at::kLong && o.dim() == 1 &&
              o.numel() >= 2 && o.numel() <= 26, "invalid c516 harmonic tables");
}

void check_derivative(at::Tensor t, at::Tensor xyz, int64_t width) {
  TORCH_CHECK(t.device() == xyz.device() && t.scalar_type() == xyz.scalar_type() &&
              t.is_contiguous() && t.dim() == 2 && t.size(0) == xyz.size(0) &&
              t.size(1) == width, "harmonic derivative shape/device/dtype mismatch");
}

template <int Mode, bool Project = false>
std::vector<at::Tensor> evaluate(
    at::Tensor xyz, at::Tensor c, at::Tensor p, at::Tensor o,
    at::Tensor pull = {}, at::Tensor tangent = {},
    at::Tensor projection_scale = {}, at::Tensor live_norm = {}) {
  check(xyz, c, p, o);
  const int channels = o.numel() - 1;
  if (Mode == 1 || Mode == 2) check_derivative(pull, xyz, channels);
  if (Mode == 2) check_derivative(tangent, xyz, 3);
  if constexpr (Project) {
    static_assert(Mode == 3);
    for (const auto& t : {projection_scale, live_norm})
      TORCH_CHECK(t.device() == xyz.device() && t.scalar_type() == xyz.scalar_type() &&
                  t.is_contiguous() && t.dim() == 1 && t.size(0) == xyz.size(0),
                  "projection requires one scale and mask per direction");
  }
  c10::cuda::CUDAGuard guard(xyz.device());
  auto output = Mode == 1 ? at::Tensor() : at::empty({xyz.size(0), channels}, xyz.options());
  auto grad = Mode == 0 ? at::Tensor() : Mode == 3
      ? at::empty({xyz.size(0), channels, 3}, xyz.options()) : at::empty_like(xyz);
  const int threads = 128;
  const int64_t work = Mode == 3 ? output.numel() : xyz.size(0);
  const int64_t blocks = (work + threads - 1) / threads;
  if (blocks) {
    AT_DISPATCH_FLOATING_TYPES(xyz.scalar_type(), "c516_harmonics", [&] {
      harmonics_kernel<scalar_t, Mode, Project><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
          xyz.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(), p.data_ptr<int64_t>(),
          o.data_ptr<int64_t>(), (Mode == 1 || Mode == 2) ? pull.data_ptr<scalar_t>() : nullptr,
          Mode == 2 ? tangent.data_ptr<scalar_t>() : nullptr,
          xyz.size(0), channels, Mode == 1 ? nullptr : output.data_ptr<scalar_t>(),
          Mode ? grad.data_ptr<scalar_t>() : nullptr,
          Project ? projection_scale.data_ptr<scalar_t>() : nullptr,
          Project ? live_norm.data_ptr<scalar_t>() : nullptr);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {output, grad};
}
}  // namespace

at::Tensor harmonics_forward(at::Tensor x, at::Tensor c, at::Tensor p, at::Tensor o) {
  return evaluate<0>(x,c,p,o)[0];
}

at::Tensor harmonics_backward(at::Tensor g, at::Tensor x, at::Tensor c, at::Tensor p, at::Tensor o) {
  return evaluate<1>(x,c,p,o,g)[1];
}

std::vector<at::Tensor> harmonics_double_backward(
    at::Tensor g, at::Tensor x, at::Tensor c,
    at::Tensor p, at::Tensor o, at::Tensor h) {
  return evaluate<2>(x,c,p,o,g,h);
}

std::vector<at::Tensor> harmonics_jacobian(at::Tensor x, at::Tensor c, at::Tensor p, at::Tensor o) {
  return evaluate<3>(x,c,p,o);
}

std::vector<at::Tensor> harmonics_projected_jacobian(
    at::Tensor hat, at::Tensor c, at::Tensor p, at::Tensor o, at::Tensor scale, at::Tensor live) {
  return evaluate<3,true>(hat,c,p,o,{},{},scale,live);
}

std::vector<at::Tensor> harmonics_projected_l2(at::Tensor hat, at::Tensor scale, at::Tensor live) {
  TORCH_CHECK(hat.is_cuda() && hat.is_contiguous() && hat.dim() == 2 && hat.size(1) == 3 &&
              hat.scalar_type() == at::kFloat, "L2 direction requires contiguous CUDA float32 [E,3]");
  const auto edges = hat.size(0);
  for (const auto& t : {scale, live})
    TORCH_CHECK(t.device() == hat.device() && t.scalar_type() == at::kFloat && t.is_contiguous() &&
                t.dim() == 1 && t.size(0) == edges, "expected a scale and mask per L2 edge");
  c10::cuda::CUDAGuard guard(hat.device());
  auto values = at::empty({edges, 9}, hat.options());
  auto jac = at::empty({edges, 9, 3}, hat.options());
  if (edges) {
    constexpr int threads = 128;
    const auto count = values.numel();
    projected_l2_kernel<<<(count + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        hat.data_ptr<float>(), scale.data_ptr<float>(), live.data_ptr<float>(), count,
        values.data_ptr<float>(), jac.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {values, jac};
}

std::vector<at::Tensor> spin_inputs_l2(at::Tensor rij, at::Tensor spins,
                                       at::Tensor types, at::Tensor active) {
  for (const auto& t : {rij, spins})
    TORCH_CHECK(t.is_cuda() && t.device() == rij.device() && t.scalar_type() == at::kFloat &&
                t.is_contiguous() && t.dim() == 2 && t.size(1) == 3, "expected CUDA float32 vectors");
  for (const auto& t : {types, active})
    TORCH_CHECK(t.device() == rij.device() && t.is_contiguous() && t.dim() == 1,
                "expected contiguous type indices and spin mask on the input device");
  const auto edges = rij.size(0), atoms = spins.size(0);
  TORCH_CHECK(types.scalar_type() == at::kLong && types.size(0) == atoms &&
              active.scalar_type() == at::kBool && (atoms == 0 || active.numel() > 0),
              "invalid spin type indices or mask");
  c10::cuda::CUDAGuard guard(rij.device());
  const auto opt = rij.options();
  auto inv = at::empty({edges}, opt), hat = at::empty({edges,3}, opt);
  auto y = at::empty({edges,9}, opt), dy = at::empty({edges,9,3}, opt);
  auto phi = at::empty({atoms,10}, opt), dphi = at::empty({atoms,10,3}, opt);
  const auto count = edges*9 + atoms*10;
  if (count) {
    constexpr int threads = 128;
    spin_inputs_l2_kernel<<<(count+threads-1)/threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        rij.data_ptr<float>(), spins.data_ptr<float>(), types.data_ptr<int64_t>(), active.data_ptr<bool>(),
        inv.data_ptr<float>(), hat.data_ptr<float>(), y.data_ptr<float>(), dy.data_ptr<float>(),
        phi.data_ptr<float>(), dphi.data_ptr<float>(), edges, atoms, active.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {inv, hat, y, dy, phi, dphi};
}
