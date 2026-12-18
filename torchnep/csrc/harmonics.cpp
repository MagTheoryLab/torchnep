#include <torch/extension.h>

torch::Tensor harmonics_forward(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
torch::Tensor harmonics_backward(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
std::vector<torch::Tensor> harmonics_double_backward(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
std::vector<torch::Tensor> harmonics_jacobian(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);

std::vector<torch::Tensor> harmonics_projected_jacobian(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);

std::vector<torch::Tensor> harmonics_projected_l2(torch::Tensor, torch::Tensor, torch::Tensor);

torch::Tensor spin_density_center(
    torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, bool);

std::vector<torch::Tensor> spin_density_edge(
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, torch::Tensor, int64_t);

std::vector<torch::Tensor> spin_inputs_l2(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spin_inputs_l2", &spin_inputs_l2);
  m.def("spin_density_center", &spin_density_center);
  m.def("spin_density_edge", &spin_density_edge);
  m.def("forward", &harmonics_forward);
  m.def("backward", &harmonics_backward);
  m.def("double_backward", &harmonics_double_backward);
  m.def("projected_l2", &harmonics_projected_l2);
  m.def("projected_jacobian", &harmonics_projected_jacobian);
  m.def("jacobian", &harmonics_jacobian);
}
