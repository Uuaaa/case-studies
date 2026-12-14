// SPDX-License-Identifier: LGPL-3.0-or-later
#include "pangulu_solver.h"
#include <getfem/getfem_export.h>
#include <getfem/getfem_models.h>
#include <getfem/getfem_regular_meshes.h>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

int main(int argc, char **argv) try {
  if (argc != 2) throw std::runtime_error("Usage: getfem_case model.txt");
  std::ifstream input(argv[1]);
  std::vector<size_t> counts(3);
  std::array<double, 3> extent;
  unsigned components;
  if (!(input >> counts[0] >> counts[1] >> counts[2]
              >> extent[0] >> extent[1] >> extent[2] >> components))
    throw std::runtime_error("Invalid mesh parameters");
  for (size_t i = 0; i < 3; ++i)
    if (!counts[i] || !(extent[i] > 0)) throw std::runtime_error("Invalid mesh dimensions");
  if (components != 1 && components != 3) throw std::runtime_error("Expected scalar or vector field");
  input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  std::string form, load, field;
  if (!std::getline(input, form) || !std::getline(input, load) || !std::getline(input, field))
    throw std::runtime_error("Missing weak form, load or field name");

  double reference_mean;
  if (!(input >> reference_mean)) throw std::runtime_error("Missing reference volume average");

  getfem::mesh mesh;
  getfem::regular_unit_mesh(mesh, counts, bgeot::geometric_trans_descriptor("GT_LINEAR_QK(3)"), false);
  bgeot::base_matrix scale(3,3);
  for (size_t i = 0; i < 3; ++i) scale(i,i) = extent[i];
  mesh.transformation(scale);
  getfem::mesh_fem space(mesh);
  space.set_qdim(components);
  space.set_finite_element(getfem::fem_descriptor("FEM_QK(3,1)"));
  getfem::mesh_im integration(mesh);
  integration.set_integration_method(getfem::int_method_descriptor("IM_GAUSS_PARALLELEPIPED(3,4)"));

  getfem::model model;
  model.add_fem_variable("u", space);
  model.add_initialized_scalar_data("lenx", extent[0]);
  model.add_initialized_scalar_data("leny", extent[1]);
  getfem::add_linear_term(model, integration, form);
  getfem::add_source_term(model, integration, load);
  model.assembly(getfem::model::BUILD_ALL);
  gmm::csc_matrix<double> matrix;
  gmm::copy(model.real_tangent_matrix(), matrix);
  std::cout << "order=" << space.nb_dof() << " nnz=" << matrix.jc[space.nb_dof()] << '\n';
  const auto solution = solve_csc(matrix, model.real_rhs());
  gmm::copy(solution, model.set_real_variable("u"));
  // Basic Q1 DOFs are nodal. Export the scalar field or the vertical displacement.
  std::ofstream top("surface.tsv");
  top.exceptions(std::ios::badbit | std::ios::failbit);
  top << std::setprecision(17) << "x\ty\t" << (components == 3 ? "displacement_z" : field) << '\n';
  double integral = 0, weight_sum = 0;
  for (size_t i = 0; i < solution.size(); ++i) {
    if (space.basic_dof_qdim(i) != components-1) continue;
    const auto point = space.point_of_basic_dof(i);
    // The integral of a Q1 nodal basis halves on each boundary plane meeting the node.
    double weight = 1;
    for (size_t axis = 0; axis < 3; ++axis) {
      const double tolerance = 1.e-10 * extent[axis];
      if (std::abs(point[axis]) < tolerance || std::abs(point[axis]-extent[axis]) < tolerance)
        weight *= 0.5;
    }
    integral += weight * solution[i];
    weight_sum += weight;
    if (std::abs(point[2]-extent[2]) <= 1.e-10 * extent[2])
      top << point[0] << '\t' << point[1] << '\t' << solution[i] << '\n';
  }
  top.close();
  const double mean = integral / weight_sum;
  std::cout << std::setprecision(12) << "volume_mean=" << mean << " reference=" << reference_mean << '\n';
  if (!(std::abs(mean-reference_mean) <= 1.e-6 * std::abs(reference_mean)))
    throw std::runtime_error("Volume average check failed");
  getfem::vtk_export vtk("field.vtk");
  vtk.exporting(space);
  vtk.write_point_data(space, solution, field);
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
