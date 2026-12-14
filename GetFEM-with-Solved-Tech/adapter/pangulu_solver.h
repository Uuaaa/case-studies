// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
#include <gmm/gmm.h>
#include <vector>

std::vector<double> solve_csc(gmm::csc_matrix<double>& matrix,
                              const std::vector<double>& rhs);
