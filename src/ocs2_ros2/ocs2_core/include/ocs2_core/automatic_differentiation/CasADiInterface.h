/******************************************************************************
Copyright (c) 2025, AstraBot Development Team. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
******************************************************************************/

#pragma once

// Eigen
#include <Eigen/Core>

// STL
#include <string>
#include <functional>
#include <memory>
#include <vector>

// CasADi
#include <casadi/casadi.hpp>

// OCS2 Types
#include <ocs2_core/Types.h>

namespace ocs2 {

/**
 * @brief CasADi-based automatic differentiation interface
 * 
 * This class provides automatic differentiation capabilities using CasADi,
 * offering similar functionality to CppAdInterface but with enhanced
 * symbolic computation capabilities and better solver integration.
 */
class CasADiInterface {
 public:
  enum class ApproximationOrder { Zero, First, Second };

  using casadi_function_t = std::function<casadi::MX(const casadi::MX&, const casadi::MX&)>;
  using casadi_simple_function_t = std::function<casadi::MX(const casadi::MX&)>;

  /**
   * Constructor for parameterized functions
   *
   * @param casadiFunction : parameterized function y = f(x,p)
   * @param variableDim : size of x
   * @param parameterDim : size of p
   * @param modelName : Name of the library to be generated.
   * @param folderName : Folder to save library files to, either absolute or relative
   * @param compileFlags : Compilation flags for the model library.
   */
  CasADiInterface(casadi_function_t casadiFunction, size_t variableDim, size_t parameterDim, 
                  std::string modelName, std::string folderName = "/tmp/ocs2",
                  std::vector<std::string> compileFlags = {"-O3", "-g", "-march=native", "-mtune=native", "-ffast-math"});

  /**
   * Constructor for functions without parameters
   *
   * @param casadiFunction : function y = f(x)
   * @param variableDim : size of x
   * @param modelName : Name of the library to be generated.
   * @param folderName : Folder to save library files to, either absolute or relative
   * @param compileFlags : Compilation flags for the model library.
   */
  CasADiInterface(casadi_simple_function_t casadiFunction, size_t variableDim, std::string modelName, 
                  std::string folderName = "/tmp/ocs2",
                  std::vector<std::string> compileFlags = {"-O3", "-g", "-march=native", "-mtune=native", "-ffast-math"});

  ~CasADiInterface() = default;

  /**
   * Copy constructor. Models are reloaded if available.
   */
  CasADiInterface(const CasADiInterface& rhs);

  //! Not implemented
  CasADiInterface& operator=(const CasADiInterface& rhs) = delete;
  CasADiInterface(CasADiInterface&& rhs) = delete;
  CasADiInterface& operator=(CasADiInterface&& rhs) = delete;

  /**
   * Loads earlier created model from disk
   */
  void loadModels(bool verbose = true);

  /**
   * Creates models, compiles them, and saves them to disk
   *
   * @param approximationOrder : Order of derivatives to generate
   * @param verbose : Print out extra information
   */
  void createModels(ApproximationOrder approximationOrder = ApproximationOrder::Second, bool verbose = true);

  /**
   * Load models if they are available on disk. Creates a new library otherwise.
   *
   * @param approximationOrder : Order of derivatives to generate
   * @param verbose : Print out extra information
   */
  void loadModelsIfAvailable(ApproximationOrder approximationOrder = ApproximationOrder::Second, bool verbose = true);

  /**
   * @param x : input vector of size variableDim
   * @param p : parameter vector of size parameterDim
   * @return y = f(x,p)
   */
  vector_t getFunctionValue(const vector_t& x, const vector_t& p = vector_t(0)) const;

  /**
   * Jacobian with gradient of each output w.r.t the variables x in the rows.
   *
   * @param x : input vector of size variableDim
   * @param p : parameter vector of size parameterDim
   * @return d/dx( f(x,p) )
   */
  matrix_t getJacobian(const vector_t& x, const vector_t& p = vector_t(0)) const;

  /**
   * Returns the full Gauss-Newton approximation of the function.
   * With auto differentiated function y = f(x,p), the following approximation is made:
   *
   * value (scalar) : 0.5 * |y|^2
   * first derivative : dy/dx' * y
   * second derivative : dy/dx' * dy/dx
   *
   * @param x : input vector of size variableDim
   * @param p : parameter vector of size parameterDim
   * @return Quadratic approximation with the values stored in f, dfdx, dfdxx.
   */
  ScalarFunctionQuadraticApproximation getGaussNewtonApproximation(const vector_t& x, const vector_t& p = vector_t(0)) const;

  /**
   * Hessian, available per output.
   *
   * @param outputIndex : Output to get the hessian for.
   * @param x : input vector of size variableDim
   * @param p : parameter vector of size parameterDim
   * @return dd/dxdx( f_i(x,p) )
   */
  matrix_t getHessian(size_t outputIndex, const vector_t& x, const vector_t& p = vector_t(0)) const;

  /**
   * Weighted hessian
   *
   * @param w: vector of weights of size rangeDim
   * @param x : input vector of size variableDim
   * @param p : parameter vector of size parameterDim
   * @return dd/dxdx(sum_i  w_i*f_i(x,p) )
   */
  matrix_t getHessian(const vector_t& w, const vector_t& x, const vector_t& p = vector_t(0)) const;

  /**
   * Get the range dimension (number of outputs)
   */
  size_t getRangeDim() const { return rangeDim_; }

  /**
   * Get the variable dimension (number of variables)
   */
  size_t getVariableDim() const { return variableDim_; }

  /**
   * Get the parameter dimension (number of parameters)
   */
  size_t getParameterDim() const { return parameterDim_; }

  /**
   * Check if models are available
   */
  bool isModelsLoaded() const { return modelsLoaded_; }

 private:
  /**
   * Defines library folder names
   */
  void setFolderNames();

  /**
   * Creates folders on disk
   */
  void createFolderStructure() const;

  /**
   * Checks if library can already be found on disk.
   * @return isLibraryAvailable
   */
  bool isLibraryAvailable() const;

  /**
   * Creates a random temporary folder name
   * @return folder name
   */
  std::string getUniqueTemporaryName() const;

  /**
   * Initialize CasADi functions from user function
   */
  void initializeFunctions();

  /**
   * Create derivative functions
   */
  void createDerivativeFunctions(ApproximationOrder approximationOrder);

  /**
   * Generate and compile code
   */
  void generateAndCompileCode(bool verbose);

  /**
   * Convert Eigen vector to CasADi DM
   */
  casadi::DM eigenToCasADi(const vector_t& vec) const;

  /**
   * Convert CasADi DM to Eigen vector
   */
  vector_t casADiToEigen(const casadi::DM& dm) const;

  /**
   * Convert CasADi DM to Eigen matrix
   */
  matrix_t casADiToEigenMatrix(const casadi::DM& dm) const;

  // User-defined function
  casadi_function_t casadiFunction_;
  std::vector<std::string> compileFlags_;

  // CasADi functions
  casadi::Function function_;         // Main function f(x,p)
  casadi::Function jacobianFunction_; // Jacobian function
  casadi::Function hessianFunction_;  // Hessian function (for scalar outputs)
  
  // For Gauss-Newton approximation
  casadi::Function gnValueFunction_;     // 0.5 * ||f||^2
  casadi::Function gnGradientFunction_;  // J^T * f
  casadi::Function gnHessianFunction_;   // J^T * J

  // Sizes
  size_t variableDim_;
  size_t parameterDim_;
  size_t rangeDim_ = 0;

  // Names and paths
  std::string modelName_;
  std::string folderName_;
  std::string libraryFolder_;
  std::string tmpName_;
  std::string tmpFolder_;
  std::string libraryName_;

  // State
  bool modelsLoaded_ = false;
  bool hasParameters_ = true;

  // Symbolic variables (cached for reuse)
  casadi::MX x_sym_;
  casadi::MX p_sym_;
  casadi::MX y_sym_;
};

}  // namespace ocs2 