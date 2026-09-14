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

#include <ocs2_core/automatic_differentiation/CasADiInterface.h>

#include <boost/filesystem.hpp>
#include <chrono>
#include <iostream>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace ocs2 {

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
CasADiInterface::CasADiInterface(casadi_function_t casadiFunction, size_t variableDim, size_t parameterDim,
                                 std::string modelName, std::string folderName, std::vector<std::string> compileFlags)
    : casadiFunction_(std::move(casadiFunction)),
      compileFlags_(std::move(compileFlags)),
      variableDim_(variableDim),
      parameterDim_(parameterDim),
      modelName_(std::move(modelName)),
      folderName_(std::move(folderName)),
      hasParameters_(true) {
  setFolderNames();
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
CasADiInterface::CasADiInterface(casadi_simple_function_t casadiFunction, size_t variableDim, std::string modelName,
                                 std::string folderName, std::vector<std::string> compileFlags)
    : casadiFunction_([casadiFunction](const casadi::MX& x, const casadi::MX& p) { return casadiFunction(x); }),
      compileFlags_(std::move(compileFlags)),
      variableDim_(variableDim),
      parameterDim_(0),
      modelName_(std::move(modelName)),
      folderName_(std::move(folderName)),
      hasParameters_(false) {
  setFolderNames();
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
CasADiInterface::CasADiInterface(const CasADiInterface& rhs)
    : casadiFunction_(rhs.casadiFunction_),
      compileFlags_(rhs.compileFlags_),
      variableDim_(rhs.variableDim_),
      parameterDim_(rhs.parameterDim_),
      rangeDim_(rhs.rangeDim_),
      modelName_(rhs.modelName_),
      folderName_(rhs.folderName_),
      hasParameters_(rhs.hasParameters_) {
  setFolderNames();
  if (isLibraryAvailable()) {
    loadModels(false);
  }
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void CasADiInterface::createModels(ApproximationOrder approximationOrder, bool verbose) {
  createFolderStructure();
  
  if (verbose) {
    std::cerr << "[CasADiInterface] Creating symbolic functions..." << std::endl;
  }
  
  // Initialize symbolic functions
  initializeFunctions();
  
  if (verbose) {
    std::cerr << "[CasADiInterface] Creating derivative functions..." << std::endl;
  }
  
  // Create derivative functions based on approximation order
  createDerivativeFunctions(approximationOrder);
  
  if (verbose) {
    std::cerr << "[CasADiInterface] Generating and compiling code..." << std::endl;
  }
  
  // Generate and compile code
  generateAndCompileCode(verbose);
  
  modelsLoaded_ = true;
  
  if (verbose) {
    std::cerr << "[CasADiInterface] Models created successfully!" << std::endl;
  }
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void CasADiInterface::loadModels(bool verbose) {
  if (verbose) {
    std::cerr << "[CasADiInterface] Loading models from: " << libraryFolder_ << std::endl;
  }
  
  try {
    // Load main function
    function_ = casadi::Function::load(libraryFolder_ + "/" + modelName_ + "_function.casadi");
    
    // Try to load derivative functions
    std::string jacPath = libraryFolder_ + "/" + modelName_ + "_jacobian.casadi";
    if (boost::filesystem::exists(jacPath)) {
      jacobianFunction_ = casadi::Function::load(jacPath);
    }
    
    std::string hessPath = libraryFolder_ + "/" + modelName_ + "_hessian.casadi";
    if (boost::filesystem::exists(hessPath)) {
      hessianFunction_ = casadi::Function::load(hessPath);
    }
    
    // Load Gauss-Newton functions if available
    std::string gnValuePath = libraryFolder_ + "/" + modelName_ + "_gn_value.casadi";
    if (boost::filesystem::exists(gnValuePath)) {
      gnValueFunction_ = casadi::Function::load(gnValuePath);
    }
    
    std::string gnGradPath = libraryFolder_ + "/" + modelName_ + "_gn_gradient.casadi";
    if (boost::filesystem::exists(gnGradPath)) {
      gnGradientFunction_ = casadi::Function::load(gnGradPath);
    }
    
    std::string gnHessPath = libraryFolder_ + "/" + modelName_ + "_gn_hessian.casadi";
    if (boost::filesystem::exists(gnHessPath)) {
      gnHessianFunction_ = casadi::Function::load(gnHessPath);
    }
    
    // Update range dimension
    rangeDim_ = function_.numel_out(0);
    modelsLoaded_ = true;
    
    if (verbose) {
      std::cerr << "[CasADiInterface] Models loaded successfully!" << std::endl;
    }
  } catch (const std::exception& e) {
    throw std::runtime_error("[CasADiInterface] Failed to load models: " + std::string(e.what()));
  }
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void CasADiInterface::loadModelsIfAvailable(ApproximationOrder approximationOrder, bool verbose) {
  if (isLibraryAvailable()) {
    loadModels(verbose);
  } else {
    createModels(approximationOrder, verbose);
  }
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t CasADiInterface::getFunctionValue(const vector_t& x, const vector_t& p) const {
  if (!modelsLoaded_) {
    throw std::runtime_error("[CasADiInterface] Models not loaded. Call createModels() or loadModels() first.");
  }
  
  std::vector<casadi::DM> inputs;
  inputs.push_back(eigenToCasADi(x));
  if (hasParameters_ && p.size() > 0) {
    inputs.push_back(eigenToCasADi(p));
  }
  
  std::vector<casadi::DM> outputs = function_(inputs);
  return casADiToEigen(outputs[0]);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
matrix_t CasADiInterface::getJacobian(const vector_t& x, const vector_t& p) const {
  if (!modelsLoaded_) {
    throw std::runtime_error("[CasADiInterface] Models not loaded. Call createModels() or loadModels() first.");
  }
  
  if (jacobianFunction_.is_null()) {
    throw std::runtime_error("[CasADiInterface] Jacobian function not available. Create models with at least first-order derivatives.");
  }
  
  std::vector<casadi::DM> inputs;
  inputs.push_back(eigenToCasADi(x));
  if (hasParameters_ && p.size() > 0) {
    inputs.push_back(eigenToCasADi(p));
  }
  
  std::vector<casadi::DM> outputs = jacobianFunction_(inputs);
  return casADiToEigenMatrix(outputs[0]);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
ScalarFunctionQuadraticApproximation CasADiInterface::getGaussNewtonApproximation(const vector_t& x, const vector_t& p) const {
  if (!modelsLoaded_) {
    throw std::runtime_error("[CasADiInterface] Models not loaded. Call createModels() or loadModels() first.");
  }
  
  ScalarFunctionQuadraticApproximation gnApprox;
  
  std::vector<casadi::DM> inputs;
  inputs.push_back(eigenToCasADi(x));
  if (hasParameters_ && p.size() > 0) {
    inputs.push_back(eigenToCasADi(p));
  }
  
  // Compute value: 0.5 * ||f||^2
  if (!gnValueFunction_.is_null()) {
    std::vector<casadi::DM> valueOutputs = gnValueFunction_(inputs);
    gnApprox.f = static_cast<scalar_t>(valueOutputs[0]);
  } else {
    // Fallback: compute manually
    vector_t fVal = getFunctionValue(x, p);
    gnApprox.f = 0.5 * fVal.squaredNorm();
  }
  
  // Compute gradient: J^T * f
  if (!gnGradientFunction_.is_null()) {
    std::vector<casadi::DM> gradOutputs = gnGradientFunction_(inputs);
    gnApprox.dfdx = casADiToEigen(gradOutputs[0]);
  } else {
    // Fallback: compute manually
    vector_t fVal = getFunctionValue(x, p);
    matrix_t jac = getJacobian(x, p);
    gnApprox.dfdx = jac.transpose() * fVal;
  }
  
  // Compute Hessian approximation: J^T * J
  if (!gnHessianFunction_.is_null()) {
    std::vector<casadi::DM> hessOutputs = gnHessianFunction_(inputs);
    gnApprox.dfdxx = casADiToEigenMatrix(hessOutputs[0]);
  } else {
    // Fallback: compute manually
    matrix_t jac = getJacobian(x, p);
    gnApprox.dfdxx = jac.transpose() * jac;
  }
  
  return gnApprox;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
matrix_t CasADiInterface::getHessian(size_t outputIndex, const vector_t& x, const vector_t& p) const {
  if (!modelsLoaded_) {
    throw std::runtime_error("[CasADiInterface] Models not loaded. Call createModels() or loadModels() first.");
  }
  
  if (outputIndex >= rangeDim_) {
    throw std::runtime_error("[CasADiInterface] Output index out of range.");
  }
  
  // Create weight vector with 1.0 at outputIndex and 0.0 elsewhere
  vector_t w = vector_t::Zero(rangeDim_);
  w[outputIndex] = 1.0;
  
  return getHessian(w, x, p);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
matrix_t CasADiInterface::getHessian(const vector_t& w, const vector_t& x, const vector_t& p) const {
  if (!modelsLoaded_) {
    throw std::runtime_error("[CasADiInterface] Models not loaded. Call createModels() or loadModels() first.");
  }
  
  if (hessianFunction_.is_null()) {
    throw std::runtime_error("[CasADiInterface] Hessian function not available. Create models with second-order derivatives.");
  }
  
  std::vector<casadi::DM> inputs;
  inputs.push_back(eigenToCasADi(x));
  if (hasParameters_ && p.size() > 0) {
    inputs.push_back(eigenToCasADi(p));
  }
  inputs.push_back(eigenToCasADi(w));
  
  std::vector<casadi::DM> outputs = hessianFunction_(inputs);
  return casADiToEigenMatrix(outputs[0]);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void CasADiInterface::setFolderNames() {
  if (!folderName_.empty()) {
    libraryFolder_ = folderName_ + "/" + modelName_ + "/casadi_generated";
  } else {
    libraryFolder_ = modelName_ + "/casadi_generated";
  }
  tmpName_ = getUniqueTemporaryName();
  tmpFolder_ = libraryFolder_ + "/" + tmpName_;
  libraryName_ = libraryFolder_ + "/" + modelName_;
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
bool CasADiInterface::isLibraryAvailable() const {
  std::string mainFunctionPath = libraryFolder_ + "/" + modelName_ + "_function.casadi";
  return boost::filesystem::exists(mainFunctionPath);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void CasADiInterface::createFolderStructure() const {
  boost::filesystem::create_directories(libraryFolder_);
  boost::filesystem::create_directories(tmpFolder_);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
std::string CasADiInterface::getUniqueTemporaryName() const {
  // Random string should be unique for each process and time of calling.
  int randomFromClock = std::chrono::high_resolution_clock::now().time_since_epoch().count() % 1000;
  return std::string("casadi_tmp") + std::to_string(randomFromClock) + std::to_string(getpid());
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void CasADiInterface::initializeFunctions() {
  // Create symbolic variables
  x_sym_ = casadi::MX::sym("x", variableDim_);
  if (hasParameters_) {
    p_sym_ = casadi::MX::sym("p", parameterDim_);
  } else {
    p_sym_ = casadi::MX::sym("p", 0);  // Empty parameter vector
  }
  
  // Evaluate user function
  y_sym_ = casadiFunction_(x_sym_, p_sym_);
  rangeDim_ = y_sym_.numel();
  
  // Create main function
  std::vector<casadi::MX> inputs = {x_sym_};
  if (hasParameters_) {
    inputs.push_back(p_sym_);
  }
  
  function_ = casadi::Function(modelName_ + "_function", inputs, {y_sym_});
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void CasADiInterface::createDerivativeFunctions(ApproximationOrder approximationOrder) {
  if (approximationOrder == ApproximationOrder::Zero) {
    return;  // No derivatives needed
  }
  
  // Create Jacobian function
  casadi::MX jac = casadi::MX::jacobian(y_sym_, x_sym_);
  std::vector<casadi::MX> inputs = {x_sym_};
  if (hasParameters_) {
    inputs.push_back(p_sym_);
  }
  jacobianFunction_ = casadi::Function(modelName_ + "_jacobian", inputs, {jac});
  
  // Create Gauss-Newton approximation functions
  casadi::MX gnValue = 0.5 * casadi::MX::dot(y_sym_, y_sym_);
  gnValueFunction_ = casadi::Function(modelName_ + "_gn_value", inputs, {gnValue});
  
  casadi::MX gnGradient = casadi::MX::mtimes(jac.T(), y_sym_);
  gnGradientFunction_ = casadi::Function(modelName_ + "_gn_gradient", inputs, {gnGradient});
  
  casadi::MX gnHessian = casadi::MX::mtimes(jac.T(), jac);
  gnHessianFunction_ = casadi::Function(modelName_ + "_gn_hessian", inputs, {gnHessian});
  
  if (approximationOrder == ApproximationOrder::Second) {
    // Create weighted Hessian function
    casadi::MX w = casadi::MX::sym("w", rangeDim_);
    casadi::MX weightedSum = casadi::MX::dot(w, y_sym_);
    casadi::MX hess = casadi::MX::hessian(weightedSum, x_sym_);
    
    std::vector<casadi::MX> hessInputs = {x_sym_};
    if (hasParameters_) {
      hessInputs.push_back(p_sym_);
    }
    hessInputs.push_back(w);
    
    hessianFunction_ = casadi::Function(modelName_ + "_hessian", hessInputs, {hess});
  }
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
void CasADiInterface::generateAndCompileCode(bool verbose) {
  // Save functions to disk
  function_.save(libraryFolder_ + "/" + modelName_ + "_function.casadi");
  
  if (!jacobianFunction_.is_null()) {
    jacobianFunction_.save(libraryFolder_ + "/" + modelName_ + "_jacobian.casadi");
  }
  
  if (!hessianFunction_.is_null()) {
    hessianFunction_.save(libraryFolder_ + "/" + modelName_ + "_hessian.casadi");
  }
  
  if (!gnValueFunction_.is_null()) {
    gnValueFunction_.save(libraryFolder_ + "/" + modelName_ + "_gn_value.casadi");
  }
  
  if (!gnGradientFunction_.is_null()) {
    gnGradientFunction_.save(libraryFolder_ + "/" + modelName_ + "_gn_gradient.casadi");
  }
  
  if (!gnHessianFunction_.is_null()) {
    gnHessianFunction_.save(libraryFolder_ + "/" + modelName_ + "_gn_hessian.casadi");
  }
  
  // Generate C code if requested
  if (!compileFlags_.empty()) {
    casadi::CodeGenerator gen(modelName_);
    
    gen.add(function_);
    if (!jacobianFunction_.is_null()) gen.add(jacobianFunction_);
    if (!hessianFunction_.is_null()) gen.add(hessianFunction_);
    if (!gnValueFunction_.is_null()) gen.add(gnValueFunction_);
    if (!gnGradientFunction_.is_null()) gen.add(gnGradientFunction_);
    if (!gnHessianFunction_.is_null()) gen.add(gnHessianFunction_);
    
    gen.generate(libraryFolder_ + "/");
    
    if (verbose) {
      std::cerr << "[CasADiInterface] C code generated in: " << libraryFolder_ << std::endl;
    }
  }
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
casadi::DM CasADiInterface::eigenToCasADi(const vector_t& vec) const {
  std::vector<double> stdVec(vec.data(), vec.data() + vec.size());
  return casadi::DM(stdVec);
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
vector_t CasADiInterface::casADiToEigen(const casadi::DM& dm) const {
  std::vector<double> stdVec = static_cast<std::vector<double>>(dm);
  return Eigen::Map<const vector_t>(stdVec.data(), stdVec.size());
}

/******************************************************************************************************/
/******************************************************************************************************/
/******************************************************************************************************/
matrix_t CasADiInterface::casADiToEigenMatrix(const casadi::DM& dm) const {
  // Convert to dense format first to avoid sparsity issues
  casadi::DM dense_dm = casadi::DM::densify(dm);
  std::vector<double> stdVec = static_cast<std::vector<double>>(dense_dm);
  
  matrix_t result(dm.size1(), dm.size2());
  
  // Fill matrix in column-major order (CasADi default)
  for (casadi_int c = 0; c < dm.size2(); ++c) {
    for (casadi_int r = 0; r < dm.size1(); ++r) {
      result(r, c) = stdVec[c * dm.size1() + r];
    }
  }
  
  return result;
}



}  // namespace ocs2 