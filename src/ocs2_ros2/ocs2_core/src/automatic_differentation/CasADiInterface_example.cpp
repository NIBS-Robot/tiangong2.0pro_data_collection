/******************************************************************************
Copyright (c) 2024, OCS2 Development Team. All rights reserved.

CasADiInterface Usage Example
This example demonstrates how to use CasADiInterface as a replacement for CppAdInterface
******************************************************************************/

#include <ocs2_core/automatic_differentiation/CasADiInterface.h>
#include <iostream>
#include <Eigen/Dense>

using namespace ocs2;

// Example 1: Simple quadratic function f(x) = x^T * Q * x + c^T * x
casadi::MX quadraticFunction(const casadi::MX& x) {
  // Define quadratic matrix Q and linear term c
  casadi::MX Q = casadi::MX::eye(x.size1()) * 2.0;  // 2*I matrix
  casadi::MX c = casadi::MX::ones(x.size1());       // ones vector
  
  // Compute quadratic form: x^T * Q * x + c^T * x
  casadi::MX result = casadi::MX::mtimes(x.T(), casadi::MX::mtimes(Q, x)) + casadi::MX::mtimes(c.T(), x);
  return result;
}

// Example 2: Parameterized function f(x,p) = ||x - p||^2
casadi::MX distanceFunction(const casadi::MX& x, const casadi::MX& p) {
  casadi::MX diff = x - p;
  return casadi::MX::mtimes(diff.T(), diff);
}

// Example 3: Nonlinear dynamics function f(x,u) = [x[1]; -sin(x[0]) + u[0]]
casadi::MX pendulumDynamics(const casadi::MX& x, const casadi::MX& u) {
  casadi::MX x_dot = casadi::MX::zeros(2);
  x_dot(0) = x(1);
  x_dot(1) = -casadi::MX::sin(x(0)) + u(0);
  return x_dot;
}

int main() {
  std::cout << "=== CasADiInterface 使用示例 ===" << std::endl;
  
  // Example 1: Simple function without parameters
  {
    std::cout << "\n--- 示例 1: 简单二次函数 f(x) = x^T*Q*x + c^T*x ---" << std::endl;
    
    // Create CasADiInterface
    CasADiInterface interface(quadraticFunction, 3, "quadratic_example");
    
    // Create models with second-order derivatives
    interface.createModels(CasADiInterface::ApproximationOrder::Second, true);
    
    // Test point
    vector_t x = vector_t::Random(3);
    std::cout << "测试点 x = " << x.transpose() << std::endl;
    
    // Compute function value
    vector_t f_val = interface.getFunctionValue(x);
    std::cout << "函数值 f(x) = " << f_val[0] << std::endl;
    
    // Compute Jacobian
    matrix_t jac = interface.getJacobian(x);
    std::cout << "雅可比矩阵 df/dx = " << jac << std::endl;
    
    // Compute Hessian
    matrix_t hess = interface.getHessian(0, x);
    std::cout << "海塞矩阵 d²f/dx² = \n" << hess << std::endl;
  }
  
  // Example 2: Parameterized function
  {
    std::cout << "\n--- 示例 2: 参数化距离函数 f(x,p) = ||x-p||² ---" << std::endl;
    
    // Create CasADiInterface with parameters
    CasADiInterface interface(distanceFunction, 3, 3, "distance_example");
    
    // Create models
    interface.createModels(CasADiInterface::ApproximationOrder::Second, true);
    
    // Test points
    vector_t x = vector_t::Random(3);
    vector_t p = vector_t::Random(3);
    std::cout << "测试点 x = " << x.transpose() << std::endl;
    std::cout << "参数 p = " << p.transpose() << std::endl;
    
    // Compute function value
    vector_t f_val = interface.getFunctionValue(x, p);
    std::cout << "距离平方 ||x-p||² = " << f_val[0] << std::endl;
    
    // Compute Jacobian w.r.t. x
    matrix_t jac = interface.getJacobian(x, p);
    std::cout << "雅可比矩阵 df/dx = " << jac << std::endl;
    
    // Compute Gauss-Newton approximation
    ScalarFunctionQuadraticApproximation gn = interface.getGaussNewtonApproximation(x, p);
    std::cout << "Gauss-Newton 近似:" << std::endl;
    std::cout << "  值: " << gn.f << std::endl;
    std::cout << "  梯度: " << gn.dfdx.transpose() << std::endl;
    std::cout << "  海塞矩阵: \n" << gn.dfdxx << std::endl;
  }
  
  // Example 3: Vector-valued function (dynamics)
  {
    std::cout << "\n--- 示例 3: 摆锤动力学 f(x,u) = [x₁; -sin(x₀) + u₀] ---" << std::endl;
    
    // Create CasADiInterface for dynamics
    CasADiInterface interface(pendulumDynamics, 2, 1, "pendulum_dynamics");
    
    // Create models with first-order derivatives only
    interface.createModels(CasADiInterface::ApproximationOrder::First, true);
    
    // Test state and control
    vector_t x(2);
    x << M_PI/4, 0.5;  // 45度角，角速度0.5
    vector_t u(1);
    u << 1.0;  // 控制输入
    
    std::cout << "状态 x = [" << x[0] << ", " << x[1] << "]" << std::endl;
    std::cout << "控制 u = " << u[0] << std::endl;
    
    // Compute dynamics
    vector_t f_val = interface.getFunctionValue(x, u);
    std::cout << "动力学 f(x,u) = [" << f_val[0] << ", " << f_val[1] << "]" << std::endl;
    
    // Compute Jacobian w.r.t. state
    matrix_t jac = interface.getJacobian(x, u);
    std::cout << "状态雅可比矩阵 df/dx = \n" << jac << std::endl;
  }
  
  // Example 4: Loading pre-compiled models
  {
    std::cout << "\n--- 示例 4: 加载预编译模型 ---" << std::endl;
    
    // Create new interface with same configuration
    CasADiInterface interface(quadraticFunction, 3, "quadratic_example");
    
    // Load models if available, otherwise create them
    interface.loadModelsIfAvailable(CasADiInterface::ApproximationOrder::Second, true);
    
    // Test that loaded models work correctly
    vector_t x = vector_t::Ones(3);
    vector_t f_val = interface.getFunctionValue(x);
    std::cout << "使用加载的模型计算 f([1,1,1]) = " << f_val[0] << std::endl;
  }
  
  std::cout << "\n=== CasADiInterface 示例完成 ===" << std::endl;
  return 0;
}

/*
编译说明:
g++ -std=c++17 -I/path/to/ocs2/include -I/path/to/casadi/include -I/path/to/eigen3 \
    CasADiInterface_example.cpp CasADiInterface.cpp \
    -lcasadi -lboost_filesystem -lboost_system -o casadi_example

运行:
./casadi_example

预期输出:
- 各种函数的计算结果
- 雅可比矩阵和海塞矩阵
- Gauss-Newton近似
- 模型保存和加载信息
*/ 